"""Match-scoped analyst work with typed timing, evidence and edit history."""
from __future__ import annotations

from hashlib import sha256
import json
from typing import Annotated, Literal, Union

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from . import db

router = APIRouter(prefix="/api/matches/{match_id}/studio")
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
Ref = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{32}$")]
Unit = Annotated[float, Field(ge=0, le=1)]


class StudioModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Tag(StudioModel):
    kind: Literal["tag"]
    category: Name
    time: float = Field(ge=0)
    team: Literal["A", "B"] | None = None
    note: str = Field(default="", max_length=600)
    outcome: Literal["complete", "incomplete"] | None = None
    sender: int | None = Field(default=None, ge=1)
    receiver: int | None = Field(default=None, ge=1)
    run_id: Ref | None = None
    assisted_shot: Ref | None = None

    @model_validator(mode="after")
    def validate_pass(self):
        if any(value is not None for value in (self.outcome, self.sender, self.receiver, self.assisted_shot)):
            if self.category.casefold() != "pass" or self.team is None or self.outcome is None:
                raise ValueError("Pass details require the Pass category, a team and an outcome.")
        if self.sender is not None or self.receiver is not None:
            if self.run_id is None or (self.sender is not None and self.sender == self.receiver):
                raise ValueError("Track attribution needs an analysis run and distinct players.")
        if self.assisted_shot and self.outcome != "complete":
            raise ValueError("A shot assist requires a completed pass.")
        return self


class Interval(StudioModel):
    start: float = Field(ge=0)
    end: float = Field(gt=0)

    @model_validator(mode="after")
    def validate_interval(self):
        if self.end - self.start < .04:
            raise ValueError("End must be at least 0.04 seconds after start.")
        return self


class Drawing(Interval):
    kind: Literal["drawing"]
    shape: Literal["arrow", "line", "ellipse", "zone", "spotlight", "freehand", "curve", "label"]
    points: list[tuple[Unit, Unit]] = Field(min_length=1, max_length=256)
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    thickness: float = Field(ge=.001, le=.02)
    label: str = Field(default="", max_length=60)
    visible: bool = True
    layer: int = Field(default=0, ge=-100, le=100)

    @model_validator(mode="after")
    def validate_shape(self):
        required = {"label": 1, "curve": 3}.get(self.shape, 2)
        if self.shape == "freehand":
            if len(self.points) < required:
                raise ValueError("Draw a path of at least two points.")
        elif len(self.points) != required:
            raise ValueError(f"{self.shape} needs {required} points.")
        if self.shape == "label" and not self.label.strip():
            raise ValueError("Label text is required.")
        if self.shape != "label" and len(set(self.points)) < 2:
            raise ValueError("Draw between distinct points.")
        return self


class Clip(Interval):
    kind: Literal["clip"]
    title: Name
    note: str = Field(default="", max_length=600)
    drawings: bool = True


class Playlist(StudioModel):
    kind: Literal["playlist"]
    title: Name
    clips: list[Ref] = Field(max_length=24)


Item = Annotated[Union[Tag, Drawing, Clip, Playlist], Field(discriminator="kind")]


def studio_match(match_id: str, connection=None) -> dict:
    if connection is None:
        row = db.one("SELECT * FROM matches WHERE id=?", (match_id,))
    else:
        record = connection.execute("SELECT * FROM matches WHERE id=?", (match_id,)).fetchone()
        row = dict(record) if record is not None else None
    if row is None:
        raise HTTPException(404, "Match not found")
    return row


def _item(row: dict) -> dict:
    return {"id": row["id"], **json.loads(row["payload"]), "updated_at": row["updated_at"],
            "revision": sha256(row["payload"].encode()).hexdigest()[:16]}


def list_items(match_id: str) -> list[dict]:
    return [_item(row) for row in db.all_rows(
        "SELECT * FROM studio_items WHERE match_id=? ORDER BY rowid", (match_id,),
    )]


@router.get("")
def get_workspace(match_id: str) -> dict:
    studio_match(match_id)
    return {"items": list_items(match_id)}


def _validate(connection, match: dict, item: Item, item_id: str) -> None:
    match_id = match["id"]
    if isinstance(item, Interval) and item.end > match["duration"] + 1e-6:
        raise HTTPException(422, "End time exceeds the source duration.")
    if isinstance(item, Clip) and item.end - item.start > 120:
        raise HTTPException(422, "Individual exports can contain up to 120 seconds per clip.")
    if isinstance(item, (Clip, Playlist)):
        entries = list_items_in_transaction(connection, match_id)
        durations = {entry["id"]: entry["end"] - entry["start"] for entry in entries if entry["kind"] == "clip"}
        if isinstance(item, Clip):
            durations[item_id] = item.end - item.start
            playlists = [entry["clips"] for entry in entries if entry["kind"] == "playlist" and item_id in entry["clips"]]
        else:
            playlists = [item.clips]
        for playlist in playlists:
            if any(ref not in durations for ref in playlist):
                raise HTTPException(422, "All playlist clips must belong to this match.")
            if sum(durations[ref] for ref in playlist) > 600:
                raise HTTPException(422, "A playlist can contain up to 10 minutes of footage.")
    if isinstance(item, Tag):
        if item.time > match["duration"] + 1e-6:
            raise HTTPException(422, "Tag time exceeds the source duration.")
        if item.run_id:
            job = connection.execute("SELECT 1 FROM jobs WHERE match_id=? AND id=? AND status='completed'",
                                     (match_id, item.run_id)).fetchone()
            if job is None:
                raise HTTPException(422, "Select a completed run from this match.")
        if item.sender is not None or item.receiver is not None:
            for track_id in (item.sender, item.receiver):
                if track_id is None:
                    continue
                track = connection.execute(
                    "SELECT 1 FROM analysis_frames, json_each(players_json) AS player WHERE job_id=? "
                    "AND time_seconds BETWEEN ? AND ? AND json_extract(player.value,'$.track_id')=? LIMIT 1",
                    (item.run_id, item.time - .75, item.time + .75, track_id),
                ).fetchone()
                if track is None:
                    raise HTTPException(422, f"Track {track_id} was not found within 0.75 seconds of this tag in the selected run.")
        if item.assisted_shot:
            shot = connection.execute(
                "SELECT team,time_seconds FROM events WHERE match_id=? AND id=? AND kind='shot'",
                (match_id, item.assisted_shot),
            ).fetchone()
            if not shot or item.team != shot["team"] or not 0 <= shot["time_seconds"] - item.time <= 15:
                raise HTTPException(422, "Select a reviewed shot by the same team within 15 seconds of the pass.")
            linked = connection.execute(
                "SELECT 1 FROM studio_items WHERE match_id=? AND kind='tag' AND id<>? "
                "AND json_extract(payload,'$.assisted_shot')=?", (match_id, item_id, item.assisted_shot),
            ).fetchone()
            if linked:
                raise HTTPException(409, "That shot already has a reviewed assist.")


def list_items_in_transaction(connection, match_id: str) -> list[dict]:
    return [_item(dict(row)) for row in connection.execute(
        "SELECT * FROM studio_items WHERE match_id=? ORDER BY rowid", (match_id,),
    )]


def _record(connection, match_id: str, item_id: str, kind: str, before: str | None, after: str | None) -> None:
    connection.execute(
        "INSERT INTO corrections(id,match_id,target_type,target_id,field,previous_value,new_value,reason) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (db.new_id(), match_id, f"studio_{kind}", item_id, "payload", before, after, "Analyst workspace edit"),
    )


@router.post("/items", status_code=201)
def create_item(match_id: str, item: Item) -> dict:
    item_id = db.new_id()
    with db.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        _validate(connection, studio_match(match_id, connection), item, item_id)
        data = item.model_dump_json()
        connection.execute("INSERT INTO studio_items(id,match_id,kind,payload) VALUES (?,?,?,?)",
                           (item_id, match_id, item.kind, data))
        _record(connection, match_id, item_id, item.kind, None, data)
        row = connection.execute("SELECT * FROM studio_items WHERE id=?", (item_id,)).fetchone()
    return _item(dict(row))


@router.put("/items/{item_id}")
def update_item(match_id: str, item_id: Ref, item: Item) -> dict:
    with db.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute("SELECT * FROM studio_items WHERE match_id=? AND id=?", (match_id, item_id)).fetchone()
        if not row:
            raise HTTPException(404, "Workspace item not found")
        if row["kind"] != item.kind:
            raise HTTPException(422, "An existing item cannot change type.")
        _validate(connection, studio_match(match_id, connection), item, item_id)
        data = item.model_dump_json()
        if row["payload"] != data:
            connection.execute("UPDATE studio_items SET payload=?, updated_at=CURRENT_TIMESTAMP WHERE id=?",
                               (data, item_id))
            _record(connection, match_id, item_id, item.kind, row["payload"], data)
        saved = connection.execute("SELECT * FROM studio_items WHERE id=?", (item_id,)).fetchone()
    return _item(dict(saved))


@router.delete("/items/{item_id}", status_code=204)
def delete_item(match_id: str, item_id: Ref) -> Response:
    with db.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute("SELECT * FROM studio_items WHERE match_id=? AND id=?", (match_id, item_id)).fetchone()
        if not row:
            raise HTTPException(404, "Workspace item not found")
        if row["kind"] == "clip":
            parent = connection.execute(
                "SELECT 1 FROM studio_items, json_each(payload,'$.clips') AS ref "
                "WHERE match_id=? AND kind='playlist' AND ref.value=? LIMIT 1", (match_id, item_id),
            ).fetchone()
            if parent:
                raise HTTPException(409, "Remove the clip from its playlists before deleting it.")
        _record(connection, match_id, item_id, row["kind"], row["payload"], None)
        connection.execute("DELETE FROM studio_items WHERE id=?", (item_id,))
    return Response(status_code=204)


def scoped_pass_summary(tags: list[dict], shots: list[dict]) -> dict:
    """Include only reviewed passes. xA is conditional on an explicit valid shot link."""
    passes = [tag for tag in tags if tag["kind"] == "tag" and tag["category"].casefold() == "pass"
              and tag["team"] and tag["outcome"]]
    by_shot = {shot["id"]: shot for shot in shots if shot["kind"] == "shot"}
    summary = {}
    for team in ("A", "B"):
        rows = [tag for tag in passes if tag["team"] == team]
        complete = sum(tag["outcome"] == "complete" for tag in rows)
        edges = {}
        assists = []
        for row in rows:
            if row["outcome"] == "complete" and row["sender"] and row["receiver"]:
                key = (row["run_id"], row["sender"], row["receiver"])
                edges[key] = edges.get(key, 0) + 1
            shot = by_shot.get(row["assisted_shot"])
            if shot and shot["team"] == team and 0 <= shot["time_seconds"] - row["time"] <= 15:
                assists.append({"pass_id": row["id"], "shot_id": shot["id"], "xa": shot["xg"],
                                "run_id": row["run_id"], "sender": row["sender"]})
        available = [item["xa"] for item in assists if item["xa"] is not None]
        summary[team] = {"attempted": len(rows), "complete": complete,
                         "completion": complete / len(rows) if rows else None,
                         "xa": sum(available) if available else None, "assists": assists,
                         "edges": [{"run_id": run, "sender": sender, "receiver": receiver, "count": count}
                                   for (run, sender, receiver), count in edges.items()]}
    return summary
