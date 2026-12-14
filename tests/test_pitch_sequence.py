"""Tests use known camera motion and measurements, not detector accuracy."""
import json

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from matchvision.product import api, db
from matchvision.product.pitch_sequence import follow_pitch, MAX_SAMPLES

W, H = 640, 360
CALIBRATION = dict(length=100, width=60, dimension_basis="nominal", landmarks=[
    dict(image_x=x, image_y=y, pitch_x=a, pitch_y=b)
    for x,y,a,b in [(.1,.1,0,0),(.9,.1,100,0),(.9,.9,100,60),(.1,.9,0,60),(.5,.5,50,30)]
])


def sample(i):
    # Image and players pan four pixels per frame. Their pitch positions stay fixed.
    x = 320 + 4*i
    players = [{"track_id": 7, "team": "A", "box": [x-8, 135, x+8, 180]},
               {"track_id": 8, "team": "B", "box": [1, 2, 20, 25]},
               {"track_id": 9, "team": None, "source": "overhead_shadow", "box": [x-8, 200, x+8, 232]}]
    return dict(frame_number=i, time_seconds=i/25, players_json=json.dumps(players),
                play_state="live", possession_reason="test")


@pytest.fixture
def clip(tmp_path):
    video = tmp_path / "pan.avi"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (W,H))
    assert out.isOpened()
    rng = np.random.default_rng(79)
    pitch = np.full((H,W,3),(30,125,44),np.uint8)
    for x,y in rng.integers((1,1),(W-1,H-1),size=(520,2)):
        cv2.circle(pitch,(int(x),int(y)),2,(166,195,174),-1)
    for i in range(15):
        out.write(np.roll(pitch,4*i,axis=1) if i<13 else np.zeros_like(pitch))
    out.release()
    return video


def test_projection_compensates_for_pan_and_clips_to_original_region(clip):
    frames = follow_pitch(clip,[sample(i) for i in range(0,13,2)],CALIBRATION,(W,H),2,4)["frames"]
    assert len(frames)==7
    assert frames[-1]["inliers"]>=12
    for frame in frames:
        a,b = frame["players"]
        assert (a["track_id"],b["track_id"])==(7,9)
        assert a["point"]==pytest.approx([50,30],abs=.15)
        assert b["point"]==pytest.approx([50,37.5],abs=.15)


@pytest.mark.parametrize("flag,value,reason",[
    ("possession_reason","camera_cut","scene_change"),("play_state","non_play","scene_change"),
    ("frame_number",5,"sample_gap"),("time_seconds",2,"sample_gap")])
def test_never_crosses_boundary(clip,flag,value,reason):
    rows=[sample(i) for i in range(9)]
    rows[4][flag]=value
    data=follow_pitch(clip,rows,CALIBRATION,(W,H),1,4)
    assert data["stop_reason"]==reason
    assert len(data["frames"])==4


def test_registration_loss_and_duration(clip):
    rows=[sample(i) for i in range(15)]
    result=follow_pitch(clip,rows,CALIBRATION,(W,H),1,5)
    assert result["stop_reason"]=="weak_alignment"
    assert result["frames"][-1]["frame_number"]==12
    result=follow_pitch(clip,rows,CALIBRATION,(W,H),1,.12)
    assert result["stop_reason"]=="time_limit" and len(result["frames"])==4
    rows[0]["play_state"]="non_play"
    with pytest.raises(ValueError,match="live play"):
        follow_pitch(clip,rows,CALIBRATION,(W,H),1,5)


def test_run_scoping_and_read_only_preview(tmp_path,monkeypatch,clip):
    monkeypatch.setattr(db,"DB_PATH",tmp_path/"demo.sqlite")
    monkeypatch.setattr(db,"DATA_DIR",tmp_path)
    monkeypatch.setattr(api,"DATA_DIR",tmp_path)
    with TestClient(api.app) as client:
        db.execute("INSERT INTO matches(id,title,team_a,team_b,color_a,color_b,original_path,file_name,"
                   "file_bytes,duration,width,height,fps) VALUES ('m','Test','A','B','#111111','#ffffff',"
                   "?,'pan.avi',1,0.6,640,360,25)",(str(clip),))
        job=db.enqueue("m",{"frame_stride":1})
        db.execute("UPDATE jobs SET status='completed' WHERE id=?",(job,))
        for i in range(12):
            db.execute("INSERT INTO analysis_frames(match_id,job_id,frame_number,time_seconds,players_json,"
                       "possession,ball_status,possession_reason) VALUES ('m',?,?,?,?,'unknown','unknown','test')",
                       (job,i,i/25,sample(i)["players_json"]))
        root=f"/api/matches/m/runs/{job}"
        base=root+"/frames/2"
        url=base+"/pitch-sequence"
        assert client.get(url).status_code==409
        assert client.put(base+"/calibration",json=CALIBRATION).status_code==200
        assert client.get(root+"/calibrations").json()==[dict(frame_number=2,time_seconds=.08)]
        assert client.get(url.replace("/m/","/other/")).status_code==404
        for invalid in ("0","-1","6.01","nan"):
            assert client.get(url+"?seconds="+invalid).status_code==422
        result=client.get(url)
        assert result.status_code==200, result.text
        assert len(result.json()["frames"])==10<=MAX_SAMPLES
        assert db.one("SELECT count(*) AS n FROM pitch_calibrations")["n"]==1
        assert db.one("SELECT count(*) AS n FROM corrections")["n"]==1
