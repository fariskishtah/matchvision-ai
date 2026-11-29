import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { FormEvent, PointerEvent, ReactNode } from 'react';
import { ArrowDownToLine, ArrowDown, ArrowUp, Pencil, Play, Plus, Trash2 } from 'lucide-react';
import { api, jsonInit } from './App';
import type { Analysis, Match } from './App';
import './analyst.css';

type Point = [number, number];
type Shape = 'arrow' | 'line' | 'ellipse' | 'zone' | 'spotlight' | 'freehand' | 'curve' | 'label';
type Tag = { kind: 'tag'; category: string; time: number; team: 'A' | 'B' | null; note: string; outcome: 'complete' | 'incomplete' | null; sender: number | null; receiver: number | null; run_id: string | null; assisted_shot: string | null };
type Drawing = { kind: 'drawing'; shape: Shape; points: Point[]; start: number; end: number; color: string; thickness: number; label: string; visible: boolean; layer: number };
type Clip = { kind: 'clip'; start: number; end: number; title: string; note: string; drawings: boolean };
type Playlist = { kind: 'playlist'; title: string; clips: string[] };
type Draft = Tag | Drawing | Clip | Playlist;
type Saved = Draft & { id: string; updated_at: string; revision: string };
type PassStats = { attempted: number; complete: number; completion: number | null; xa: number | null; edges: { run_id: string; sender: number; receiver: number; count: number }[] };
export type StudioData = { studio_items: Saved[]; pass_analysis: Record<'A' | 'B', PassStats> };

const kinds = { tag: 'Tags', drawing: 'Drawings', clip: 'Clips', playlist: 'Playlists' } as const;
const shapes: Shape[] = ['arrow', 'line', 'ellipse', 'zone', 'spotlight', 'freehand', 'curve', 'label'];
const categories = ['Goal', 'Shot', 'Pass', 'Cross', 'Corner', 'Free kick', 'Foul', 'Offside', 'Tackle', 'Interception', 'Recovery', 'Turnover', 'Press', 'Counterattack', 'Build-up'];
const at = (time: number) => `${Math.floor(time / 60)}:${(time % 60).toFixed(2).padStart(5, '0')}`;
const timeInput = (time: number) => Number(time.toFixed(3));

function draftShape(drawing: Drawing, ratio: number) {
  const points = drawing.points.map(([x, y]) => [x * 1000, y * 1000 / ratio]);
  const [a, b, c] = points;
  if (!a) return null;
  const style = { stroke: drawing.color, strokeWidth: drawing.thickness * 1000, fill: 'none', strokeLinejoin: 'round' as const, strokeLinecap: 'round' as const };
  if (drawing.shape === 'label') return <text x={a[0]} y={a[1] + 20} fill={drawing.color} fontSize={Math.max(12, style.strokeWidth * 3)}>{drawing.label || 'Label'}</text>;
  if (!b) return null;
  const x = Math.min(a[0], b[0]), y = Math.min(a[1], b[1]), w = Math.abs(a[0] - b[0]), h = Math.abs(a[1] - b[1]);
  if (drawing.shape === 'ellipse') return <ellipse {...style} cx={x + w / 2} cy={y + h / 2} rx={w / 2} ry={h / 2} fill={drawing.color + '30'}/>;
  if (drawing.shape === 'zone') return <rect {...style} x={x} y={y} width={w} height={h} fill={drawing.color + '30'}/>;
  if (drawing.shape === 'spotlight') {
    const rx = w / 2, ry = h / 2, cy = y + ry;
    return <><path fill="#091014a0" fillRule="evenodd" d={`M0 0H1000V${1000 / ratio}H0Z M${x} ${cy} a${rx} ${ry} 0 1 0 ${w} 0 a${rx} ${ry} 0 1 0 ${-w} 0Z`}/>
      <ellipse {...style} cx={x + rx} cy={cy} rx={rx} ry={ry}/></>;
  }
  const curved = drawing.shape === 'curve' && !!c;
  const end = curved ? c : b;
  const tangent = curved && (b[0] !== end[0] || b[1] !== end[1]) ? b : a;
  const angle = Math.atan2(end[1] - tangent[1], end[0] - tangent[0]);
  const length = Math.min(Math.hypot(end[0] - a[0], end[1] - a[1]), style.strokeWidth * 5);
  const head = [-.55, .55].map(side => [end[0] - length * Math.cos(angle + side), end[1] - length * Math.sin(angle + side)]);
  return <>{curved ? <path {...style} d={`M${a.join(' ')} Q${b.join(' ')} ${end.join(' ')}`}/> : <polyline {...style} points={points.map(point => point.join(',')).join(' ')}/>}
    {(curved || drawing.shape === 'arrow') && <polygon fill={drawing.color} points={[end, ...head].map(point => point.join(',')).join(' ')}/>}</>;
}

export function AnalystStudio({ match, analysis, refresh, onError, onNotice }: {
  match: Match; analysis: Analysis; refresh: () => Promise<void>; onError: (message: string) => void; onNotice: (message: string) => void;
}) {
  const [kind, setKind] = useState<Draft['kind']>('tag');
  const [draft, setDraft] = useState<Draft | null>(null);
  const [editId, setEditId] = useState<string | null>(null);
  const [now, setNow] = useState(0);
  const [busy, setBusy] = useState(false);
  const [teamFilter, setTeamFilter] = useState('');
  const [categoryFilter, setCategoryFilter] = useState('');
  const [previewTitle, setPreviewTitle] = useState('');
  const [overlay, setOverlay] = useState(true);
  const [undo, setUndo] = useState<Point[][]>([]);
  const [redo, setRedo] = useState<Point[][]>([]);
  const video = useRef<HTMLVideoElement>(null);
  const pointer = useRef<{ points: Point[] } | null>(null);
  const playback = useRef<{ clips: Clip[]; index: number } | null>(null);
  const items = analysis.studio_items;
  const clips = items.filter(item => item.kind === 'clip');
  const tags = items.filter(item => item.kind === 'tag');
  const drawings = items.filter(item => item.kind === 'drawing').sort((a, b) => a.layer - b.layer);
  const run = analysis.analysis_run?.id ?? null;
  const tagTime = draft?.kind === 'tag' ? draft.time : null;
  const tracks = useMemo(() => tagTime == null ? [] : [...new Set(analysis.frames
    .filter(frame => Math.abs(frame.time_seconds - tagTime) <= .75)
    .flatMap(frame => frame.players.map(player => player.track_id).filter(id => id > 0)))].sort((a, b) => a - b), [analysis.frames, tagTime]);
  const prefix = `/api/matches/${match.id}/studio`;
  const ratio = match.width / match.height;
  const clock = () => Math.min(match.duration, timeInput(video.current?.currentTime ?? now));

  const stop = useCallback(() => {
    playback.current = null;
    setOverlay(true);
    setPreviewTitle('');
    video.current?.pause();
  }, []);

  function seek(time: number) {
    stop();
    if (video.current) video.current.currentTime = time;
    setNow(time);
  }

  function open(nextKind: Draft['kind']) {
    setKind(nextKind);
    setEditId(null);
    setUndo([]);
    setRedo([]);
    const start = Math.min(clock(), Math.max(0, match.duration - .1));
    const end = Math.min(match.duration, start + (nextKind === 'clip' ? 5 : 2));
    const next: Record<Draft['kind'], Draft> = {
      tag: { kind: 'tag', category: '', time: clock(), team: null, note: '', outcome: null, sender: null, receiver: null, run_id: null, assisted_shot: null },
      drawing: { kind: 'drawing', start, end, points: [], shape: 'arrow', color: '#ffdd66', thickness: .005, label: '', visible: true, layer: 0 },
      clip: { kind: 'clip', start, end, title: '', note: '', drawings: true },
      playlist: { kind: 'playlist', title: '', clips: [] },
    };
    setDraft(next[nextKind]);
    if (nextKind === 'drawing') stop();
  }

  useEffect(() => {
    const handler = (event: KeyboardEvent) => {
      if (event.repeat || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey ||
          (event.target instanceof HTMLElement && event.target.closest('button,input,textarea,select,a,[contenteditable],video'))) return;
      const key = event.key.toLowerCase();
      if (key === 't') {
        event.preventDefault();
        open('tag');
      } else if ((key === 'i' || key === 'o') && draft?.kind === 'clip') {
        event.preventDefault();
        setDraft({ ...draft, [key === 'i' ? 'start' : 'end']: clock() });
      }
    };
    window.addEventListener('keydown', handler);
    return () => window.removeEventListener('keydown', handler);
  });

  function edit(item: Saved) {
    const { id, updated_at, revision, ...fields } = item;
    setEditId(id);
    setDraft(fields);
    setUndo([]);
    setRedo([]);
    if (fields.kind === 'drawing') seek(fields.start);
  }

  async function save(event: FormEvent) {
    event.preventDefault();
    if (!draft || busy) return;
    setBusy(true);
    try {
      await api(`${prefix}/items${editId ? `/${editId}` : ''}`, jsonInit(editId ? 'PUT' : 'POST', draft));
      setDraft(null);
      setEditId(null);
      await refresh();
      onNotice('Workspace item saved.');
    } catch (error) { onError((error as Error).message); }
    finally { setBusy(false); }
  }

  async function remove(item: Saved) {
    if (busy || !window.confirm(`Delete this ${item.kind}?`)) return;
    setBusy(true);
    try {
      await api(`${prefix}/items/${item.id}`, { method: 'DELETE' });
      if (editId === item.id) { setDraft(null); setEditId(null); }
      await refresh();
      onNotice('Workspace item deleted.');
    } catch (error) { onError((error as Error).message); }
    finally { setBusy(false); }
  }

  const playClip = useCallback((clip: Clip) => {
    setNow(clip.start);
    setOverlay(clip.drawings);
    setPreviewTitle(clip.title);
    if (!video.current) return;
    video.current.currentTime = clip.start;
    void video.current.play().catch(() => {});
  }, []);

  function preview(queue: Clip[]) {
    if (!queue.length) return;
    setDraft(null);
    playback.current = { clips: queue, index: 0 };
    playClip(queue[0]);
  }

  const tick = useCallback((time: number, ended = false) => {
    const queue = playback.current;
    if (queue && (ended || time >= queue.clips[queue.index].end)) {
      const next = queue.clips[queue.index + 1];
      if (next) { queue.index += 1; playClip(next); return; }
      stop();
    }
    setNow(time);
  }, [playClip, stop]);

  useEffect(() => {
    const element = video.current;
    if (!element?.requestVideoFrameCallback) return;
    let callback: number;
    const update: VideoFrameRequestCallback = (_, frame) => {
      if (!element.seeking && !element.paused) tick(frame.mediaTime);
      callback = element.requestVideoFrameCallback(update);
    };
    callback = element.requestVideoFrameCallback(update);
    return () => element.cancelVideoFrameCallback(callback);
  }, [tick]);

  function point(event: PointerEvent<SVGSVGElement>): Point {
    const rect = event.currentTarget.getBoundingClientRect();
    const clamp = (n: number) => Math.max(0, Math.min(1, n));
    return [clamp((event.clientX - rect.left) / rect.width), clamp((event.clientY - rect.top) / rect.height)];
  }

  function updatePoints(event: PointerEvent<SVGSVGElement>) {
    if (!pointer.current || draft?.kind !== 'drawing') return;
    const next = point(event);
    const [first] = pointer.current.points;
    let points: Point[] = [first, next];
    if (draft.shape === 'label') points = [first];
    if (draft.shape === 'curve') points = [first, [
      Math.max(0, Math.min(1, (first[0] + next[0]) / 2 - (next[1] - first[1]) / 2)),
      Math.max(0, Math.min(1, (first[1] + next[1]) / 2 + (next[0] - first[0]) / 2)),
    ], next];
    if (draft.shape === 'freehand') points = [...draft.points.slice(0, 255), next];
    setDraft({ ...draft, points });
  }

  function exportItem(item: Saved) {
    return <a className="btn outline" href={`${prefix}/exports/${item.id}.mp4`} download><ArrowDownToLine size={15}/> Export MP4</a>;
  }

  const controls = (item: Saved, extra?: ReactNode) => <div className="analyst-actions">{extra}<button className="btn outline" type="button" onClick={() => edit(item)}><Pencil size={15}/> Edit</button><button className="btn outline" type="button" aria-label={`Delete ${item.kind}`} disabled={busy} onClick={() => void remove(item)}><Trash2 size={15}/></button></div>;

  return <div className="analyst-layout">
    <section className="panel analyst-video">
      <h2>Analyst film room</h2>
      <div className="analyst-screen" style={{ aspectRatio: ratio }}>
        <video ref={video} controls={draft?.kind !== 'drawing'} playsInline preload="metadata" aria-label="Original match video" src={`/api/matches/${match.id}/video/original`} onTimeUpdate={({ currentTarget: element }) => { if (!element.seeking && (element.paused || !element.requestVideoFrameCallback)) tick(element.currentTime); }} onSeeked={({ currentTarget: element }) => tick(element.currentTime)} onEnded={event => tick(event.currentTarget.currentTime, true)}/>
        {drawings.filter(item => item.visible && item.id !== editId && overlay && now >= item.start - .5 && now < item.end).map(item => <img key={item.id} className="analyst-ink" src={`${prefix}/drawings/${item.id}.png?rev=${item.revision}`} alt="" hidden={now < item.start || now >= item.end}/>)}
        {draft?.kind === 'drawing' && <svg className="analyst-canvas" role="img" aria-label="Drawing canvas" viewBox={`0 0 1000 ${1000 / ratio}`} onPointerDown={event => {
          if (event.button !== 0 || pointer.current) return;
          event.currentTarget.setPointerCapture(event.pointerId);
          const start = point(event);
          pointer.current = { points: [start] };
          setUndo([...undo.slice(-19), draft.points]); setRedo([]);
          setDraft({ ...draft, points: [start] });
        }} onPointerMove={updatePoints} onPointerUp={event => { updatePoints(event); pointer.current = null; }} onPointerCancel={() => { pointer.current = null; }}>
          {draftShape(draft, ratio)}
        </svg>}
      </div>
      <div className="analyst-meta"><output>{at(now)}</output>{previewTitle && <><span>Previewing {previewTitle}</span><button className="btn outline" onClick={stop}>Stop preview</button></>}</div>
      <input className="analyst-seek" type="range" aria-label="Seek source video" min="0" max={match.duration} step={Math.min(.01, 1 / match.fps)} value={now} onChange={event => seek(Number(event.target.value))}/>
      {kind === 'tag' && <section className="analyst-passes"><h3>Reviewed passes</h3><div className="analyst-pass-grid">{(['A', 'B'] as const).map(team => {
        const stats = analysis.pass_analysis[team];
        return <div key={team}><strong>{team === 'A' ? match.team_a : match.team_b}</strong><p>{stats.attempted ? `${stats.complete}/${stats.attempted} completed · ${((stats.completion ?? 0) * 100).toFixed(0)}%` : 'No passes reviewed'}</p><p>xA {stats.xa == null ? 'unavailable' : stats.xa.toFixed(2)}</p>{stats.edges.map(edge => <div key={`${edge.run_id}-${edge.sender}-${edge.receiver}`}>Tracks #{edge.sender} → #{edge.receiver} · {edge.count} <small>Run {edge.run_id.slice(0, 8)}</small></div>)}</div>;
      })}</div></section>}
    </section>
    <section className="panel analyst-work">
      <div className="segmented analyst-tabs" role="group" aria-label="Analyst tools">{Object.entries(kinds).map(([key, label]) => <button key={key} aria-pressed={kind === key} className={kind === key ? 'on' : ''} onClick={() => { setKind(key as Draft['kind']); setDraft(null); setEditId(null); }}>{label}</button>)}</div>
      <div className="analyst-heading"><h2>{kinds[kind]}</h2><button className="btn primary" onClick={() => open(kind)}><Plus size={16}/> Add {kind}</button></div>
      {draft && <form className="analyst-form" onSubmit={save}>
        <h3>{editId ? 'Edit' : 'New'} {draft.kind}</h3>
        {draft.kind === 'tag' && <>
          <label>Category<input list="analyst-categories" maxLength={100} required value={draft.category} onChange={event => setDraft({ ...draft, category: event.target.value, outcome: null, sender: null, receiver: null, run_id: null, assisted_shot: null })}/><datalist id="analyst-categories">{categories.map(category => <option key={category} value={category}/>)}</datalist></label>
          <label>Tag time (seconds)<input required type="number" min="0" max={match.duration} step="any" value={draft.time} onChange={event => setDraft({ ...draft, time: Number(event.target.value), sender: null, receiver: null, run_id: null, assisted_shot: null })}/></label>
          <button className="btn outline" type="button" onClick={() => setDraft({ ...draft, time: clock(), sender: null, receiver: null, run_id: null, assisted_shot: null })}>Use playhead</button>
          <label>Team<select value={draft.team ?? ''} onChange={event => setDraft({ ...draft, team: event.target.value as Tag['team'] || null, outcome: null, sender: null, receiver: null, run_id: null, assisted_shot: null })}><option value="">Unassigned</option><option value="A">{match.team_a}</option><option value="B">{match.team_b}</option></select></label>
          {draft.category.trim().toLowerCase() === 'pass' && draft.team && <><label>Pass outcome<select value={draft.outcome ?? ''} onChange={event => setDraft({ ...draft, outcome: event.target.value as Tag['outcome'] || null, sender: null, receiver: null, run_id: null, assisted_shot: null })}><option value="">Unreviewed</option><option value="complete">Complete</option><option value="incomplete">Incomplete</option></select></label>
            {draft.outcome && (!draft.run_id || draft.run_id === run) && !!tracks.length && <div className="form-grid compact">{(['sender', 'receiver'] as const).map(field => <label key={field}>{field === 'sender' ? 'Sender track' : 'Receiver track'}<select value={draft[field] ?? ''} onChange={event => {
              const value = event.target.value ? Number(event.target.value) : null;
              const next = { ...draft, [field]: value };
              setDraft({ ...next, run_id: next.sender || next.receiver ? run : null });
            }}><option value="">Unassigned</option>{tracks.map(track => <option key={track} value={track}>#{track}</option>)}</select></label>)}</div>}
            {draft.run_id && draft.run_id !== run && <p>Tracks #{draft.sender ?? '—'} → #{draft.receiver ?? '—'} · Run {draft.run_id.slice(0, 8)}</p>}
            {draft.outcome === 'complete' && <label>Assisted shot<select value={draft.assisted_shot ?? ''} onChange={event => setDraft({ ...draft, assisted_shot: event.target.value || null })}><option value="">Unlinked</option>{analysis.events.filter(shot => shot.kind === 'shot' && shot.team === draft.team && shot.time_seconds >= draft.time && shot.time_seconds - draft.time <= 15).map(shot => <option key={shot.id} value={shot.id}>Shot at {at(shot.time_seconds)} · {shot.xg?.toFixed(2) ?? 'xG unavailable'}</option>)}</select></label>}
          </>}
        </>}
        {(draft.kind === 'clip' || draft.kind === 'playlist') && <label>Title<input required maxLength={100} value={draft.title} onChange={event => setDraft({ ...draft, title: event.target.value })}/></label>}
        {(draft.kind === 'tag' || draft.kind === 'clip') && <label>Notes<textarea maxLength={600} rows={2} value={draft.note} onChange={event => setDraft({ ...draft, note: event.target.value })}/></label>}
        {(draft.kind === 'clip' || draft.kind === 'drawing') && <div className="form-grid compact">{(['start', 'end'] as const).map(key => <div key={key}><label>{key === 'start' ? 'Start (seconds)' : 'End (seconds)'}<input required type="number" min="0" max={match.duration} step="any" value={draft[key]} onChange={event => setDraft({ ...draft, [key]: Number(event.target.value) })}/></label><button className="btn outline" type="button" onClick={() => setDraft({ ...draft, [key]: clock() })}>{key === 'start' ? 'Mark in' : 'Mark out'}</button></div>)}</div>}
        {draft.kind === 'clip' && <label className="analyst-check"><input type="checkbox" checked={draft.drawings} onChange={event => setDraft({ ...draft, drawings: event.target.checked })}/> Include timed drawings</label>}
        {draft.kind === 'drawing' && <>
          <div className="form-grid compact"><label>Shape<select value={draft.shape} onChange={event => {
            setDraft({ ...draft, shape: event.target.value as Shape, points: [] }); setUndo([]); setRedo([]);
          }}>{shapes.map(shape => <option key={shape} value={shape}>{shape === 'curve' ? 'curved arrow' : shape}</option>)}</select></label><label>Color<input type="color" value={draft.color} onChange={event => setDraft({ ...draft, color: event.target.value })}/></label><label>Stroke width<input type="range" min=".001" max=".02" step=".001" value={draft.thickness} onChange={event => setDraft({ ...draft, thickness: Number(event.target.value) })}/></label><label>Layer<input required type="number" min="-100" max="100" value={draft.layer} onChange={event => setDraft({ ...draft, layer: Number(event.target.value) })}/></label></div>
          {draft.shape === 'label' && <label>Label text<input required maxLength={60} value={draft.label} onChange={event => setDraft({ ...draft, label: event.target.value })}/></label>}
          <label className="analyst-check"><input type="checkbox" checked={draft.visible} onChange={event => setDraft({ ...draft, visible: event.target.checked })}/> Show drawing during its time range</label>
          <p className="panel-note">{draft.shape === 'label' ? 'Click the video to place the label.' : 'Drag on the paused video to draw.'}</p>
          <div className="analyst-actions"><button type="button" className="btn outline" disabled={!undo.length} onClick={() => { setDraft({ ...draft, points: undo.at(-1)! }); setUndo(undo.slice(0, -1)); setRedo([...redo, draft.points]); }}>Undo</button><button type="button" className="btn outline" disabled={!redo.length} onClick={() => { setDraft({ ...draft, points: redo.at(-1)! }); setRedo(redo.slice(0, -1)); setUndo([...undo, draft.points]); }}>Redo</button></div>
        </>}
        {draft.kind === 'playlist' && <>
          <label>Add clip<select value="" disabled={!clips.length || draft.clips.length >= 24} onChange={event => setDraft({ ...draft, clips: [...draft.clips, event.target.value] })}><option value="">{clips.length ? 'Choose a clip' : 'Create clips first'}</option>{clips.map(clip => <option key={clip.id} value={clip.id}>{clip.title}</option>)}</select></label>
          <ol className="analyst-list">{draft.clips.map((id, index) => {
            const move = (delta: number) => {
              const next = [...draft.clips];
              [next[index], next[index + delta]] = [next[index + delta], next[index]];
              setDraft({ ...draft, clips: next });
            };
            return <li key={`${id}-${index}`}><span>{clips.find(clip => clip.id === id)?.title ?? 'Clip unavailable'}</span><div className="analyst-actions"><button type="button" className="btn outline" aria-label={`Move clip ${index + 1} up`} disabled={!index} onClick={() => move(-1)}><ArrowUp size={15}/></button><button type="button" className="btn outline" aria-label={`Move clip ${index + 1} down`} disabled={index === draft.clips.length - 1} onClick={() => move(1)}><ArrowDown size={15}/></button><button type="button" className="btn outline" aria-label={`Remove clip ${index + 1}`} onClick={() => setDraft({ ...draft, clips: draft.clips.filter((_, i) => i !== index) })}><Trash2 size={15}/></button></div></li>;
          })}</ol>
        </>}
        <div className="analyst-actions"><button className="btn primary" disabled={busy || (draft.kind === 'drawing' && draft.points.length < (draft.shape === 'label' ? 1 : 2))} type="submit">Save {draft.kind}</button><button className="btn outline" type="button" onClick={() => { setDraft(null); setEditId(null); }}>Cancel</button></div>
      </form>}
      {kind === 'tag' && tags.length > 0 && <div className="form-grid compact analyst-filters"><label>Filter category<select value={categoryFilter} onChange={event => setCategoryFilter(event.target.value)}><option value="">All categories</option>{[...new Set(tags.map(tag => tag.category))].sort().map(category => <option key={category}>{category}</option>)}</select></label><label>Filter team<select value={teamFilter} onChange={event => setTeamFilter(event.target.value)}><option value="">All teams</option><option value="A">{match.team_a}</option><option value="B">{match.team_b}</option><option value="none">Unassigned</option></select></label></div>}
      <ul className="analyst-list">{items.filter(item => item.kind === kind && (item.kind !== 'tag' || ((!categoryFilter || item.category === categoryFilter) && (!teamFilter || (item.team ?? 'none') === teamFilter)))).sort((a, b) => a.kind === 'tag' && b.kind === 'tag' ? a.time - b.time : 0).map(item => <li key={item.id}>
        <div>{item.kind === 'tag' && <><button className="text-action" onClick={() => seek(item.time)}>{at(item.time)} · {item.category}</button><p>{item.team === 'A' ? match.team_a : item.team === 'B' ? match.team_b : 'Unassigned'}{item.outcome && ` · ${item.outcome}`}{item.note && ` · ${item.note}`}</p></>}
          {item.kind === 'drawing' && <><button className="text-action" onClick={() => seek(item.start)}>{item.label || item.shape} · {at(item.start)}–{at(item.end)}</button><p>Layer {item.layer} · {item.visible ? 'Visible' : 'Hidden'}</p></>}
          {item.kind === 'clip' && <><strong>{item.title}</strong><p>{at(item.start)}–{at(item.end)}{item.note && ` · ${item.note}`}</p></>}
          {item.kind === 'playlist' && <><strong>{item.title}</strong><p>{item.clips.map(id => clips.find(clip => clip.id === id)?.title).join(' → ') || 'No clips'}</p></>}
        </div>
        {controls(item, item.kind === 'clip' || (item.kind === 'playlist' && item.clips.length > 0) ? <><button className="btn outline" onClick={() => preview(item.kind === 'clip' ? [item] : item.clips.flatMap(id => clips.filter(clip => clip.id === id)))}><Play size={15}/> Preview</button>{exportItem(item)}</> : undefined)}
      </li>)}</ul>
      {!items.some(item => item.kind === kind) && !draft && <p className="panel-note">{kind === 'tag' ? 'Use Add tag or T to tag the current frame.' : kind === 'clip' ? 'Mark in and out from the playhead to create a clip.' : kind === 'drawing' ? 'Add a timed drawing to the match video.' : 'Group saved clips in playback order.'}</p>}
    </section>
  </div>;
}
