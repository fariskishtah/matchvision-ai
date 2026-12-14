import { useRef, useState } from 'react';
import { Film, LoaderCircle, Play, Plus, Target, X } from 'lucide-react';
import { api, clock, send, teamColor, teamName } from './api';
import type { Analysis, EventRecord, Match, ShotCue } from './api';
import type { Notify } from './App';

type Draft = { id: string | null; cue: ShotCue | null; time: number; team: 'A' | 'B'; x: number | null; y: number | null; body: string; technique: string };
const blank = (time = 0, team: 'A' | 'B' = 'A'): Draft => ({ id: null, cue: null, time, team, x: null, y: null, body: 'Right Foot', technique: 'Normal' });

export function Shots({ match, analysis, refresh, notify, onWatch }: { match: Match; analysis: Analysis; refresh: () => Promise<void>; notify: Notify; onWatch: (t: number) => void }) {
  const video = useRef<HTMLVideoElement>(null);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [busy, setBusy] = useState(false);
  const shots = analysis.events.filter(e => e.kind === 'shot').sort((a, b) => a.time_seconds - b.time_seconds);
  const cues = analysis.shot_candidates.filter(c => !c.reviewed_event_id);
  const xg = analysis.summary.xg_verified_manual_shots;
  const jump = (t: number) => { if (video.current) { video.current.pause(); video.current.currentTime = Math.max(0, t); } };
  const open = (next: Draft) => { setDraft(next); jump(next.time - (next.cue ? 1.5 : 0)); };
  const edit = (s: EventRecord) => open({ id: s.id, cue: null, time: s.time_seconds, team: s.team as 'A' | 'B', x: s.x, y: s.y, body: s.body_part, technique: s.technique });
  const dismiss = async (cue: ShotCue) => {
    try { await api(`/api/matches/${match.id}/shot-candidates/${cue.id}`, send('PUT', { status: cue.status === 'dismissed' ? 'pending' : 'dismissed' })); await refresh(); } catch (e) { notify.error((e as Error).message); }
  };
  const save = async () => {
    if (!draft || draft.x == null || draft.y == null) return;
    setBusy(true);
    try {
      const payload = { time_seconds: draft.time, team: draft.team, x: draft.x, y: draft.y, body_part: draft.body, technique: draft.technique,
        ...(draft.cue ? { candidate_id: draft.cue.id, shooter_track: draft.cue.track_id, shooter_number: draft.cue.number ?? undefined, run_id: analysis.analysis_run?.id } : {}) };
      if (draft.id) await api(`/api/events/${draft.id}`, send('PATCH', payload)); else await api(`/api/matches/${match.id}/shots`, send('POST', payload));
      await refresh(); setDraft(null); notify.notice('Shot saved.');
    } catch (e) { notify.error((e as Error).message); } finally { setBusy(false); }
  };
  if (analysis.shot_detection_status === 'unsupported_camera' && !shots.length) return <div className="card empty"><Target size={26}/><h3>Shots need a broadcast camera</h3><p>Automatic shot cues work on side-on footage. You can still add shots by hand.</p><button className="btn primary" onClick={() => open(blank())}><Plus size={16}/>Add a shot</button></div>;

  return <div className="shots">
    <div className="shots-main">
      <section className="card pad">
        <div className="xg">
          {(['A', 'B'] as const).map(t => <div key={t} className={t === 'B' ? 'right' : ''}>
            <span><i style={{ background: teamColor(match, t) }}/>{teamName(match, t)}</span>
            <strong>{shots.filter(s => s.team === t).length}<small> shots</small></strong>
            <span className="muted">{xg[t] != null ? `${xg[t]!.toFixed(2)} xG` : 'xG —'}</span>
          </div>)}
        </div>
        <Pitch shots={shots} match={match} selected={draft?.id ?? null} pending={draft} onPick={edit} onPlace={draft ? (x, y) => setDraft({ ...draft, x, y }) : undefined}/>
        <p className="hint">{draft ? 'Click the pitch where the shot was taken. Attack goes to the right.' : 'Saved shots appear on the pitch. Attack goes to the right.'}</p>
      </section>
      <section className="card pad">
        <div className="row-head"><h3 className="label">Saved shots</h3><button className="btn ghost small" onClick={() => open(blank(Number(video.current?.currentTime.toFixed(2) ?? 0)))}><Plus size={14}/>Add a shot</button></div>
        {shots.length ? <ul className="list">{shots.map(s => <li key={s.id} className={draft?.id === s.id ? 'on' : ''}>
          <button className="list-main" onClick={() => edit(s)}><span className="time-pill">{clock(s.time_seconds)}</span><i style={{ background: teamColor(match, s.team) }}/>
            <span>{teamName(match, s.team)}{s.shooter_number ? ` · #${s.shooter_number}` : ''}<span className="muted"> · {s.body_part}</span></span>
            <b>{s.xg == null ? '—' : `${s.xg.toFixed(2)} xG`}</b></button>
          <button className="icon-btn" title="Watch" aria-label="Watch" onClick={() => onWatch(s.time_seconds)}><Play size={14}/></button>
          <a className="icon-btn" title="Download clip" aria-label="Download clip" href={`/api/matches/${match.id}/highlights/${s.id}.mp4?padding=3`} download><Film size={14}/></a>
        </li>)}</ul> : <p className="hint">No shots saved yet. Check the cues on the right, or add one by hand.</p>}
      </section>
    </div>
    <aside className="shots-side">
      <section className="card pad">
        <video ref={video} className="mini-video" src={`/api/matches/${match.id}/video/original`} poster={`/api/matches/${match.id}/thumbnail`} controls playsInline preload="metadata"
          onTimeUpdate={e => { if (draft && !draft.id && !draft.cue) setDraft(d => d && { ...d, time: +e.currentTarget.currentTime.toFixed(2) }); }}/>
        {draft ? <div className="shot-form">
          <div className="row-head"><h3 className="label">{draft.id ? 'Edit shot' : 'New shot'}</h3><button className="icon-btn" aria-label="Close" onClick={() => setDraft(null)}><X size={15}/></button></div>
          <div className="options row">{(['A', 'B'] as const).map(t => <button key={t} className={`option ${draft.team === t ? 'on' : ''}`} onClick={() => setDraft({ ...draft, team: t })}><i style={{ background: teamColor(match, t) }}/><strong>{teamName(match, t)}</strong></button>)}</div>
          <div className="fields tight">
            <label>Time (sec)<input type="number" step={.1} min={0} max={match.duration} value={draft.time} onChange={e => setDraft({ ...draft, time: Number(e.target.value) })}/></label>
            <label>Body part<select value={draft.body} onChange={e => setDraft({ ...draft, body: e.target.value })}>{['Right Foot', 'Left Foot', 'Head', 'Other'].map(o => <option key={o}>{o}</option>)}</select></label>
          </div>
          <label>Technique<select value={draft.technique} onChange={e => setDraft({ ...draft, technique: e.target.value })}>{['Normal', 'Volley', 'Half Volley', 'Lob', 'Backheel', 'Diving Header', 'Overhead Kick'].map(o => <option key={o}>{o}</option>)}</select></label>
          <p className={`hint ${draft.x == null ? 'warn' : ''}`}>{draft.x == null ? 'Now click the pitch where the shot was taken.' : `Position set (${draft.x.toFixed(0)}, ${draft.y!.toFixed(0)}).`}</p>
          <button className="btn primary full" disabled={busy || draft.x == null} onClick={save}>{busy ? <LoaderCircle className="spin" size={16}/> : <Target size={16}/>}Save shot</button>
        </div> : <>
          <h3 className="label">Possible shots <span className="muted">{cues.filter(c => c.status !== 'dismissed').length}</span></h3>
          {cues.length ? <ul className="list cues">{cues.map(c => <li key={c.id} className={c.status === 'dismissed' ? 'dim' : ''}>
            <button className="list-main" disabled={c.status === 'dismissed'} onClick={() => open({ ...blank(+c.start.toFixed(2), c.team), cue: c })}>
              <span className="time-pill">{clock(c.start)}</span><i style={{ background: teamColor(match, c.team) }}/>
              <span>{teamName(match, c.team)}{c.number ? ` · #${c.number}` : ''}<span className="muted"> · {c.classification === 'likely_pass' ? 'maybe a pass' : 'possible shot'}</span></span>
            </button>
            <button className="btn ghost small" onClick={() => dismiss(c)}>{c.status === 'dismissed' ? 'Restore' : 'Not a shot'}</button>
          </li>)}</ul> : <p className="hint">No likely shots were found automatically. Add any you see by hand.</p>}
        </>}
      </section>
    </aside>
  </div>;
}

function Pitch({ shots, match, selected, pending, onPick, onPlace }: { shots: EventRecord[]; match: Match; selected: string | null; pending: Draft | null; onPick: (s: EventRecord) => void; onPlace?: (x: number, y: number) => void }) {
  const ref = useRef<SVGSVGElement>(null);
  return <svg ref={ref} className={`pitch ${onPlace ? 'placing' : ''}`} viewBox="-4 -4 128 88" onClick={e => {
    if (!onPlace || !ref.current) return;
    const p = ref.current.createSVGPoint(); p.x = e.clientX; p.y = e.clientY;
    const q = p.matrixTransform(ref.current.getScreenCTM()!.inverse());
    onPlace(Math.round(Math.min(120, Math.max(0, q.x)) * 10) / 10, Math.round(Math.min(80, Math.max(0, q.y)) * 10) / 10);
  }}>
    <rect x={-4} y={-4} width={128} height={88} rx={3} className="turf"/>
    {Array.from({ length: 6 }, (_, i) => <rect key={i} x={i * 20} y={0} width={10} height={80} className="stripe"/>)}
    <g className="lines"><rect x={0} y={0} width={120} height={80}/><line x1={60} y1={0} x2={60} y2={80}/><circle cx={60} cy={40} r={9.15}/>
      <rect x={0} y={18} width={18} height={44}/><rect x={102} y={18} width={18} height={44}/><rect x={0} y={30} width={6} height={20}/><rect x={114} y={30} width={6} height={20}/>
      <circle cx={12} cy={40} r={.5}/><circle cx={108} cy={40} r={.5}/><circle cx={60} cy={40} r={.5}/></g>
    {shots.map(s => <g key={s.id} className="shot" onClick={e => { e.stopPropagation(); onPick(s); }}>
      <circle cx={s.x} cy={s.y} r={1.4 + (s.xg ?? .05) * 4} fill={teamColor(match, s.team)} fillOpacity={.85} stroke={selected === s.id ? '#fbbf24' : '#0b1220'} strokeWidth={selected === s.id ? .8 : .4}/>
    </g>)}
    {pending?.x != null && !pending.id && <circle cx={pending.x} cy={pending.y!} r={2} fill="none" stroke="#fbbf24" strokeWidth={.7} strokeDasharray="1 .7"/>}
  </svg>;
}
