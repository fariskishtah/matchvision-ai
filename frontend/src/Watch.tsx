import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { PointerEvent as ReactPointerEvent, ReactNode } from 'react';
import { ChevronLeft, ChevronRight, Maximize2, Pause, Pencil, Play, RotateCcw } from 'lucide-react';
import { currentInterval, recentPossession } from './possession';
import { api, clock, send, teamColor, teamName } from './api';
import type { Analysis, Frame, Match, Player } from './api';
import type { Notify } from './App';
import { motion } from 'motion/react';
import { Count, ease } from './motion';

const WINDOW = 60;
const TRAIL = 1.2;
const GOLD = '#fbbf24';

type Overlay = { start: number; end: number; key: string; frames: Frame[] };
type Shown = { players: (Player & { box: number[] })[]; ball: { x: number; y: number; predicted: boolean } | null; frame: Frame };

/** First index whose time is >= t. */
function lowerBound(frames: Frame[], t: number) {
  let lo = 0, hi = frames.length;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (frames[mid].time_seconds < t) lo = mid + 1; else hi = mid; }
  return lo;
}

/** Blend two analysed frames so boxes glide between samples instead of jumping. */
function blend(frames: Frame[], t: number, gap: number): Shown | null {
  const i = lowerBound(frames, t);
  const next = frames[i], prev = frames[i - 1] ?? (next && next.time_seconds - t < gap ? next : undefined);
  if (!prev) return null;
  if (!next || next === prev || next.time_seconds - prev.time_seconds > gap * 2.5) {
    if (Math.abs(t - prev.time_seconds) > gap * 1.5) return null;
    return { frame: prev, players: prev.players, ball: prev.ball_x != null && ['observed', 'predicted', 'estimated'].includes(prev.ball_status) ? { x: prev.ball_x, y: prev.ball_y!, predicted: prev.ball_status !== 'observed' } : null };
  }
  const a = Math.min(1, Math.max(0, (t - prev.time_seconds) / (next.time_seconds - prev.time_seconds)));
  // Show the nearer sample's players, gliding each one towards (or from) its position in the other sample.
  const [base, other] = a < .5 ? [prev, next] : [next, prev];
  const lookup = new Map(other.players.map(p => [p.track_id, p]));
  const players = base.players.map(p => {
    const q = p.track_id >= 0 ? lookup.get(p.track_id) : undefined;
    if (!q) return p;
    const [from, to] = base === prev ? [p, q] : [q, p];
    return { ...p, number: p.number ?? q.number, box: from.box.map((v, k) => v + (to.box[k] - v) * a) };
  });
  const seen = (f: Frame) => f.ball_x != null && ['observed', 'predicted', 'estimated'].includes(f.ball_status);
  let ball: Shown['ball'] = null;
  if (seen(prev) && seen(next)) ball = { x: prev.ball_x! + (next.ball_x! - prev.ball_x!) * a, y: prev.ball_y! + (next.ball_y! - prev.ball_y!) * a, predicted: prev.ball_status !== 'observed' || next.ball_status !== 'observed' };
  else if (seen(prev) && a < .5) ball = { x: prev.ball_x!, y: prev.ball_y!, predicted: prev.ball_status !== 'observed' };
  return { frame: a < .5 ? prev : next, players, ball };
}

export function Watch({ match, analysis, time, onTime, refresh, notify }: {
  match: Match; analysis: Analysis; time: number; onTime: (t: number) => void; refresh: () => Promise<void>; notify: Notify;
}) {
  const run = analysis.analysis_run;
  const video = useRef<HTMLVideoElement>(null);
  const stage = useRef<HTMLDivElement>(null);
  const [now, setNow] = useState(time);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [show, setShow] = useState({ players: true, trail: true, labels: true });
  const [overlay, setOverlay] = useState<Overlay | null>(null);
  const [numberEdit, setNumberEdit] = useState<{ track: number; value: string } | null>(null);
  const [fix, setFix] = useState<{ start: number; end: number; state: string; note: string } | null>(null);
  const [saving, setSaving] = useState(false);

  const scale = Math.min(1, Number(run?.params.max_width || match.width) / match.width);
  const W = Math.round(match.width * scale), H = Math.round(match.height * scale);
  const gap = Number(run?.params.frame_stride || 1) / match.fps;
  const runStart = Number(run?.params.start_seconds ?? 0);
  const runEnd = Math.max(runStart + 1, analysis.possession_intervals.at(-1)?.end ?? Number(run?.params.end_seconds ?? match.duration));
  const key = `${run?.id}-${analysis.review_revision}-${analysis.corrections_revision ?? ''}`;
  const windowStart = Math.max(0, Math.floor(now / 40) * 40 - 10);

  useEffect(() => {
    if (!run) return;
    const start = windowStart, end = start + WINDOW, request = new AbortController();
    fetch(`/api/matches/${match.id}/frames?start=${start}&end=${end}&job_id=${run.id}`, { signal: request.signal })
      .then(r => r.ok ? r.json() : Promise.reject(new Error('Could not load player positions')))
      .then(data => setOverlay({ start, end, key, frames: data.frames }))
      .catch(e => { if (!request.signal.aborted) notify.error(e.message); });
    return () => request.abort();
  }, [windowStart, run, key, match.id, notify]);

  // Smooth clock while playing; timeupdate alone only fires a few times per second.
  useEffect(() => {
    if (!playing) return;
    const v = video.current as (HTMLVideoElement & { requestVideoFrameCallback?: (cb: (n: number, m: { mediaTime: number }) => void) => number; cancelVideoFrameCallback?: (id: number) => void }) | null;
    if (!v) return;
    let id = 0;
    // Prefer the time of the frame actually on screen, so boxes stay glued to players.
    if (v.requestVideoFrameCallback) {
      const tick = (_: number, meta: { mediaTime: number }) => { setNow(meta.mediaTime); id = v.requestVideoFrameCallback!(tick); };
      id = v.requestVideoFrameCallback(tick);
      return () => v.cancelVideoFrameCallback?.(id);
    }
    const tick = () => { setNow(v.currentTime); id = requestAnimationFrame(tick); };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [playing]);
  useEffect(() => { if (!playing) onTime(now); }, [playing, now, onTime]);

  const frames = overlay && overlay.key === key && now >= overlay.start && now <= overlay.end ? overlay.frames : [];
  const shown = useMemo(() => frames.length ? blend(frames, now, gap) : null, [frames, now, gap]);
  const trail = useMemo(() => {
    if (!show.trail || !frames.length) return [] as [number, number][][];
    const segments: [number, number][][] = []; let current: [number, number][] = []; let last: Frame | null = null;
    for (let i = lowerBound(frames, now - TRAIL); i < frames.length && frames[i].time_seconds <= now; i++) {
      const f = frames[i];
      if (f.ball_x == null || f.ball_status !== 'observed') continue;
      if (last && (f.time_seconds - last.time_seconds > .4 || Math.hypot(f.ball_x - last.ball_x!, f.ball_y! - last.ball_y!) > W * .12)) { if (current.length > 1) segments.push(current); current = []; }
      current.push([f.ball_x, f.ball_y!]); last = f;
    }
    if (current.length > 1) segments.push(current);
    return segments;
  }, [frames, now, show.trail, W]);

  const seek = useCallback((t: number) => {
    const target = Math.max(0, Math.min(match.duration, t));
    if (video.current) video.current.currentTime = target;
    setNow(target);
  }, [match.duration]);
  const toggle = useCallback(() => { const v = video.current; if (!v) return; if (v.paused) void v.play(); else v.pause(); }, []);
  const step = useCallback((dir: number) => {
    video.current?.pause();
    const source = frames.length ? frames : analysis.frames;
    const i = lowerBound(source, now + (dir > 0 ? gap * .5 : -gap * .5));
    const target = source[dir > 0 ? i : i - 1];
    if (target) seek(target.time_seconds);
  }, [frames, analysis.frames, now, gap, seek]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest('input, select, textarea, [role=dialog]')) return;
      if (e.code === 'Space') { e.preventDefault(); toggle(); }
      if (e.code === 'ArrowRight') { e.preventDefault(); step(1); }
      if (e.code === 'ArrowLeft') { e.preventDefault(); step(-1); }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [toggle, step]);

  const frame = shown?.frame ?? null;
  const moment = currentInterval(analysis.possession_intervals, now);
  const state = moment?.state ?? frame?.timeline_state ?? frame?.possession;
  const live = state !== 'non_play';
  const controller = frame?.controller_track != null && state === frame.timeline_state && (state === 'A' || state === 'B')
    ? shown?.players.find(p => p.track_id === frame.controller_track) : undefined;
  const control = !moment && !frame ? null : !live ? { label: 'Replay or break', color: '#64748b' }
    : state === 'A' || state === 'B' ? { label: `${teamName(match, state)}${controller?.number ? ` · #${controller.number}` : ''}`, color: teamColor(match, state) }
    : { label: state === 'contested' ? 'Contested' : state === 'free' ? 'Loose ball' : 'Unclear', color: '#94a3b8' };
  const headline = analysis.summary.possession_headline;
  const model = analysis.summary.model_possession_headline;
  const split = headline?.estimated_percent ?? headline?.percent ?? null;
  const hudSplit = recentPossession(analysis.possession_carried ?? [], now, headline?.minimums?.window_seconds);
  const coverage = model ?? headline;
  const ballRate = analysis.summary.frames ? Math.round(analysis.summary.ball_observed_frames / analysis.summary.frames * 100) : 0;
  const openCues = analysis.shot_candidates.filter(c => c.status !== 'dismissed' && !c.reviewed_event_id).length;

  const saveNumber = async (clear = false) => {
    if (!numberEdit || !run) return;
    try {
      await api(`/api/matches/${match.id}/runs/${run.id}/tracks/${numberEdit.track}/number`, send('PUT', { number: clear ? null : Number(numberEdit.value), reason: 'Verified from video' }));
      setNumberEdit(null); await refresh(); notify.notice(clear ? 'Shirt number cleared.' : `Saved as #${numberEdit.value}.`);
    } catch (e) { notify.error((e as Error).message); }
  };
  const saveFix = async () => {
    if (!fix) return;
    if (fix.end - fix.start > 15 && !window.confirm(
      `Replace ${(fix.end - fix.start).toFixed(1)} seconds with one decision? This also overrides replay and break labels.`
    )) return;
    setSaving(true);
    try {
      await api(`/api/matches/${match.id}/possession-corrections`, send('POST', { start: fix.start, end: fix.end, team: fix.state, reason: fix.note || 'Verified from video' }));
      setFix(null); await refresh(); notify.notice('Correction saved. Possession is updated.');
    } catch (e) { notify.error((e as Error).message); } finally { setSaving(false); }
  };

  if (!run) return <div className="card empty"><Play size={28}/><h3>Analysis not ready yet</h3><p>Players, ball and possession appear here when the analysis finishes.</p></div>;
  const label = (p: Player) => p.class === 'referee' || (p.team !== 'A' && p.team !== 'B') ? null : p.number ? `${p.team} ${p.number}` : p.team;

  return <div className="watch">
    <div className="watch-main">
      <div className="stage" ref={stage} style={{ aspectRatio: `${W} / ${H}` }}>
        <video ref={video} src={`/api/matches/${match.id}/video/original`} poster={`/api/matches/${match.id}/thumbnail`} playsInline preload="auto"
          onLoadedMetadata={e => { e.currentTarget.currentTime = Math.min(e.currentTarget.duration, Math.max(0, time)); e.currentTarget.playbackRate = speed; }}
          onPlay={() => setPlaying(true)} onPause={e => { setPlaying(false); setNow(e.currentTarget.currentTime); }} onSeeked={e => setNow(e.currentTarget.currentTime)}
          onTimeUpdate={e => { if (!playing) setNow(e.currentTarget.currentTime); }}/>
        <svg className="overlay" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" onClick={toggle}>
          {shown && show.trail && trail.map((seg, s) => seg.slice(1).map((pt, k) => {
            const prev = seg[k]; const fade = (k + 1) / seg.length;
            return <line key={`${s}-${k}`} x1={prev[0]} y1={prev[1]} x2={pt[0]} y2={pt[1]} stroke={GOLD} strokeOpacity={.15 + fade * .75} strokeWidth={W / 420 + fade * W / 500} strokeLinecap="round"/>;
          }))}
          {shown && show.players && live && shown.players.map((p, i) => {
            const [l, t, r, b] = p.box; const cx = (l + r) / 2, rx = Math.max((r - l) * .62, W / 160), ry = rx * .32;
            const referee = p.class === 'referee'; const color = referee ? '#111827' : teamColor(match, p.team); const onBall = controller?.track_id === p.track_id;
            const text = label(p); const font = Math.max(11, W / 120);
            return <g key={`${p.track_id}-${i}`} className="player" onClick={e => { e.stopPropagation(); if (p.track_id >= 0 && !referee) setNumberEdit({ track: p.track_id, value: p.number ? String(p.number) : '' }); }}>
              <rect x={l} y={t} width={r - l} height={b - t} fill="transparent"/>
              <ellipse cx={cx} cy={b} rx={rx} ry={ry} fill={color} fillOpacity={.28} stroke="#0b1220" strokeOpacity={.55} strokeWidth={W / 380}/>
              <ellipse cx={cx} cy={b} rx={rx} ry={ry} fill="none" stroke={onBall ? GOLD : color} strokeWidth={onBall ? W / 300 : W / 560}/>
              {onBall && <path d={`M${cx - font * .45} ${t - font * .9} L${cx + font * .45} ${t - font * .9} L${cx} ${t - font * .25} Z`} fill={GOLD}/>}
              {text && show.labels && <g transform={`translate(${cx} ${t - (onBall ? font * 1.5 : font * .5)})`}>
                <rect x={-font * (text.length > 1 ? 1.5 : .95)} y={-font * 1.1} width={font * (text.length > 1 ? 3 : 1.9)} height={font * 1.25} rx={font * .3} fill={color} stroke="#0b1220" strokeOpacity={.6} strokeWidth={1}/>
                <text y={-font * .12} textAnchor="middle" fontSize={font} className="num" fill={readable(color)}>{text}</text>
              </g>}
            </g>;
          })}
          {shown?.ball && live && <g className="ball">
            <circle cx={shown.ball.x} cy={shown.ball.y} r={Math.max(W / 190, 6)} fill={shown.ball.predicted ? 'none' : GOLD} stroke={shown.ball.predicted ? GOLD : '#0b1220'} strokeWidth={shown.ball.predicted ? W / 640 : W / 900} strokeDasharray={shown.ball.predicted ? '4 3' : undefined}/>
          </g>}
        </svg>
        <div className="hud">
          <span className="hud-title">Possession · Last 60 s</span>
          {hudSplit ? <><div className="hud-teams"><span><i style={{ background: match.color_a }}/>{hudSplit.A}%</span><span>{hudSplit.B}%<i style={{ background: match.color_b }}/></span></div>
          <div className="hud-bar"><span style={{ width: `${hudSplit.A}%`, background: match.color_a, transition: 'width .6s' }}/><span style={{ width: `${hudSplit.B}%`, background: match.color_b, transition: 'width .6s' }}/></div>
          </> : <span className="hud-now">Too little clear control</span>}
          {control && <span className="hud-now"><i style={{ background: control.color }}/>{control.label}</span>}
        </div>
        {!playing && <button className="big-play" onClick={toggle} aria-label="Play"><Play size={28} fill="currentColor"/></button>}
      </div>
      <Timeline match={match} analysis={analysis} start={runStart} end={runEnd} now={now} onSeek={seek}/>
      <div className="controls">
        <button className="icon-btn solid" onClick={toggle} aria-label={playing ? 'Pause' : 'Play'}>{playing ? <Pause size={18} fill="currentColor"/> : <Play size={18} fill="currentColor"/>}</button>
        <button className="icon-btn" onClick={() => seek(now - 5)} aria-label="Back 5 seconds" title="Back 5 s"><RotateCcw size={16}/></button>
        <button className="icon-btn" onClick={() => step(-1)} aria-label="Previous frame" title="Previous frame (←)"><ChevronLeft size={18}/></button>
        <button className="icon-btn" onClick={() => step(1)} aria-label="Next frame" title="Next frame (→)"><ChevronRight size={18}/></button>
        <span className="time">{clock(now)}<span className="muted"> / {clock(match.duration)}</span></span>
        <div className="spacer"/>
        {([['players', 'Players'], ['trail', 'Ball trail'], ['labels', 'Labels']] as const).map(([k, text]) =>
          <button key={k} className={show[k] ? 'chip on' : 'chip'} onClick={() => setShow(s => ({ ...s, [k]: !s[k] }))} aria-pressed={show[k]}>{text}</button>)}
        <select className="speed" value={speed} aria-label="Speed" onChange={e => { const r = Number(e.target.value); setSpeed(r); if (video.current) video.current.playbackRate = r; }}>
          {[.25, .5, 1, 1.5, 2].map(r => <option key={r} value={r}>{r}×</option>)}
        </select>
        <button className="icon-btn" onClick={() => stage.current?.requestFullscreen?.()} aria-label="Full screen"><Maximize2 size={16}/></button>
      </div>
    </div>

    <aside className="watch-side">
      <section className="card pad">
        <h3 className="label">Possession · Full analysis</h3>
        {headline?.evidence === 'none' && <p className="hint warn">Default split · insufficient control data</p>}
        {split ? <>
          <div className="split">
            <div><strong><Count value={split.A} suffix="%"/></strong><span><i style={{ background: match.color_a }}/>{match.team_a}</span></div>
            <div className="right"><strong><Count value={split.B} suffix="%"/></strong><span>{match.team_b}<i style={{ background: match.color_b }}/></span></div>
          </div>
          <div className="bar"><motion.span initial={{ width: '50%' }} animate={{ width: `${split.A}%` }} transition={{ duration: .8, ease }} style={{ background: match.color_a }}/><motion.span initial={{ width: '50%' }} animate={{ width: `${split.B}%` }} transition={{ duration: .8, ease }} style={{ background: match.color_b }}/></div>
          {headline && <>
            {headline.evidence !== 'none' && headline.measured_percent &&
              <p className="hint">Estimate before rounding · {headline.measured_percent.A}% / {headline.measured_percent.B}%</p>}
            {coverage?.control_coverage != null &&
              <p className={coverage.control_coverage < .2 ? 'hint warn' : 'hint'}>
                {coverage.control_coverage < .2 && 'Low coverage · '}Model detected control in {(100 * coverage.control_coverage).toFixed(1)}% of live play.
              </p>}
            {model && <p className="hint warn">{headline.reviewed_seconds.toFixed(1)} s manually edited.
              {' '}Model alone · {model.evidence === 'measured' && model.measured_percent
                ? `${model.measured_percent.A}% / ${model.measured_percent.B}%` : 'Insufficient data'}</p>}
            <details className="hint"><summary>How it was calculated</summary>
              <p>Direct control including reviews · {headline.confirmed_control_seconds.toFixed(1)} s
                {headline.confirmed_percent && ` (${headline.confirmed_percent.A}% / ${headline.confirmed_percent.B}%)`}</p>
              <p>Estimated between touches · {(headline.carried_seconds ?? 0).toFixed(1)} s</p>
              <p>Live play · {headline.live_seconds.toFixed(1)} s. Unassigned time is excluded from the split. The display rounds to tens and caps the leader at 80%.</p>
            </details>
          </>}
          {(analysis.possession_windows?.length ?? 0) > 1 && <PossessionWindows match={match} windows={analysis.possession_windows!} now={now} onSeek={seek}/>}
        </> : <p className="hint">Not enough clear play to estimate possession yet.</p>}
      </section>
      <section className="card pad">
        <h3 className="label">This moment <span className="muted">{clock(now)}</span></h3>
        <dl className="facts">
          <div><dt>On the ball</dt><dd>{control ? <><i style={{ background: control.color }}/>{control.label}</> : '—'}</dd></div>
          <div><dt>Ball</dt><dd>{!frame ? '—' : frame.ball_status === 'observed' ? 'Seen' : ['predicted', 'estimated'].includes(frame.ball_status) ? 'Estimated' : 'Not found'}</dd></div>
          <div><dt>Players in view</dt><dd>{frame ? frame.players.length : '—'}</dd></div>
        </dl>
        <button className="btn ghost full" disabled={!frame} onClick={() => setFix({ start: Math.max(runStart, +(now - 1).toFixed(2)), end: Math.min(runEnd, match.duration, +(now + 1).toFixed(2)), state: state ?? 'unknown', note: '' })}><Pencil size={15}/>Correct this moment</button>
      </section>
      <section className="card pad">
        <h3 className="label">Analysis</h3>
        <dl className="facts">
          <div><dt>Ball found</dt><dd>{ballRate}% of frames</dd></div>
          <div><dt>Covered</dt><dd>{clock(runStart)}–{clock(runEnd)}</dd></div>
          <div><dt>Shots to review</dt><dd>{openCues}</dd></div>
        </dl>
        <details className="advanced"><summary>How to read this</summary><ul className="notes">{analysis.limitations.map(l => <li key={l}>{l}</li>)}<li>Click a player to confirm their shirt number. Space plays and pauses; ← → step one analysed frame.</li></ul></details>
      </section>
    </aside>

    {numberEdit && <Modal title={`Shirt number · player ${numberEdit.track}`} onClose={() => setNumberEdit(null)}>
      <p className="hint">Only confirm a number you can read. It applies to this tracked player in this analysis.</p>
      <label>Shirt number<input autoFocus type="number" min={1} max={99} value={numberEdit.value} onChange={e => setNumberEdit({ ...numberEdit, value: e.target.value })}/></label>
      <div className="modal-actions"><button className="btn ghost" onClick={() => saveNumber(true)}>Clear</button><button className="btn primary" disabled={!numberEdit.value || +numberEdit.value < 1 || +numberEdit.value > 99} onClick={() => saveNumber()}>Save</button></div>
    </Modal>}
    {fix && <Modal title="Correct possession" onClose={() => setFix(null)}>
      <p className="hint">Set who really had the ball in this stretch. The model's call is kept in the history.</p>
      <div className="fields tight">
        <label>From (sec)<input type="number" step={.1} min={0} value={fix.start} onChange={e => setFix({ ...fix, start: Number(e.target.value) })}/></label>
        <label>To (sec)<input type="number" step={.1} min={0} value={fix.end} onChange={e => setFix({ ...fix, end: Number(e.target.value) })}/></label>
      </div>
      <div className="options row">{[['A', match.team_a], ['B', match.team_b], ['contested', 'Contested'], ['free', 'Loose ball'], ['unknown', 'Unclear'], ['non_play', 'Not live']].map(([k, text]) =>
        <button key={k} className={`option ${fix.state === k ? 'on' : ''}`} onClick={() => setFix({ ...fix, state: k })}>{(k === 'A' || k === 'B') && <i style={{ background: teamColor(match, k) }}/>}<strong>{text}</strong></button>)}</div>
      <label>Note (optional)<input value={fix.note} onChange={e => setFix({ ...fix, note: e.target.value })} placeholder="Verified from video"/></label>
      <div className="modal-actions"><button className="btn ghost" onClick={() => setFix(null)}>Cancel</button><button className="btn primary" disabled={saving || fix.end <= fix.start || fix.start < runStart || fix.end > Math.min(runEnd, match.duration)} onClick={saveFix}>{saving ? 'Saving…' : 'Save'}</button></div>
    </Modal>}
  </div>;
}

function PossessionWindows({ match, windows, now, onSeek }: { match: Match; windows: NonNullable<Analysis['possession_windows']>; now: number; onSeek: (t: number) => void }) {
  const size = windows[0].end - windows[0].start;
  return <div className="pwin">
    <span className="label">By {size >= 120 ? `${Math.round(size / 60)} minutes` : 'minute'}</span>
    <div className="pwin-chart">
      {windows.map((w, i) => {
        const active = now >= w.start && now < w.end;
        return <button key={w.start} className={active ? 'pwin-col on' : 'pwin-col'} onClick={() => onSeek(w.start)}
          title={w.percent ? `${clock(w.start)}–${clock(w.end)}: ${match.team_a} ${w.percent.A}% · ${match.team_b} ${w.percent.B}% · ${w.confirmed_control_seconds.toFixed(1)} s direct` : `${clock(w.start)}–${clock(w.end)}: not enough clear play`}
          aria-label={w.percent ? `${clock(w.start)} to ${clock(w.end)}, ${match.team_a} ${w.percent.A} percent` : `${clock(w.start)} to ${clock(w.end)}, not enough clear play`}>
          {w.percent ? <>
            <motion.span initial={{ height: '50%' }} animate={{ height: `${w.percent.A}%` }} transition={{ duration: .6, ease, delay: i * .03 }} style={{ background: match.color_a }}/>
            <motion.span initial={{ height: '50%' }} animate={{ height: `${w.percent.B}%` }} transition={{ duration: .6, ease, delay: i * .03 }} style={{ background: match.color_b }}/>
          </> : <span className="pwin-none"/>}
        </button>;
      })}
    </div>
    <div className="pwin-axis"><span>{clock(windows[0].start)}</span><span>{clock(windows[windows.length - 1].end)}</span></div>
  </div>;
}

function Timeline({ match, analysis, start, end, now, onSeek }: { match: Match; analysis: Analysis; start: number; end: number; now: number; onSeek: (t: number) => void }) {
  const bar = useRef<HTMLDivElement>(null);
  const [hover, setHover] = useState<number | null>(null);
  const blocks = useMemo(() => {
    const out: { state: string; from: number; to: number; weak: boolean }[] = [];
    for (const iv of analysis.possession_intervals) {
      const state = iv.reviewed ? iv.state : iv.estimated_state ?? iv.state; const weak = Boolean(iv.fallback) && !iv.reviewed;
      const last = out.at(-1);
      if (last && last.state === state && last.weak === weak && iv.start - last.to < .5) last.to = iv.end;
      else out.push({ state, from: iv.start, to: iv.end, weak });
    }
    return out;
  }, [analysis.possession_intervals]);
  const at = (e: ReactPointerEvent) => { const r = bar.current!.getBoundingClientRect(); return start + Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)) * (end - start); };
  const pct = (t: number) => `${(t - start) / (end - start) * 100}%`;
  const color = (s: string) => s === 'A' ? match.color_a : s === 'B' ? match.color_b : s === 'non_play' ? 'transparent' : '#334155';
  return <div className="timeline">
    <div className="timeline-bar" ref={bar} role="slider" aria-label="Possession timeline" aria-valuemin={start} aria-valuemax={end} aria-valuenow={now}
      onPointerDown={e => { e.currentTarget.setPointerCapture(e.pointerId); onSeek(at(e)); }}
      onPointerMove={e => { setHover(at(e)); if (e.buttons === 1) onSeek(at(e)); }} onPointerLeave={() => setHover(null)}>
      {blocks.map(b => <span key={b.from} className={b.state === 'non_play' ? 'block off' : 'block'} style={{ left: pct(b.from), width: pct(start + b.to - b.from), background: color(b.state), opacity: b.weak ? .45 : 1 }}/>)}
      <span className="playhead" style={{ left: pct(Math.min(end, Math.max(start, now))) }}/>
      {hover != null && <span className="hover-time" style={{ left: pct(hover) }}>{clock(hover)}</span>}
    </div>
    <div className="legend"><span><i style={{ background: match.color_a }}/>{match.team_a}</span><span><i style={{ background: match.color_b }}/>{match.team_b}</span><span><i style={{ background: '#334155' }}/>Loose / unclear</span><span><i className="off"/>Replay or break</span></div>
  </div>;
}

export function Modal({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  useEffect(() => { const k = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose(); }; window.addEventListener('keydown', k); return () => window.removeEventListener('keydown', k); }, [onClose]);
  return <motion.div className="backdrop" onMouseDown={e => { if (e.target === e.currentTarget) onClose(); }} initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: .15 }}>
    <motion.div className="modal card pad" role="dialog" aria-modal="true" aria-label={title} initial={{ opacity: 0, y: 12, scale: .97 }} animate={{ opacity: 1, y: 0, scale: 1 }} transition={{ duration: .22, ease }}><h2>{title}</h2>{children}</motion.div>
  </motion.div>;
}

/** Dark or light text, whichever reads better on the team colour. */
function readable(hex: string) {
  const v = hex.replace('#', ''); if (v.length < 6) return '#0b1220';
  const [r, g, b] = [0, 2, 4].map(i => parseInt(v.slice(i, i + 2), 16));
  return r * .299 + g * .587 + b * .114 > 150 ? '#0b1220' : '#ffffff';
}
