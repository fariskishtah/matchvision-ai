import { useMemo, useState } from 'react';
import type { RefObject } from 'react';
import { ArrowDownToLine, ChevronLeft, ChevronRight, Check, CircleHelp, Play, Target } from 'lucide-react';
import type { Analysis, Frame, Match } from './App';

const clock = (seconds: number) => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}.${String(Math.floor((seconds % 1) * 10))}`;
const share = (value: number | null | undefined) => value == null ? '—' : `${(value * 100).toFixed(1)}%`;
const stateLabel = (state: string, match: Match) => state === 'A' ? match.team_a : state === 'B' ? match.team_b : state === 'contested' ? 'Contested' : 'Unknown';

export function MatchStudio({ match, analysis, videoRef, videoTime, onTime, refresh, onError, onNotice, onShots }: {
  match: Match; analysis: Analysis; videoRef: RefObject<HTMLVideoElement | null>; videoTime: number;
  onTime: (time: number) => void; refresh: () => Promise<void>; onError: (message: string) => void;
  onNotice: (message: string) => void; onShots: () => void;
}) {
  const [speed, setSpeed] = useState(1);
  const [showBoxes, setShowBoxes] = useState(true);
  const [showBall, setShowBall] = useState(true);
  const [mode, setMode] = useState<'original' | 'annotated'>('annotated');
  const [reviewOpen, setReviewOpen] = useState(false);
  const [start, setStart] = useState(0);
  const [end, setEnd] = useState(1);
  const [team, setTeam] = useState('A');
  const [reason, setReason] = useState('Verified from video');
  const [saving, setSaving] = useState(false);
  const frames = analysis.frames;
  const nearestFrame = useMemo(() => frames.reduce<Frame | null>((best, item) => !best || Math.abs(item.time_seconds - videoTime) < Math.abs(best.time_seconds - videoTime) ? item : best, null), [frames, videoTime]);
  const run = analysis.analysis_run;
  const runStart = frames[0]?.time_seconds ?? 0;
  const runEnd = analysis.possession_intervals.at(-1)?.end ?? runStart;
  const frame = videoTime + .001 >= runStart && videoTime <= runEnd ? nearestFrame : null;
  const offset = mode === 'annotated' ? runStart : 0;
  const revision = `${run?.id || "pending"}-${analysis.review_revision}`;
  const step = (direction: number) => {
    const current = frame ? frames.indexOf(frame) : 0;
    const target = frames[Math.max(0, Math.min(frames.length - 1, current + direction))];
    if (target && videoRef.current) { videoRef.current.pause(); videoRef.current.currentTime = Math.max(0, target.time_seconds - offset); onTime(target.time_seconds); }
  };
  const seek = (seconds: number) => { if (videoRef.current) videoRef.current.currentTime = Math.max(0, seconds - offset); onTime(seconds); };
  const openReview = () => { const half = 0.25; setStart(Math.max(0, Number((videoTime - half).toFixed(2)))); setEnd(Math.min(match.duration, Number((videoTime + half).toFixed(2)))); setTeam(frame?.possession === 'B' ? 'B' : 'A'); setReviewOpen(true); };
  const saveReview = async () => {
    if (end <= start || !reason.trim()) return;
    setSaving(true);
    try {
      const response = await fetch(`/api/matches/${match.id}/possession-corrections`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ start, end, team, reason }) });
      if (!response.ok) throw new Error((await response.json()).detail || 'Could not save correction');
      await refresh(); setReviewOpen(false); onNotice('Review saved. Timeline and annotated video now use the corrected state.');
    } catch (error) { onError((error as Error).message); } finally { setSaving(false); }
  };
  const scale = Math.min(1, Number(run?.params.max_width || match.width) / match.width);
  const videoWidth = Math.round(match.width * scale), videoHeight = Math.round(match.height * scale);
  const shots = analysis.events.filter(event => event.kind === 'shot');
  const ready = Boolean(run);
  const possessionShares = analysis.summary.possession_share_all_frames;
  const allUnknown = possessionShares.unknown === 1;
  return <div className="studio">
    <div className="studio-main">
      <div className="studio-player-head"><div><span className="eyebrow">MATCH FILM ROOM</span><h2>Video review</h2></div><div className="segmented" aria-label="Video source"><button className={mode === 'annotated' ? 'on' : ''} onClick={() => setMode('annotated')}>Analysis</button><button className={mode === 'original' ? 'on' : ''} onClick={() => setMode('original')}>Original</button></div></div>
      <div className="studio-screen">{ready ? <><video key={`${mode}-${revision}`} ref={videoRef} src={`/api/matches/${match.id}/video/${mode}?revision=${revision}`} poster={`/api/matches/${match.id}/thumbnail`} controls playsInline preload="metadata" onLoadedMetadata={event => {
        const video = event.currentTarget;
        video.playbackRate = speed;
        video.currentTime = Math.min(video.duration, Math.max(0, videoTime - offset));
      }} onTimeUpdate={event => onTime(event.currentTarget.currentTime + offset)}/>{mode === 'original' && frame && <svg className="studio-overlay" viewBox={`0 0 ${videoWidth} ${videoHeight}`} preserveAspectRatio="none" aria-hidden="true">{showBoxes && frame.players.map((player, index) => <g key={`${player.track_id}-${index}`}><rect x={player.box[0]} y={player.box[1]} width={player.box[2] - player.box[0]} height={player.box[3] - player.box[1]} fill="none" stroke={player.team === 'A' ? '#84dba8' : player.team === 'B' ? '#ffb177' : '#d5dfe2'} strokeWidth="3"/><text x={player.box[0]} y={Math.max(17, player.box[1] - 6)} fill="white" fontSize="19">{player.team || '?'} #{player.track_id}</text></g>)}{showBall && frame.ball_x != null && <circle cx={frame.ball_x} cy={frame.ball_y!} r="13" fill="none" stroke="#f8e29a" strokeWidth="4" strokeDasharray={frame.ball_status === 'predicted' ? "6 5" : undefined}/>}</svg>}</> : <div className="studio-unavailable"><Play size={36}/><strong>Video analysis is preparing</strong><span>The original clip is saved; processing must finish before frame review.</span></div>}</div>
      <div className="studio-controls"><button onClick={() => step(-1)} disabled={!frames.length} aria-label="Previous analyzed frame"><ChevronLeft size={18}/> Previous frame</button><span>{clock(videoTime)}</span><button onClick={() => step(1)} disabled={!frames.length} aria-label="Next analyzed frame">Next frame <ChevronRight size={18}/></button><button className="studio-review-action" onClick={openReview} disabled={!frames.length}><Check size={17}/> Correct this moment</button></div>
      <div className="studio-options" aria-label="Playback controls">
        <label>Speed <select value={speed} onChange={event => {
          const rate = Number(event.target.value);
          setSpeed(rate);
          if (videoRef.current) videoRef.current.playbackRate = rate;
        }}>{[.25, .5, 1, 1.5, 2].map(rate => <option key={rate} value={rate}>{rate}×</option>)}</select></label>
        {mode === 'original' && <>
          <label><input type="checkbox" checked={showBoxes} onChange={event => setShowBoxes(event.target.checked)}/> Player boxes</label>
          <label><input type="checkbox" checked={showBall} onChange={event => setShowBall(event.target.checked)}/> Ball marker</label>
        </>}
      </div>
      <div className="studio-timeline panel">
        <div className="studio-section-heading"><h3>Possession sequences</h3><span>{frames.length} sampled frames</span></div>
        {analysis.possession_intervals.length ? <div className="studio-timeline-bar" aria-label="Seek by possession sequence">
          {analysis.possession_intervals.map(interval => {
            const label = `${clock(interval.start)}–${clock(interval.end)} · ${stateLabel(interval.state, match)}${interval.reviewed ? ' · reviewed' : ''}`;
            return <button key={interval.start} className={`state-${interval.state}`}
              style={{ flexGrow: interval.duration }} aria-current={videoTime >= interval.start && videoTime < interval.end ? 'true' : undefined}
              title={label} aria-label={label} onClick={() => seek(interval.start)}/>;
          })}
        </div> : <p className="panel-note">Timeline appears after analysis.</p>}
        <div className="studio-legend"><span><i className="state-A"/>{match.team_a}</span><span><i className="state-B"/>{match.team_b}</span><span><i className="state-contested"/>Contested</span><span><i className="state-unknown"/>Unknown</span></div>
      </div>
      <div className="studio-events panel"><div className="studio-section-heading"><div><span className="eyebrow">VIDEO LINKED</span><h3>Reviewed events</h3></div><button className="text-action" onClick={onShots}>Review shots →</button></div>{shots.length ? shots.map(event => <button key={event.id} onClick={() => seek(event.time_seconds)}><Target size={17}/><strong>{clock(event.time_seconds)}</strong><span>{stateLabel(event.team, match)} shot</span><b>{event.xg == null ? 'xG unavailable' : `${event.xg.toFixed(2)} xG`}</b></button>) : <p className="panel-note">No verified shot events. Review a shot while watching the video to add one.</p>}</div>
    </div>
    <aside className="studio-rail"><div className="studio-score panel"><span className="eyebrow">MATCH INTELLIGENCE</span><div className="studio-score-line"><div><i style={{ background: match.color_a }}/><strong>{match.team_a}</strong></div><span>VS</span><div><i style={{ background: match.color_b }}/><strong>{match.team_b}</strong></div></div><p>{match.match_type.replaceAll('_', ' ')} · {clock(match.duration)} footage</p></div><div className="studio-live panel"><div className="studio-section-heading"><div><span className="eyebrow">CURRENT FRAME</span><h3>{clock(videoTime)}</h3></div><span className={`studio-state state-${frame?.possession || 'unknown'}`}>{frame ? stateLabel(frame.possession, match) : 'No data'}</span></div><dl><div><dt>Ball</dt><dd>{frame?.ball_status === 'observed' && frame.ball_source?.endsWith('_motion') ? 'Observed by motion' : frame?.ball_status?.replaceAll('_', ' ') || '—'}</dd></div><div><dt>Confidence</dt><dd>{frame?.ball_confidence?.toFixed(2) ?? '—'}</dd></div><div><dt>Player boxes</dt><dd>{frame?.players.length ?? '—'}</dd></div><div><dt>Decision</dt><dd>{frame?.possession_reason.replaceAll('_', ' ') || '—'}</dd></div></dl>{frame?.possession_reason === 'manual_review' && <div className="studio-reviewed"><Check size={15}/> Human reviewed frame</div>}</div><div className="studio-summary panel"><span className="eyebrow">EVIDENCE COVERAGE</span><h3>Possession and coverage</h3><div className="studio-split"><span>{match.team_a}<b>{allUnknown ? 'N/A' : share(possessionShares.A)}</b></span><span>{match.team_b}<b>{allUnknown ? 'N/A' : share(possessionShares.B)}</b></span></div><div className="studio-coverage"><div style={{ width: `${(analysis.summary.possession_share_all_frames.A || 0) * 100}%`, background: '#62c997' }}/><div style={{ width: `${(analysis.summary.possession_share_all_frames.B || 0) * 100}%`, background: '#eea471' }}/></div><p>Unknown {share(analysis.summary.possession_share_all_frames.unknown)} · Ball observed {analysis.summary.ball_observed_frames}/{analysis.summary.frames} frames{Boolean(analysis.summary.ball_motion_frames) && ` (${analysis.summary.ball_motion_frames} by motion)`}</p><div className="studio-evidence"><CircleHelp size={16}/><span>{analysis.evidence_assessment.level.replaceAll('_', ' ')} evidence. Unknown frames remain unassigned.</span></div></div><a className="studio-export" href={`/api/matches/${match.id}/export/annotated.mp4`} download><ArrowDownToLine size={17}/> Export reviewed video</a></aside>
    {reviewOpen && <div className="studio-modal-backdrop" role="presentation" onMouseDown={event => { if (event.target === event.currentTarget) setReviewOpen(false); }}><div className="studio-modal panel" role="dialog" aria-modal="true" aria-labelledby="review-title"><span className="eyebrow">VIDEO LINKED CORRECTION</span><h2 id="review-title">Review possession</h2><p>Correct the selected time range. The original model decision stays in the audit trail.</p><div className="form-grid compact"><label>Start (seconds)<input type="number" min="0" max={match.duration} step="0.01" value={start} onChange={event => setStart(Number(event.target.value))}/></label><label>End (seconds)<input type="number" min="0" max={match.duration} step="0.01" value={end} onChange={event => setEnd(Number(event.target.value))}/></label></div><label>Reviewed state<select value={team} onChange={event => setTeam(event.target.value)}><option value="A">{match.team_a}</option><option value="B">{match.team_b}</option><option value="contested">Contested</option><option value="unknown">Unknown</option></select></label><label>Evidence note<input value={reason} onChange={event => setReason(event.target.value)}/></label><div className="studio-modal-actions"><button className="btn outline" onClick={() => setReviewOpen(false)}>Cancel</button><button className="btn primary" disabled={saving || end <= start || end > match.duration || !reason.trim()} onClick={saveReview}>{saving ? 'Saving…' : 'Save correction'}</button></div></div></div>}
  </div>;
}
