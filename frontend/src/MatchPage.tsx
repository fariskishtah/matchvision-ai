import { useCallback, useEffect, useState } from 'react';
import { ArrowDownToLine, ArrowLeft, Check, FileJson, FileSpreadsheet, Film, LoaderCircle, RefreshCw, X } from 'lucide-react';
import { NavLink, useNavigate, useParams } from 'react-router-dom';
import { api, clock, duration, send, statusLabel, statusTone } from './api';
import type { Analysis, Match } from './api';
import type { Notify } from './App';
import { Watch } from './Watch';
import { Shots } from './Shots';
import { AnimatePresence, motion } from 'motion/react';
import { ease } from './motion';

const TABS = [['', 'Watch'], ['shots', 'Shots'], ['corrections', 'Corrections'], ['downloads', 'Downloads']] as const;

export function MatchPage({ id, notify }: { id: string; notify: Notify }) {
  const navigate = useNavigate();
  const tab = (useParams()['*'] ?? '').split('/')[0];
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [time, setTime] = useState(0);
  const refresh = useCallback(async () => setAnalysis(await api<Analysis>(`/api/matches/${id}/analysis`)), [id]);
  useEffect(() => { refresh().catch(e => notify.error(e.message)); }, [refresh, notify]);
  const status = analysis?.job?.status;
  useEffect(() => {
    if (status !== 'running' && status !== 'queued') return;
    const timer = window.setInterval(() => refresh().catch(e => notify.error(e.message)), 2000);
    return () => window.clearInterval(timer);
  }, [status, refresh, notify]);
  if (!analysis) return <div className="loading"><LoaderCircle className="spin"/>Loading match…</div>;
  const match: Match = { ...analysis.match, job: analysis.job };
  const job = analysis.job;
  const reanalyze = async () => {
    if (!window.confirm('Run a new analysis of this match? The current one stays until the new one finishes.')) return;
    try { await api(`/api/matches/${id}/analyze`, send('POST', analysis.analysis_run?.params ?? {})); await refresh(); notify.notice('New analysis queued.'); } catch (e) { notify.error((e as Error).message); }
  };
  const jobAction = async (action: 'cancel' | 'retry') => {
    try { await api(`/api/jobs/${job!.id}/${action}`, { method: 'POST' }); await refresh(); } catch (e) { notify.error((e as Error).message); }
  };
  return <>
    <button className="back" onClick={() => navigate('/')}><ArrowLeft size={16}/>Matches</button>
    <div className="match-head">
      <div>
        {match.competition && <span className="kicker">{match.competition}</span>}
        <h1>{match.title}</h1>
        <p className="teams big"><i style={{ background: match.color_a }}/>{match.team_a}<span>vs</span><i style={{ background: match.color_b }}/>{match.team_b}<span className="sep">·</span><span className="muted">{clock(match.duration)}</span></p>
      </div>
      <div className="head-actions">
        <span className={`badge ${statusTone(job?.status ?? 'uploaded')}`}>{statusLabel[job?.status ?? 'uploaded']}</span>
        <button className="btn ghost" onClick={reanalyze}><RefreshCw size={16}/>Analyse again</button>
      </div>
    </div>
    {job && job.status !== 'completed' && <div className={`card pad job ${job.status}`}>
      <div className="job-top">
        <strong>{job.status === 'running' ? 'Analysing' : job.status === 'queued' ? 'Waiting to start' : job.status === 'failed' ? 'Analysis failed' : 'Analysis stopped'}</strong>
        <span>{Math.round(job.progress * 100)}%</span>
      </div>
      <div className="progress"><span style={{ width: `${job.progress * 100}%` }}/></div>
      <div className="job-foot">
        <span className="muted">{job.stage.replaceAll('_', ' ')}{job.eta_seconds != null && job.status === 'running' ? ` · about ${duration(job.eta_seconds)} left` : ''}{job.checkpoint && ['failed', 'cancelled'].includes(job.status) ? ' · retry continues from the last saved point' : ''}</span>
        {['queued', 'running'].includes(job.status) ? <button className="btn ghost small" onClick={() => jobAction('cancel')}><X size={14}/>Stop</button>
          : <button className="btn ghost small" onClick={() => jobAction('retry')}><RefreshCw size={14}/>Retry</button>}
      </div>
      {job.error && <p className="error-text">{job.error}</p>}
      {analysis.analysis_run && <p className="hint">Showing the previous finished analysis below until this one completes.</p>}
    </div>}
    <nav className="tabs">{TABS.map(([path, label]) => <NavLink key={label} to={`/match/${id}${path ? `/${path}` : ''}`} end className={tab === path ? 'tab on' : 'tab'}>
      {tab === path && <motion.span className="tab-line" layoutId="tab-line" transition={{ type: 'spring', stiffness: 520, damping: 40 }}/>}{label}{path === 'shots' && analysis.shot_candidates.filter(c => c.status !== 'dismissed' && !c.reviewed_event_id).length > 0 && <span className="count">{analysis.shot_candidates.filter(c => c.status !== 'dismissed' && !c.reviewed_event_id).length}</span>}
    </NavLink>)}</nav>
    <AnimatePresence mode="wait" initial={false}><motion.div key={tab} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -4 }} transition={{ duration: .18, ease }}>
    {tab === '' && <Watch match={match} analysis={analysis} time={time} onTime={setTime} refresh={refresh} notify={notify}/>}
    {tab === 'shots' && <Shots match={match} analysis={analysis} refresh={refresh} notify={notify} onWatch={t => { setTime(t); navigate(`/match/${id}`); }}/>}
    {tab === 'corrections' && <Corrections match={match} refresh={refresh} notify={notify} onWatch={t => { setTime(t); navigate(`/match/${id}`); }}/>}
    {tab === 'downloads' && <Downloads match={match} ready={Boolean(analysis.analysis_run)}/>}
    </motion.div></AnimatePresence>
  </>;
}

type Correction = { id: string; enabled?: boolean; target_type: string; new_value: string; reason: string; created_at: string; start?: number };

function Corrections({ match, onWatch, refresh, notify }: {
  match: Match; onWatch: (time: number) => void; refresh: () => Promise<void>; notify: Notify;
}) {
  const [items, setItems] = useState<Correction[] | null>(null);
  const [busy, setBusy] = useState(false);
  const load = useCallback(async () => {
    const rows = await api<Correction[]>(`/api/matches/${match.id}/corrections`);
    setItems(rows.filter(row => row.target_type !== 'possession_review_status'));
  }, [match.id]);
  useEffect(() => { load().catch(e => notify.error(e.message)); }, [load, notify]);
  const toggle = async (item: Correction) => {
    setBusy(true);
    try {
      await api(`/api/matches/${match.id}/possession-corrections/${item.id}/status`, send('PUT', { enabled: !item.enabled }));
      await Promise.all([load(), refresh()]);
      notify.notice(item.enabled ? 'Correction disabled. You can restore it here.' : 'Correction restored.');
    } catch (e) { notify.error((e as Error).message); }
    finally { setBusy(false); }
  };
  const describe = (item: Correction) => {
    try {
      const value = JSON.parse(item.new_value);
      if (value && typeof value === 'object') {
        const state = value.team ?? value.state ?? value.number ?? value.status;
        const label = state === 'A' ? match.team_a : state === 'B' ? match.team_b : state;
        return { label: label != null ? String(label).replaceAll('_', ' ') : null, start: typeof value.start === 'number' ? value.start : null, end: typeof value.end === 'number' ? value.end : null };
      }
    } catch { /* plain text value */ }
    return { label: item.new_value, start: null, end: null };
  };
  return <section className="card pad">
    <h2 className="section-title first">Your corrections</h2>
    <p className="hint">Disable a possession correction to see the earlier result. You can restore it at any time.</p>
    {items === null ? <div className="loading"><LoaderCircle className="spin"/></div>
      : items.length === 0 ? <div className="empty small"><Check size={22}/><h3>No corrections yet</h3><p>Use “Correct this moment” while watching, or click a player to confirm a shirt number.</p></div>
      : <ul className="history">{items.map(item => { const d = describe(item); return <li key={item.id}>
        <span className="history-icon"><Check size={14}/></span>
        <div><strong>{item.enabled === false && 'Disabled · '}{item.target_type.replaceAll('_', ' ')}{d.label ? ` → ${d.label}` : ''}</strong><span className="muted">{d.start != null ? `${clock(d.start)}${d.end != null ? `–${clock(d.end)}` : ''} · ` : ''}{item.reason} · {new Date(item.created_at.replace(' ', 'T') + (item.created_at.endsWith('Z') ? '' : 'Z')).toLocaleString()}</span></div>
        {item.enabled != null && <button className="btn ghost small" disabled={busy} onClick={() => toggle(item)}>{item.enabled ? 'Disable' : 'Restore'}</button>}
        {d.start != null && <button className="btn ghost small" onClick={() => onWatch(d.start!)}>Watch</button>}
      </li>; })}</ul>}
  </section>;
}

const FILES = [
  ['annotated.mp4', 'Analysed video', 'Rendered overlays may differ from the final timeline', Film],
  ['match_stats.csv', 'Match stats', 'Possession and reviewed shots', FileSpreadsheet],
  ['timeline.csv', 'Possession timeline', 'Who had the ball, frame by frame', FileSpreadsheet],
  ['possession_sequences.csv', 'Possession intervals', 'Exact times, manual decisions and ball gaps', FileSpreadsheet],
  ['player_tracks.csv', 'Player tracks', 'Every tracked player and position', FileSpreadsheet],
  ['events.csv', 'Shots and events', 'Reviewed shots with xG', FileSpreadsheet],
  ['json', 'Full analysis', 'Everything, for other tools', FileJson],
] as const;

function Downloads({ match, ready }: { match: Match; ready: boolean }) {
  return <section className="downloads">{FILES.map(([kind, title, detail, Icon]) => <a key={kind} className={`card download ${ready ? '' : 'disabled'}`} href={ready ? `/api/matches/${match.id}/export/${kind}` : undefined} download>
    <span className="download-icon"><Icon size={20}/></span>
    <div><strong>{title}</strong><span>{detail}</span></div>
    <ArrowDownToLine size={18} className="muted"/>
  </a>)}</section>;
}
