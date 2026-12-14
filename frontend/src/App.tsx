import { useCallback, useEffect, useMemo, useState } from 'react';
import { Check, ChevronDown, Clock3, Film, LayoutGrid, LoaderCircle, Pencil, Play, Plus, Search, Settings2, Trash2, UploadCloud, X } from 'lucide-react';
import { NavLink, Route, Routes, useLocation, useNavigate, useParams } from 'react-router-dom';
import { api, bytes, clock, duration, send, statusLabel, statusTone } from './api';
import type { Dashboard, Match, Settings } from './api';
import { MatchPage } from './MatchPage';
import { AnimatePresence, MotionConfig, motion } from 'motion/react';
import { Skeleton, ease } from './motion';

export type Notify = { error: (text: string) => void; notice: (text: string) => void };

export default function App() {
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const notify: Notify = useMemo(() => ({ error: setError, notice: setNotice }), []);
  const { pathname } = useLocation();
  useEffect(() => { window.scrollTo(0, 0); setError(''); }, [pathname]);
  useEffect(() => { if (!notice) return; const t = window.setTimeout(() => setNotice(''), 4000); return () => window.clearTimeout(t); }, [notice]);
  const section = pathname.split('/')[1] === 'match' ? pathname.split('/').slice(0, 3).join('/') : pathname;
  return <MotionConfig reducedMotion="user"><div className="app">
    <header className="topbar">
      <NavLink to="/" className="brand"><span className="brand-mark"><Play size={14} fill="currentColor"/></span>MatchVision</NavLink>
      <nav>
        <NavLink to="/" end className="nav"><LayoutGrid size={16}/>Matches</NavLink>
        <NavLink to="/settings" className="nav"><Settings2 size={16}/>Settings</NavLink>
      </nav>
      <NavLink to="/new" className="btn primary small"><Plus size={16}/>New analysis</NavLink>
    </header>
    <AnimatePresence>{(error || notice) && <motion.div key={error || notice} className={`toast ${error ? 'bad' : 'good'}`} role={error ? 'alert' : 'status'}
      initial={{ opacity: 0, y: 16, scale: .97 }} animate={{ opacity: 1, y: 0, scale: 1 }} exit={{ opacity: 0, y: 10 }} transition={{ duration: .22, ease }}>
      {error ? <X size={16}/> : <Check size={16}/>}<span>{error || notice}</span>
      <button onClick={() => { setError(''); setNotice(''); }} aria-label="Dismiss"><X size={14}/></button>
    </motion.div>}</AnimatePresence>
    <motion.main key={section} className="page" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: .28, ease }}>
      <Routes>
        <Route path="/" element={<MatchesPage notify={notify}/>}/>
        <Route path="/new" element={<UploadPage notify={notify}/>}/>
        <Route path="/settings" element={<SettingsPage notify={notify}/>}/>
        <Route path="/match/:id/*" element={<MatchRoute notify={notify}/>}/>
        <Route path="*" element={<MatchesPage notify={notify}/>}/>
      </Routes>
    </motion.main>
  </div></MotionConfig>;
}

function MatchRoute({ notify }: { notify: Notify }) {
  const { id = '' } = useParams();
  return <MatchPage key={id} id={id} notify={notify}/>;
}

const FILTERS = [['all', 'All'], ['completed', 'Ready'], ['active', 'In progress'], ['other', 'Not analysed']] as const;

function MatchesPage({ notify }: { notify: Notify }) {
  const navigate = useNavigate();
  const [matches, setMatches] = useState<Match[] | null>(null);
  const [stats, setStats] = useState<Dashboard | null>(null);
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState<typeof FILTERS[number][0]>('all');
  const load = useCallback(async () => {
    const [list, home] = await Promise.all([api<Match[]>('/api/matches'), api<Dashboard>('/api/dashboard')]);
    setMatches(list); setStats(home);
  }, []);
  useEffect(() => { load().catch(e => notify.error(e.message)); }, [load, notify]);
  const visible = (matches ?? []).filter(m => {
    const status = m.job?.status ?? 'uploaded';
    const group = status === 'completed' ? 'completed' : status === 'running' || status === 'queued' ? 'active' : 'other';
    return (filter === 'all' || filter === group) && `${m.title} ${m.team_a} ${m.team_b} ${m.competition ?? ''}`.toLowerCase().includes(query.trim().toLowerCase());
  });
  const rename = async (m: Match) => {
    const title = window.prompt('Match name', m.title);
    if (!title || title === m.title) return;
    try { await api(`/api/matches/${m.id}`, send('PATCH', { title })); await load(); } catch (e) { notify.error((e as Error).message); }
  };
  const remove = async (m: Match) => {
    if (!window.confirm(`Delete “${m.title}” and its video and analysis from this Mac? This cannot be undone.`)) return;
    try { await api(`/api/matches/${m.id}`, { method: 'DELETE' }); await load(); notify.notice('Match deleted.'); } catch (e) { notify.error((e as Error).message); }
  };
  return <>
    <div className="page-head">
      <div><h1>Matches</h1><p className="muted">{stats ? `${stats.matches} matches · ${stats.completed} analysed · ${stats.video_hours} h of footage` : 'Loading…'}</p></div>
    </div>
    <div className="filters">
      <label className="search"><Search size={16}/><input placeholder="Search by team, match or competition" value={query} onChange={e => setQuery(e.target.value)}/></label>
      <div className="chips" role="tablist">{FILTERS.map(([key, label]) => <button key={key} role="tab" aria-selected={filter === key} className={filter === key ? 'chip on' : 'chip'} onClick={() => setFilter(key)}>{label}</button>)}</div>
    </div>
    {matches === null ? <Skeleton count={6}/>
      : matches.length === 0 ? <div className="empty"><Film size={28}/><h3>No matches yet</h3><p>Upload a match video to see players, the ball and possession.</p><button className="btn primary" onClick={() => navigate('/new')}><UploadCloud size={18}/>Upload a match</button></div>
      : visible.length === 0 ? <p className="muted">No matches fit this search.</p>
      : <motion.div className="grid" initial="hidden" animate="shown" variants={{ shown: { transition: { staggerChildren: .045 } } }}><AnimatePresence mode="popLayout">{visible.map(m => {
        const status = m.job?.status ?? 'uploaded';
        return <motion.article key={m.id} className="card match-card" layout
          variants={{ hidden: { opacity: 0, y: 14 }, shown: { opacity: 1, y: 0, transition: { duration: .35, ease } } }}
          exit={{ opacity: 0, scale: .96, transition: { duration: .15 } }}>
          <button className="cover" onClick={() => navigate(`/match/${m.id}`)} aria-label={`Open ${m.title}`}>
            <img src={`/api/matches/${m.id}/thumbnail`} alt="" loading="lazy"/>
            <span className="cover-time"><Clock3 size={12}/>{clock(m.duration)}</span>
            <span className={`badge ${statusTone(status)}`}>{status === 'running' ? `${Math.round((m.job?.progress ?? 0) * 100)}%` : statusLabel[status] ?? status}</span>
          </button>
          <div className="card-body">
            {m.competition && <span className="kicker">{m.competition}</span>}
            <h3 title={m.title}>{m.title}</h3>
            <p className="teams"><i style={{ background: m.color_a }}/>{m.team_a}<span>vs</span><i style={{ background: m.color_b }}/>{m.team_b}</p>
            <div className="card-actions">
              <button className="icon-btn" onClick={() => rename(m)} aria-label={`Rename ${m.title}`} title="Rename"><Pencil size={15}/></button>
              <button className="icon-btn danger" onClick={() => remove(m)} aria-label={`Delete ${m.title}`} title="Delete"><Trash2 size={15}/></button>
            </div>
          </div>
        </motion.article>;
      })}</AnimatePresence></motion.div>}
  </>;
}

const QUALITY = [
  ['quick', 'Quick', 'Fast preview, lower detail'],
  ['standard', 'Standard', 'Recommended for broadcast footage'],
  ['high_detail', 'High detail', 'Slower, finds smaller and distant balls'],
] as const;

function UploadPage({ notify }: { notify: Notify }) {
  const navigate = useNavigate();
  const [settings, setSettings] = useState<Settings | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [length, setLength] = useState<number | null>(null);
  const [form, setForm] = useState({ title: '', competition: '', date: '', format: 'eleven_a_side', teamA: 'Home', teamB: 'Away', colorA: '#e11d48', colorB: '#f8fafc' });
  const [quality, setQuality] = useState('standard');
  const [camera, setCamera] = useState('standard');
  const [model, setModel] = useState('');
  const [profile, setProfile] = useState('');
  const [device, setDevice] = useState('mps');
  const [range, setRange] = useState<{ start: number; end: number | '' }>({ start: 0, end: '' });
  const [busy, setBusy] = useState(false);
  useEffect(() => { api<Settings>('/api/settings').then(s => { setSettings(s); setModel(String(s.config.analysis.model ?? '')); }).catch(e => notify.error(e.message)); }, [notify]);
  const set = (key: keyof typeof form, value: string) => setForm(current => ({ ...current, [key]: value }));
  const choose = (chosen: File | null) => {
    setFile(chosen); setLength(null);
    if (!chosen) return;
    set('title', chosen.name.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' '));
    const url = URL.createObjectURL(chosen); const video = document.createElement('video');
    video.preload = 'metadata';
    video.onloadedmetadata = () => { setLength(video.duration); setRange({ start: 0, end: Math.round(video.duration) }); URL.revokeObjectURL(url); };
    video.onerror = () => URL.revokeObjectURL(url);
    video.src = url;
  };
  const submit = async () => {
    if (!file) return;
    setBusy(true);
    try {
      const body = new FormData();
      body.append('file', file); body.append('title', form.title); body.append('team_a', form.teamA); body.append('team_b', form.teamB);
      body.append('color_a', form.colorA); body.append('color_b', form.colorB); body.append('match_type', form.format);
      if (form.date) body.append('match_date', form.date);
      if (form.competition.trim()) body.append('competition', form.competition.trim());
      const created = await api<{ match: Match }>('/api/matches', { method: 'POST', body });
      await api(`/api/matches/${created.match.id}/analyze`, send('POST', {
        model: camera === 'overhead_sunlit' ? 'football_v5' : model, profile: profile || quality, device, camera_view: camera,
        start_seconds: range.start, end_seconds: range.end === '' ? undefined : Number(range.end),
      }));
      navigate(`/match/${created.match.id}`);
    } catch (e) { notify.error((e as Error).message); } finally { setBusy(false); }
  };
  return <>
    <div className="page-head"><div><h1>New analysis</h1><p className="muted">Upload a match video. Analysis runs on this Mac and the footage never leaves it.</p></div></div>
    <div className="upload">
      <section className="card pad">
        <label className={`drop ${file ? 'has-file' : ''}`} onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); choose(e.dataTransfer.files[0] ?? null); }}>
          <input type="file" accept=".mp4,.mov,.mkv,.webm,video/*" onChange={e => choose(e.target.files?.[0] ?? null)}/>
          <span className="drop-icon">{file ? <Film size={26}/> : <UploadCloud size={26}/>}</span>
          <strong>{file ? file.name : 'Drop a match video here'}</strong>
          <span className="muted">{file ? `${bytes(file.size)}${length ? ` · ${clock(length)}` : ''}` : 'MP4, MOV, MKV or WEBM · or click to browse'}</span>
        </label>
        <h2 className="section-title">Match</h2>
        <div className="fields">
          <label className="span-2">Match name<input value={form.title} onChange={e => set('title', e.target.value)} placeholder="Al Ahly vs Zamalek"/></label>
          <label>Competition<input value={form.competition} maxLength={80} onChange={e => set('competition', e.target.value)} placeholder="Egyptian Premier League"/></label>
          <label>Date<input type="date" value={form.date} onChange={e => set('date', e.target.value)}/></label>
        </div>
        <h2 className="section-title">Teams</h2>
        <div className="fields">
          {(['A', 'B'] as const).map(t => <div className="team-field" key={t}>
            <input type="color" value={t === 'A' ? form.colorA : form.colorB} onChange={e => set(t === 'A' ? 'colorA' : 'colorB', e.target.value)} aria-label={`Team ${t} shirt colour`}/>
            <label>{t === 'A' ? 'Home team' : 'Away team'}<input value={t === 'A' ? form.teamA : form.teamB} onChange={e => set(t === 'A' ? 'teamA' : 'teamB', e.target.value)}/></label>
          </div>)}
        </div>
        <p className="hint">Teams and the referee are told apart automatically from the video. These colours only decide which side is A and which is B.</p>
      </section>
      <aside className="card pad side">
        <h2 className="section-title first">Analysis</h2>
        <div className="options">{QUALITY.map(([key, label, detail]) => <button key={key} className={`option ${quality === key && !profile ? 'on' : ''}`} onClick={() => { setQuality(key); setProfile(''); }}>
          <strong>{label}</strong><span>{detail}</span>
        </button>)}</div>
        <label>Camera<select value={camera} onChange={e => setCamera(e.target.value)}>
          <option value="standard">Broadcast / side camera</option><option value="overhead_sunlit">Drone, straight down</option>
        </select></label>
        <div className="fields tight">
          <label>From (sec)<input type="number" min={0} value={range.start} onChange={e => setRange(r => ({ ...r, start: Number(e.target.value) }))}/></label>
          <label>To (sec)<input type="number" min={1} max={length ?? undefined} value={range.end} onChange={e => setRange(r => ({ ...r, end: e.target.value === '' ? '' : Number(e.target.value) }))}/></label>
        </div>
        <details className="advanced"><summary><ChevronDown size={15}/>Advanced</summary>
          <label>Ball detector<select value={model} onChange={e => setModel(e.target.value)} disabled={camera === 'overhead_sunlit'}>{settings?.models.map(m => <option key={m.id} value={m.id} disabled={!m.ready}>{m.name}</option>)}</select></label>
          <label>Special profile<select value={profile} onChange={e => setProfile(e.target.value)}>
            <option value="">None</option><option value="distant_ball">Distant ball recovery</option><option value="shot_review">Shot review (short clips)</option>
            <option value="evidence_review">Conservative teams and possession</option><option value="review_first">Every frame, 960 px</option>
          </select></label>
          <label>Format<select value={form.format} onChange={e => set('format', e.target.value)}>
            <option value="eleven_a_side">11 vs 11</option><option value="small_sided">Small-sided</option><option value="training">Training</option><option value="unknown">Unknown</option>
          </select></label>
          <label>Processor<select value={device} onChange={e => setDevice(e.target.value)}><option value="mps">Apple GPU (faster)</option><option value="cpu">CPU</option></select></label>
        </details>
        <button className="btn primary full" disabled={!file || !form.title.trim() || busy} onClick={submit}>
          {busy ? <LoaderCircle className="spin" size={18}/> : <Play size={16} fill="currentColor"/>}{busy ? 'Uploading…' : 'Upload and analyse'}
        </button>
      </aside>
    </div>
  </>;
}

const NUMBERS = [
  ['max_seconds', 'Longest analysis (seconds)', 1], ['frame_stride', 'Analyse every Nth frame', 1], ['image_size', 'Ball model size (px)', 32],
  ['player_image_size', 'Player model size (px)', 32], ['max_width', 'Max frame width (px)', 16], ['player_confidence', 'Player confidence', .01],
  ['ball_confidence', 'Ball confidence', .01], ['ball_association_confidence', 'Ball link confidence', .01], ['player_ball_weight', 'Extra ball candidates weight', .05],
  ['possession_distance_fraction', 'Possession distance', .005], ['confirmation_frames', 'Frames to confirm control', 1], ['missing_ball_grace_frames', 'Frames to keep a lost ball', 1],
] as const;

function SettingsPage({ notify }: { notify: Notify }) {
  const [data, setData] = useState<Settings | null>(null);
  const [form, setForm] = useState<Record<string, number | string>>({});
  const [busy, setBusy] = useState(false);
  useEffect(() => { api<Settings>('/api/settings').then(s => { setData(s); setForm(s.config.analysis); }).catch(e => notify.error(e.message)); }, [notify]);
  const update = (key: string, value: number | string) => setForm(f => ({ ...f, [key]: value }));
  const save = async () => {
    setBusy(true);
    try { await api('/api/settings', send('PATCH', form)); notify.notice('Saved. New analyses will use these defaults.'); } catch (e) { notify.error((e as Error).message); } finally { setBusy(false); }
  };
  if (!data) return <div className="loading"><LoaderCircle className="spin"/>Loading settings…</div>;
  const select = (key: string, label: string) => <label>{label}<select value={String(form[key] ?? '')} onChange={e => update(key, e.target.value)}>
    {data.models.map(m => <option key={m.id} value={m.id} disabled={!m.ready}>{m.name}{m.ready ? '' : ' (missing)'}</option>)}
  </select></label>;
  return <>
    <div className="page-head"><div><h1>Settings</h1><p className="muted">Defaults for new analyses. Finished analyses keep the settings they ran with.</p></div></div>
    <div className="settings">
      <section className="card pad">
        <h2 className="section-title first">Models</h2>
        <div className="fields">{select('model', 'Ball detector')}{select('player_model', 'Player detector')}</div>
        <details className="advanced"><summary><ChevronDown size={15}/>Fine tuning</summary>
          <div className="fields">{NUMBERS.map(([key, label, step]) => <label key={key}>{label}<input type="number" step={step} value={Number(form[key] ?? 0)} onChange={e => update(key, Number(e.target.value))}/></label>)}</div>
        </details>
        <button className="btn primary" disabled={busy} onClick={save}>{busy ? <LoaderCircle className="spin" size={18}/> : <Check size={18}/>}Save</button>
      </section>
      <section className="card pad">
        <h2 className="section-title first">Installed models</h2>
        <ul className="model-list">{data.models.map(m => <li key={m.id}><span className={`dot ${m.ready ? 'good' : 'muted'}`}/><div><strong>{m.name}</strong><span>{m.purpose}</span></div></li>)}</ul>
        <p className="hint">Analysis uses {data.config.resources.max_workers} worker at a time. {duration(Number(form.max_seconds ?? 0))} is the longest stretch one analysis covers.</p>
      </section>
    </div>
  </>;
}
