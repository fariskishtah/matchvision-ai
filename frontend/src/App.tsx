import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Activity, ArrowDownToLine, ArrowLeft, BarChart3, Check, CircleHelp, Clock3, Clapperboard, Database, FileVideo, FolderOpen, HeartPulse, Home, LoaderCircle, Menu, Play, Plus, RefreshCw, Search, Settings2, ShieldCheck, SlidersHorizontal, Target, UploadCloud, X } from 'lucide-react';
import { Area, AreaChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { useLocation, useNavigate } from 'react-router-dom';
import { AnalystStudio } from './AnalystStudio';
import type { StudioData } from './AnalystStudio';
import { MatchStudio } from './MatchStudio';
import { MatchCard } from './MatchCard';
import { PitchCalibration } from './PitchCalibration';
import { MatchComparison } from './MatchComparison';

type Job = { id: string; status: string; stage: string; progress: number; processed_frames: number; total_frames: number; error: string | null; warnings: string[]; params: Record<string, number | string> };
export type Match = { id: string; title: string; team_a: string; team_b: string; color_a: string; color_b: string; match_date: string | null; match_type: string; file_name: string; file_bytes: number; duration: number; width: number; height: number; fps: number; created_at: string; job?: Job | null; events?: EventRecord[] };
type Player = { track_id: number; team: string | null; class: string; confidence: number | null; box: number[] };
export type Frame = { frame_number: number; time_seconds: number; ball_status: string; ball_source?: string | null; ball_x: number | null; ball_y: number | null; ball_confidence: number | null; possession: string; original_possession: string; possession_reason: string; players: Player[] };
export type EventRecord = { id: string; time_seconds: number; kind: string; team: string; x: number; y: number; body_part: string; technique: string; xg: number | null; source: string; status: string };
export type PossessionInterval = { start: number; end: number; duration: number; state: string; reviewed: boolean; frames: number };
type ShotCandidate = { id: string; evidence?: string; start: number; end: number; team: 'A' | 'B'; track_id: number; status: string; reviewed_event_id?: string };
export type Analysis = StudioData & { shot_candidates: ShotCandidate[]; shot_detection_status: string; evidence_assessment: { level: string; reasons: string[]; coverage?: Record<string, number> }; match: Match; job: Job | null; analysis_run: Job | null; possession_intervals: PossessionInterval[]; review_revision: string; frames: Frame[]; events: EventRecord[]; summary: { analyzed_seconds: number; possession_seconds: Record<string, number>; frames: number; possession_counts: Record<string, number>; possession_share_all_frames: Record<string, number | null>; ball_observed_frames: number; ball_motion_frames?: number; xg_verified_manual_shots: Record<string, number | null>; shots_verified: number }; limitations: string[] };
type Dashboard = { matches: number; completed: number; active_jobs: number; video_hours: number; recent: Match[]; health: { status: string; models: ModelInfo[] } };
type ModelInfo = { id: string; name: string; purpose: string; ready: boolean; source: string; note?: string; ball_recall_on_one_clip?: number };
type SettingsResponse = { config: { analysis: Record<string, number | string>; resources: { max_workers: number } }; models: ModelInfo[] };

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try { const data = await response.json(); message = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail); } catch { /* use HTTP status */ }
    throw new Error(message);
  }
  return response.status === 204 ? undefined as T : response.json();
}
export const jsonInit = (method: string, body: unknown): RequestInit => ({ method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
const formatTime = (seconds: number) => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;
const formatBytes = (size: number) => size < 1024 ** 2 ? `${(size / 1024).toFixed(0)} KB` : `${(size / 1024 ** 2).toFixed(1)} MB`;
const percent = (value: number | null | undefined) => value == null ? '—' : `${(value * 100).toFixed(1)}%`;

function Pitch({ shots, selected, onSelect, onPlace }: { shots: EventRecord[]; selected?: string; onSelect?: (shot: EventRecord) => void; onPlace?: (x: number, y: number) => void }) {
  const ref = useRef<SVGSVGElement>(null);
  return <div className="pitch-frame"><svg ref={ref} viewBox="0 0 1200 800" role="img" aria-label="Football pitch with manually verified shot locations" onClick={event => {
    if (!onPlace || !ref.current) return;
    const rect = ref.current.getBoundingClientRect();
    onPlace(Math.max(0, Math.min(120, (event.clientX - rect.left) / rect.width * 120)), Math.max(0, Math.min(80, (event.clientY - rect.top) / rect.height * 80)));
  }}>
    <defs><pattern id="grass" width="160" height="800" patternUnits="userSpaceOnUse"><rect width="160" height="800" fill="#10473b"/><rect width="80" height="800" fill="#124d40"/></pattern></defs>
    <rect width="1200" height="800" fill="url(#grass)"/><g fill="none" stroke="#a9d4c5" strokeWidth="4" opacity=".75">
      <rect x="35" y="35" width="1130" height="730"/><line x1="600" y1="35" x2="600" y2="765"/><circle cx="600" cy="400" r="90"/>
      <rect x="35" y="210" width="170" height="380"/><rect x="995" y="210" width="170" height="380"/>
      <rect x="35" y="300" width="65" height="200"/><rect x="1100" y="300" width="65" height="200"/>
      <circle cx="145" cy="400" r="4" fill="#a9d4c5"/><circle cx="1055" cy="400" r="4" fill="#a9d4c5"/>
    </g><text x="76" y="88" fill="#d0eee4" fontSize="26" letterSpacing="4">MATCHVISION FIELD MAP</text>
    {shots.map(shot => <g key={shot.id} onClick={event => { event.stopPropagation(); onSelect?.(shot); }} className="shot-marker">
      <circle cx={shot.x * 10} cy={shot.y * 10} r={selected === shot.id ? 21 : 15} fill={shot.team === 'A' ? '#b6ec48' : '#ffb66b'} stroke="#08251e" strokeWidth="4"/>
      <text x={shot.x * 10} y={shot.y * 10 + 5} textAnchor="middle" fill="#08251e" fontSize="16" fontWeight="bold">{shot.xg == null ? '•' : Math.round(shot.xg * 100)}</text>
    </g>)}</svg></div>;
}

function Metric({ label, value, detail, accent }: { label: string; value: string | number; detail?: string; accent?: boolean }) {
  return <div className={`metric ${accent ? 'metric-accent' : ''}`}><span>{label}</span><strong>{value}</strong>{detail && <small>{detail}</small>}</div>;
}

function Empty({ icon: Icon, title, text, action }: { icon: typeof Home; title: string; text: string; action?: React.ReactNode }) {
  return <div className="empty"><div className="empty-icon"><Icon size={30}/></div><h3>{title}</h3><p>{text}</p>{action}</div>;
}

function App() {
  const location = useLocation();
  const routerNavigate = useNavigate();
  const parts = location.pathname.split('/').filter(Boolean);
  const page = (parts[0] === 'match' ? 'match' : ['library', 'upload', 'settings'].includes(parts[0]) ? parts[0] : 'dashboard') as 'dashboard' | 'library' | 'upload' | 'match' | 'settings';
  const selectedId = page === 'match' ? parts[1] || null : null;
  const [dashboard, setDashboard] = useState<Dashboard | null>(null);
  const [library, setLibrary] = useState<Match[]>([]);
  const [settings, setSettings] = useState<SettingsResponse | null>(null);
  const [match, setMatch] = useState<Match | null>(null);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [search, setSearch] = useState('');
  const [libraryStatus, setLibraryStatus] = useState('all');
  const [libraryOrder, setLibraryOrder] = useState('newest');
  const visibleMatches = useMemo(() => {
    const query = search.trim().toLowerCase();
    return library.filter(match =>
      `${match.title} ${match.team_a} ${match.team_b}`.toLowerCase().includes(query) &&
      (libraryStatus === 'all' || (match.job?.status || 'uploaded') === libraryStatus),
    ).sort((a, b) => libraryOrder === 'title' ? a.title.localeCompare(b.title)
      : libraryOrder === 'longest' ? b.duration - a.duration
      : b.created_at.localeCompare(a.created_at));
  }, [library, search, libraryStatus, libraryOrder]);
  const tab = page === 'match' ? decodeURIComponent(parts[2] || 'Studio') : 'Studio';
  const setTab = (next: string) => { if (selectedId) routerNavigate(`/match/${selectedId}/${encodeURIComponent(next)}`); };

  const refreshHome = useCallback(async () => {
    const [home, matches, config] = await Promise.all([api<Dashboard>('/api/dashboard'), api<Match[]>('/api/matches'), api<SettingsResponse>('/api/settings')]);
    setDashboard(home); setLibrary(matches); setSettings(config);
  }, []);
  const refreshMatch = useCallback(async (id: string) => {
    const report = await api<Analysis>(`/api/matches/${id}/analysis`);
    setMatch({ ...report.match, job: report.job });
    setAnalysis(report);
  }, []);
  useEffect(() => { refreshHome().catch(e => setError(e.message)); }, [refreshHome]);
  useEffect(() => {
    if (selectedId) refreshMatch(selectedId).catch(e => setError(e.message));
  }, [selectedId, refreshMatch]);
  const activeJob = match?.id === selectedId && ['running', 'queued'].includes(match.job?.status ?? '');
  useEffect(() => {
    if (!selectedId || !activeJob) return;
    const timer = window.setInterval(() => refreshMatch(selectedId).catch(e => setError(e.message)), 1800);
    return () => window.clearInterval(timer);
  }, [selectedId, activeJob, refreshMatch]);
  const navigate = (next: typeof page, id?: string) => { routerNavigate(next === 'match' && id ? `/match/${id}/Studio` : next === 'dashboard' ? '/' : `/${next}`); setSidebarOpen(false); setError(''); setNotice(''); if (next !== 'match') refreshHome().catch(e => setError(e.message)); };
  const openMatch = (id: string) => navigate('match', id);

  return <div className="app-shell">
    <aside className={`sidebar ${sidebarOpen ? 'sidebar-open' : ''}`}>
      <div className="brand"><div className="brand-mark"><Activity size={24}/></div><div><strong>MATCHVISION <em>AI</em></strong><small>FOOTBALL INTELLIGENCE</small></div><button className="sidebar-close" onClick={() => setSidebarOpen(false)} aria-label="Close navigation"><X size={18}/></button></div>
      <div className="workspace-label">WORKSPACE</div>
      <nav aria-label="Main navigation">
        {([{ key: 'dashboard', label: 'Overview', icon: Home }, { key: 'library', label: 'Match Library', icon: FolderOpen }, { key: 'upload', label: 'Upload Match', icon: UploadCloud }] as const).map(item => <button key={item.key} className={`nav-link ${page === item.key ? 'active' : ''}`} onClick={() => navigate(item.key)}><item.icon size={19}/>{item.label}{item.key === 'library' && <span className="nav-count">{dashboard?.matches ?? 0}</span>}</button>)}
        {page === 'match' && <button className="nav-link active" onClick={() => setTab('Studio')}><Clapperboard size={19}/>Match Center</button>}
      </nav>
      <div className="sidebar-spacer"/><div className="workspace-label">SYSTEM</div>
      <button className={`nav-link ${page === 'settings' ? 'active' : ''}`} onClick={() => navigate('settings')}><Settings2 size={19}/>Settings</button>
      <div className="system-card"><div className="system-card-top"><span className="status-dot"/> LOCAL SYSTEM <HeartPulse size={16}/></div><strong>{dashboard?.health.status === 'ok' ? 'Operational' : 'Checking'}</strong><small>{dashboard?.health.models.filter(m => m.ready).length ?? 0} models ready · 1 analysis worker</small></div>
      <div className="sidebar-foot">LOCAL FIRST <span>v0.2</span></div>
    </aside>
    <div className="main-shell"><header className="topbar"><button className="mobile-menu" onClick={() => setSidebarOpen(true)} aria-label="Open navigation"><Menu/></button><div className="breadcrumb"><span>Workspace</span><span className="slash">/</span><strong>{page === 'match' ? match?.title || 'Match Center' : ({ dashboard: 'Overview', library: 'Match Library', upload: 'Upload Match', settings: 'Settings' } as const)[page]}</strong></div><div className="topbar-right"><span className="local-pill"><span className="status-dot"/> LOCALHOST</span><span className="date-label">MATCHVISION STUDIO</span></div></header>
      <main className="content">{error && <div className="banner banner-error"><CircleHelp size={18}/>{error}<button onClick={() => setError('')} aria-label="Dismiss error"><X size={16}/></button></div>}{notice && <div className="banner banner-success"><Check size={18}/>{notice}<button onClick={() => setNotice('')} aria-label="Dismiss notice"><X size={16}/></button></div>}
        {page === 'dashboard' && <DashboardPage data={dashboard} onUpload={() => navigate('upload')} onMatch={openMatch}/>}
        {page === 'library' && <section><div className="page-heading"><div><div className="eyebrow">YOUR FOOTBALL ARCHIVE</div><h1>Match Library</h1><p>Every upload and analysis is stored locally on this Mac.</p></div><button className="btn primary" onClick={() => navigate('upload')}><Plus size={18}/> New analysis</button></div><div className="toolbar"><Search size={18}/><input aria-label="Search matches" placeholder="Search matches or teams…" value={search} onChange={e => setSearch(e.target.value)}/><span>{visibleMatches.length} matches</span></div>
        <div className="library-filters studio-options">
          <label>Status <select value={libraryStatus} onChange={e => setLibraryStatus(e.target.value)}>
            <option value="all">All matches</option><option value="completed">Completed</option>
            <option value="running">Running</option><option value="queued">Queued</option>
            <option value="uploaded">Uploaded</option><option value="failed">Failed</option>
            <option value="cancelled">Cancelled</option>
          </select></label>
          <label>Sort <select value={libraryOrder} onChange={e => setLibraryOrder(e.target.value)}>
            <option value="newest">Newest first</option><option value="title">Match name</option>
            <option value="longest">Longest video</option>
          </select></label>
        </div>
        {library.length > 0 && visibleMatches.length === 0 && <p role="status">No matches fit these filters.</p>}
        <div className="library-grid">{visibleMatches.map(m => <MatchCard key={m.id} match={m} onOpen={() => openMatch(m.id)} onDelete={async () => { if (!window.confirm(`Delete ${m.title} and its local files?`)) return; try { await api(`/api/matches/${m.id}`, { method: 'DELETE' }); await refreshHome(); setNotice('Match deleted.'); } catch (e) { setError((e as Error).message); } }} onRename={async () => { const title = window.prompt('New match name', m.title); if (!title || title === m.title) return; try { await api(`/api/matches/${m.id}`, jsonInit('PATCH', { title })); await refreshHome(); } catch (e) { setError((e as Error).message); } }}/>)}</div>{library.length === 0 && <Empty icon={FolderOpen} title="Your library starts here" text="Upload licensed match footage to create your first analysis." action={<button className="btn primary" onClick={() => navigate('upload')}>Upload a match</button>}/>}</section>}
        {page === 'library' && <MatchComparison matches={library}/>}
        {page === 'upload' && <UploadPage settings={settings} onCreated={async id => { await refreshHome(); openMatch(id); }} onError={setError}/>}
        {page === 'settings' && <SettingsPage data={settings} onSaved={async () => { await refreshHome(); setNotice('Analysis defaults saved. New jobs will use these settings.'); }} onError={setError}/>}
        {page === 'match' && selectedId && <MatchPage key={selectedId} match={match?.id === selectedId ? match : null} analysis={analysis?.match.id === selectedId ? analysis : null} tab={tab} setTab={setTab} refresh={() => refreshMatch(selectedId)} back={() => navigate('library')} onError={setError} onNotice={setNotice}/>}
      </main>
    </div>
  </div>;
}

function DashboardPage({ data, onUpload, onMatch }: { data: Dashboard | null; onUpload: () => void; onMatch: (id: string) => void }) {
  return <><section className="hero"><div className="hero-copy"><div className="eyebrow"><span className="tiny-line"/> LOCAL FOOTBALL INTELLIGENCE</div><h1>See the match<br/><em>more clearly.</em></h1><p>Turn your own football footage into traceable detections, reviewable events, and honest match intelligence.</p><button className="btn primary hero-btn" onClick={onUpload}><UploadCloud size={19}/> Upload match footage</button><span className="hero-note">Private processing on your Mac · No paid API required</span></div><div className="hero-art">{data?.recent[0] && <img src={`/api/matches/${data.recent[0].id}/thumbnail`} alt="Recent match footage"/>}<div className="hero-photo-label">REAL MATCH FOOTAGE <span>·</span> LOCAL ANALYSIS</div></div></section>
    <section className="section-block"><div className="section-title"><div><div className="eyebrow">LIVE WORKSPACE</div><h2>At a glance</h2></div><span className="section-muted">Real data from your local library</span></div><div className="metrics-grid"><Metric label="Matches uploaded" value={data?.matches ?? '—'} detail="Stored locally"/><Metric label="Analyses completed" value={data?.completed ?? '—'} detail="Finished processing jobs"/><Metric label="Active jobs" value={data?.active_jobs ?? '—'} detail="Queued and processing"/><Metric label="Footage in library" value={`${data?.video_hours ?? '—'} h`} detail="Original video duration" accent/></div></section>
    <section className="dashboard-lower"><div className="panel"><div className="panel-heading"><div><div className="eyebrow">LIBRARY</div><h2>Recent matches</h2></div><FolderOpen size={20}/></div>{data?.recent.length ? <div className="recent-list">{data.recent.map(m => <button key={m.id} className="recent-row" onClick={() => onMatch(m.id)}><span className="recent-avatar"><FileVideo size={20}/></span><span><strong>{m.title}</strong><small>{m.team_a} vs {m.team_b} · {formatTime(m.duration)}</small></span><span className={`tag ${m.job?.status === 'completed' ? 'tag-good' : ''}`}>{m.job?.status || 'Uploaded'}</span></button>)}</div> : <Empty icon={FileVideo} title="No matches yet" text="Your recent analyses will appear here after the first upload."/>}</div><div className="panel readiness"><div className="panel-heading"><div><div className="eyebrow">AI RUNTIME</div><h2>Model readiness</h2></div><ShieldCheck size={20}/></div>{data?.health.models.map(model => <div className="readiness-row" key={model.id}><span className={`readiness-dot ${model.ready ? 'ready' : ''}`}/><div><strong>{model.name}</strong><small>{model.purpose}</small></div><span>{model.ready ? 'READY' : 'MISSING'}</span></div>)}<p className="readiness-note">A ready checkpoint means the file is installed. It does not guarantee accurate ball tracking on every match.</p></div></section></>;
}

function UploadPage({ settings, onCreated, onError }: { settings: SettingsResponse | null; onCreated: (id: string) => void; onError: (text: string) => void }) {
  const [file, setFile] = useState<File | null>(null); const [duration, setDuration] = useState<number | null>(null);
  const [title, setTitle] = useState(''); const [matchDate, setMatchDate] = useState(''); const [matchType, setMatchType] = useState('unknown'); const [teamA, setTeamA] = useState('Team A'); const [teamB, setTeamB] = useState('Team B');
  const [colorA, setColorA] = useState('#d74a52'); const [colorB, setColorB] = useState('#e6e9ed');
  const [profile, setProfile] = useState('standard');
  const [cameraView, setCameraView] = useState('standard');
  const [excludeRight, setExcludeRight] = useState(0);
  const [device, setDevice] = useState('cpu');
  const [model, setModel] = useState('football_v5'); const [start, setStart] = useState(0); const [end, setEnd] = useState<number | ''>(''); const [busy, setBusy] = useState(false);
  useEffect(() => { if (settings?.config.analysis.model) setModel(String(settings.config.analysis.model)); }, [settings]);
  const choose = (chosen: File | null) => { setFile(chosen); setDuration(null); setTitle(chosen?.name.replace(/\.[^.]+$/, '').replace(/[_-]/g, ' ') || ''); if (chosen) { const url = URL.createObjectURL(chosen); const video = document.createElement('video'); video.preload = 'metadata'; video.onloadedmetadata = () => { setDuration(video.duration); setEnd(Math.min(video.duration, Number(settings?.config.analysis.max_seconds ?? 300))); URL.revokeObjectURL(url); }; video.onerror = () => URL.revokeObjectURL(url); video.src = url; } };
  const submit = async () => { if (!file) return; setBusy(true); try { const form = new FormData(); form.append('file', file); form.append('title', title); form.append('team_a', teamA); form.append('team_b', teamB); form.append('color_a', colorA); form.append('color_b', colorB); if (matchDate) form.append('match_date', matchDate); form.append('match_type', matchType); const created = await api<{ match: Match }>('/api/matches', { method: 'POST', body: form }); await api(`/api/matches/${created.match.id}/analyze`, jsonInit('POST', { model, profile, device, camera_view: cameraView, overhead_right_exclusion: excludeRight / 100, start_seconds: start, end_seconds: end === '' ? undefined : Number(end) })); onCreated(created.match.id); } catch (e) { onError((e as Error).message); } finally { setBusy(false); } };
  return <section><div className="page-heading"><div><div className="eyebrow">NEW ANALYSIS</div><h1>Upload match footage</h1><p>Bring a local video. Every detection remains traceable to its frame.</p></div><span className="step-pill">01 / 02 · CONFIGURE</span></div><div className="upload-layout"><div className="panel upload-main"><label className={`drop-zone ${file ? 'has-file' : ''}`} onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); choose(e.dataTransfer.files[0] || null); }}><input type="file" accept=".mp4,.mov,.mkv,.webm,video/*" onChange={e => choose(e.target.files?.[0] || null)}/><div className="drop-icon"><UploadCloud size={30}/></div><h3>{file ? file.name : 'Drop your match footage here'}</h3><p>{file ? `${formatBytes(file.size)}${duration ? ` · ${formatTime(duration)}` : ''}` : 'MP4, MOV, MKV, or WEBM · up to 2 GB'}</p><span className="btn outline">{file ? 'Choose another video' : 'Browse files'}</span></label><div className="form-divider"><span>MATCH DETAILS</span></div><div className="form-grid"><label>Match name<input value={title} onChange={e => setTitle(e.target.value)} placeholder="e.g. Training match · Friday"/></label><label>Match date <span className="optional">optional</span><input type="date" value={matchDate} onChange={e => setMatchDate(e.target.value)}/></label><label>Match format<select value={matchType} onChange={e => setMatchType(e.target.value)}><option value="unknown">Unknown</option><option value="eleven_a_side">11 vs 11</option><option value="small_sided">Small-sided</option><option value="training">Training</option></select></label><label>Team A<input value={teamA} onChange={e => setTeamA(e.target.value)}/></label><label>Team B<input value={teamB} onChange={e => setTeamB(e.target.value)}/></label><label>Team A shirt color<div className="color-input"><input type="color" value={colorA} onChange={e => setColorA(e.target.value)}/><span>{colorA}</span></div></label><label>Team B shirt color<div className="color-input"><input type="color" value={colorB} onChange={e => setColorB(e.target.value)}/><span>{colorB}</span></div></label></div></div><div className="upload-side"><div className="panel"><div className="panel-heading"><div><div className="eyebrow">PROCESSING</div><h2>Analysis setup</h2></div><SlidersHorizontal size={20}/></div><label>Detection model<select value={model} onChange={e => setModel(e.target.value)}>{settings?.models.map(m => <option key={m.id} value={m.id} disabled={!m.ready}>{m.name}{m.ready ? '' : ' · unavailable'}</option>)}</select></label>
  <label>Analysis profile<select value={profile} onChange={event => setProfile(event.target.value)}>
    <option value="quick">Quick · 640 px, every 4th frame</option>
    <option value="standard">Standard · saved settings</option>
    <option value="high_detail">High detail · 1600 px, every 2nd frame</option>
    <option value="evidence_review">Temporal evidence review · conservative team and possession</option>
    <option value="review_first">Review first · 960 px, every frame</option>
  </select></label>
  <label>Camera view<select value={cameraView} onChange={e => setCameraView(e.target.value)}>
    <option value="standard">Standard / sideline</option>
    <option value="overhead_sunlit">Vertical drone · visible shadows</option>
  </select></label>
  {cameraView === 'overhead_sunlit' && <>
    <label>Exclude right edge (%)<input type="number" min="0" max="50" value={excludeRight} onChange={e => setExcludeRight(Math.max(0, Math.min(50, Number(e.target.value))))}/></label>
    <p className="panel-note">Set the crop to leave out the bench. This mode uses visible shadows and supports player proposals on sunlit grass.</p>
  </>}
  <label>Compute device<select value={device} onChange={event => setDevice(event.target.value)}>
    <option value="cpu">CPU</option>
    <option value="mps">Apple Metal · native Mac only</option>
  </select></label>
  <div className="form-grid compact"><label>Start at (sec)<input type="number" min="0" value={start} onChange={e => setStart(Number(e.target.value))}/></label><label>End at (sec)<input type="number" min="1" max={duration ?? undefined} value={end} onChange={e => setEnd(e.target.value === '' ? '' : Number(e.target.value))}/></label></div><div className="analysis-note"><Activity size={18}/><p>Default analysis limit: {settings?.config.analysis.max_seconds ?? 300} seconds. The model runs locally and keeps uncertain frames marked unknown.</p></div><button className="btn primary full" disabled={!file || !title.trim() || busy} onClick={submit}>{busy ? <LoaderCircle className="spin" size={18}/> : <Play size={18} fill="currentColor"/>}{busy ? 'Uploading…' : 'Upload & start analysis'}</button></div><div className="panel privacy-panel"><ShieldCheck size={22}/><div><strong>Your footage stays local</strong><p>MatchVision stores uploads under this project on your Mac. No video is sent to a cloud inference API.</p></div></div></div></div></section>;
}

function MatchPage({ match, analysis, tab, setTab, refresh, back, onError, onNotice }: { match: Match | null; analysis: Analysis | null; tab: string; setTab: (tab: string) => void; refresh: () => Promise<void>; back: () => void; onError: (text: string) => void; onNotice: (text: string) => void }) {
  const [videoMode, setVideoMode] = useState<'original' | 'annotated'>('annotated'); const [videoTime, setVideoTime] = useState(0);
  const [showPlayers, setShowPlayers] = useState(true); const [showBall, setShowBall] = useState(true); const [showPossession, setShowPossession] = useState(true);
  const videoRef = useRef<HTMLVideoElement>(null);
  const frames = analysis?.frames || []; const events = analysis?.events || []; const summary = analysis?.summary;
  const frame = useMemo(() => frames.reduce<Frame | null>((best, candidate) => !best || Math.abs(candidate.time_seconds - videoTime) < Math.abs(best.time_seconds - videoTime) ? candidate : best, null), [frames, videoTime]);
  const isReady = Boolean(analysis?.analysis_run);
  const seek = (time: number) => { setTab('Studio'); setVideoTime(time); window.setTimeout(() => { if (videoRef.current) videoRef.current.currentTime = Math.max(0, time - Number(analysis?.analysis_run?.params.start_seconds || 0)); }, 100); };
  const reanalyze = async () => { if (!match || !window.confirm('Start a new analysis of this match?')) return; try { await api(`/api/matches/${match.id}/analyze`, jsonInit('POST', analysis?.analysis_run?.params ?? {})); await refresh(); onNotice('New analysis queued.'); } catch (e) { onError((e as Error).message); } };
  if (!match || !analysis) return <div className="loading"><LoaderCircle className="spin"/> Loading match…</div>;
  const tabs = ['Studio', 'Analyst', 'Possession', 'Shots & xG', 'Tactical', 'Players', 'Review', 'Exports'];
  return <section><button className="back-link" onClick={back}><ArrowLeft size={17}/> Back to library</button><div className="match-heading"><div><div className="eyebrow">MATCH CENTER <span className="mini-separator">·</span> {formatTime(match.duration)} FOOTAGE</div><h1>{match.title}</h1><div className="teams-line"><span className="team-swatch" style={{ background: match.color_a }}/>{match.team_a}<span className="versus">VS</span><span className="team-swatch" style={{ background: match.color_b }}/>{match.team_b}</div></div><div className="match-heading-actions"><span className={`tag large ${isReady ? 'tag-good' : ''}`}>{match.job?.status || 'Uploaded'}</span><button className="btn outline" onClick={reanalyze}><RefreshCw size={17}/> Reanalyze</button></div></div>
    {match.job && match.job.status !== 'completed' && <div className="job-panel"><div className="job-title"><div><LoaderCircle className={match.job.status === 'running' ? 'spin' : ''} size={20}/><strong>{match.job.status === 'running' ? 'Analysis in progress' : match.job.status === 'queued' ? 'Waiting for the local worker' : match.job.status === 'failed' ? 'Analysis failed' : 'Analysis cancelled'}</strong></div><span>{Math.round(match.job.progress * 100)}%</span></div><div className="progress-track"><span style={{ width: `${match.job.progress * 100}%` }}/></div><div className="job-foot"><span>{match.job.stage.replaceAll('_', ' ')} · {match.job.processed_frames}/{match.job.total_frames || '—'} frames</span>{['queued', 'running'].includes(match.job.status) && <button onClick={async () => { await api(`/api/jobs/${match.job!.id}/cancel`, { method: 'POST' }); await refresh(); }}>Cancel analysis</button>}</div>{match.job.error && <p className="error-text">{match.job.error}</p>}{['failed', 'cancelled'].includes(match.job.status) && <button className="btn outline" onClick={async () => { try { await api(`/api/jobs/${match.job!.id}/retry`, { method: 'POST' }); await refresh(); } catch (e) { onError((e as Error).message); } }}>Retry job</button>}</div>}
    <label className="mobile-section-picker">Match section<select value={tab} onChange={event => setTab(event.target.value)}>{tabs.map(item => <option key={item} value={item}>{item}</option>)}</select></label>
    <div className="tab-bar" role="tablist" aria-label="Match sections">{tabs.map(item => <button role="tab" aria-selected={tab === item} key={item} className={tab === item ? 'selected' : ''} onClick={() => setTab(item)}>{item}</button>)}</div>
    {tab === 'Studio' && <MatchStudio match={match} analysis={analysis} videoRef={videoRef} videoTime={videoTime} onTime={setVideoTime} refresh={refresh} onError={onError} onNotice={onNotice} onShots={() => setTab('Shots & xG')}/>}
    {tab === 'Analyst' && <AnalystStudio match={match} analysis={analysis} refresh={refresh} onError={onError} onNotice={onNotice}/>}
    {tab === 'Overview' && <><div className="metrics-grid"><Metric label="Possession · Team A" value={summary?.frames ? percent(summary.possession_share_all_frames.A) : '—'} detail="Share of all sampled frames"/><Metric label="Possession · Team B" value={summary?.frames ? percent(summary.possession_share_all_frames.B) : '—'} detail="Share of all sampled frames"/><Metric label="Unknown time" value={summary?.frames ? percent(summary.possession_share_all_frames.unknown) : '—'} detail="Never assigned to a team"/><Metric label="Observed ball frames" value={summary?.ball_observed_frames ?? '—'} detail={`${summary?.frames ?? 0} sampled frames`} accent/></div><div className="two-col"><div className="panel"><div className="panel-heading"><div><div className="eyebrow">MATCH SIGNAL</div><h2>Possession timeline</h2></div><BarChart3 size={20}/></div>{frames.length ? <PossessionStrip frames={frames} onSeek={seek}/> : <Empty icon={Clock3} title="Analysis pending" text="The possession timeline appears after processing finishes."/>}<div className="legend"><span><i className="legend-a"/> Team A</span><span><i className="legend-b"/> Team B</span><span><i className="legend-contested"/> Contested</span><span><i className="legend-unknown"/> Unknown</span></div></div><div className="panel"><div className="panel-heading"><div><div className="eyebrow">REVIEWED EVENTS</div><h2>Shot intelligence</h2></div><Target size={20}/></div><div className="shot-overview"><div><span>{match.team_a}</span><strong>{summary?.xg_verified_manual_shots.A?.toFixed(2) ?? '—'}</strong></div><div><span>VERIFIED xG</span><small>{summary?.shots_verified ?? 0} manually reviewed shots</small></div><div><span>{match.team_b}</span><strong>{summary?.xg_verified_manual_shots.B?.toFixed(2) ?? '—'}</strong></div></div><p className="panel-note">xG requires a manually verified shot in 11 vs 11 footage. This match format may leave xG unavailable. No automatic shot claim is made.</p><button className="text-action" onClick={() => setTab('Shots & xG')}>Review shots →</button></div></div><div className="panel evidence-panel"><CircleHelp size={19}/><div><strong>Video evidence: {analysis.evidence_assessment.level.replaceAll("_", " ")}</strong><p>{analysis.evidence_assessment.reasons.join(" · ")}. Coverage is a detector output count, not measured accuracy.</p></div></div><div className="panel evidence-panel"><ShieldCheck size={19}/><div><strong>Evidence status</strong><p>Player and ball detections are model estimates. Team colors and possession require review. Pitch geometry and automatic shot detection are unavailable for this video.</p></div></div></>}
    {tab === 'Video' && <div className="video-layout"><div className="panel video-panel"><div className="panel-heading"><div><div className="eyebrow">FRAME-LINKED REVIEW</div><h2>Video analysis</h2></div><div className="segmented"><button className={videoMode === 'original' ? 'on' : ''} onClick={() => setVideoMode('original')}>Original</button><button className={videoMode === 'annotated' ? 'on' : ''} onClick={() => setVideoMode('annotated')}>Annotated</button></div></div>{isReady ? <div className="video-shell"><video key={videoMode} ref={videoRef} src={`/api/matches/${match.id}/video/${videoMode}`} controls playsInline onTimeUpdate={e => setVideoTime(e.currentTarget.currentTime + (videoMode === 'annotated' ? Number(match.job?.params.start_seconds || 0) : 0))}/>{videoMode === 'original' && frame && <svg className="video-overlay" viewBox={`0 0 ${Math.min(match.width, Number(match.job?.params.max_width || match.width))} ${Math.round(match.height * Math.min(1, Number(match.job?.params.max_width || match.width) / match.width))}`} preserveAspectRatio="none">{showPlayers && frame.players.map((p, index) => <g key={`${p.track_id}-${index}`}><rect x={p.box[0]} y={p.box[1]} width={p.box[2] - p.box[0]} height={p.box[3] - p.box[1]} fill="none" stroke={p.team === 'A' ? '#b6ec48' : p.team === 'B' ? '#ffb66b' : '#bac7ce'} strokeWidth="3"/><text x={p.box[0]} y={p.box[1] - 8} fill="white" fontSize="21">{p.team || '?'} #{p.track_id}</text></g>)}{showBall && frame.ball_x != null && <circle cx={frame.ball_x} cy={frame.ball_y!} r="15" fill="none" stroke={frame.ball_status === 'observed' ? '#f6dc68' : '#869daa'} strokeWidth="4"/>}{showPossession && <text x="24" y="48" fill="white" fontSize="30">{frame.possession.toUpperCase()}</text>}</svg>}</div> : <Empty icon={Clapperboard} title="Video is preparing" text="The original and annotated players become available when processing completes."/>}<div className="video-toolbar"><label><input type="checkbox" checked={showPlayers} onChange={e => setShowPlayers(e.target.checked)}/> Player IDs</label><label><input type="checkbox" checked={showBall} onChange={e => setShowBall(e.target.checked)}/> Ball marker</label><label><input type="checkbox" checked={showPossession} onChange={e => setShowPossession(e.target.checked)}/> Possession</label></div><p className="panel-note">Overlay switches apply to the original video. The annotated export has permanent model overlays.</p></div><div className="panel frame-panel"><div className="eyebrow">CURRENT FRAME</div><h2>{formatTime(videoTime)}</h2><div className="frame-detail"><span>Ball status</span><strong>{frame?.ball_status || '—'}</strong></div><div className="frame-detail"><span>Ball confidence</span><strong>{frame?.ball_confidence?.toFixed(3) || '—'}</strong></div><div className="frame-detail"><span>Players visible</span><strong>{frame?.players.length ?? '—'}</strong></div><div className="frame-detail"><span>Possession</span><strong>{frame?.possession || '—'}</strong></div><div className="frame-detail"><span>Reason</span><strong>{frame?.possession_reason.replaceAll('_', ' ') || '—'}</strong></div><p className="panel-note">Predicted ball points are shown differently from observations and do not establish new possession.</p></div></div>}
    {tab === 'Possession' && <div className="two-col possession-grid"><div className="panel"><div className="panel-heading"><div><div className="eyebrow">FRAME-BASED ESTIMATE</div><h2>Possession intelligence</h2></div><Activity size={20}/></div>{frames.length ? <><div className="possession-bars">{(['A', 'B', 'contested', 'unknown'] as const).map(key => <div key={key}><div><span>{key === 'A' ? match.team_a : key === 'B' ? match.team_b : key}</span><strong>{summary?.possession_share_all_frames.unknown === 1 && ['A', 'B'].includes(key) ? 'N/A' : percent(summary?.possession_share_all_frames[key])}</strong></div><div className="bar-track"><span className={`bar-${key}`} style={{ width: summary?.possession_share_all_frames.unknown === 1 && ['A', 'B'].includes(key) ? 'N/A' : percent(summary?.possession_share_all_frames[key]) }}/></div></div>)}</div><PossessionStrip frames={frames} onSeek={seek}/><p className="panel-note">{summary?.analyzed_seconds.toFixed(2)} s analyzed · {summary?.possession_seconds.unknown.toFixed(2)} s unknown · {analysis.possession_intervals.length} sequences.</p><p className="panel-note">Denominator: every sampled analyzed frame, including contested and unknown. Manual corrections are shown with a separate audit trail.</p></> : <Empty icon={Activity} title="No possession data yet" text="Start analysis to generate a frame-based timeline."/>}</div><div className="panel"><div className="panel-heading"><div><div className="eyebrow">OBSERVABILITY</div><h2>Ball evidence</h2></div><Target size={20}/></div><Metric label="Observed frames" value={`${summary?.ball_observed_frames ?? 0} / ${summary?.frames ?? 0}`} detail="Predicted positions are excluded"/><div className="chart-box">{frames.length ? <ResponsiveContainer width="100%" height="100%"><AreaChart data={frames.filter((_, i) => i % Math.max(1, Math.floor(frames.length / 250)) === 0).map(f => ({ t: f.time_seconds, confidence: f.ball_confidence }))}><defs><linearGradient id="ball-area" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#b6ec48" stopOpacity={0.32}/><stop offset="100%" stopColor="#b6ec48" stopOpacity={0}/></linearGradient></defs><CartesianGrid stroke="#25404a" strokeDasharray="3 6"/><XAxis dataKey="t" tickFormatter={formatTime} stroke="#6c8791"/><YAxis domain={[0, 1]} stroke="#6c8791"/><Tooltip contentStyle={{ background: '#10232d', border: '1px solid #2b4650' }}/><Area type="monotone" dataKey="confidence" stroke="#b6ec48" fill="url(#ball-area)"/></AreaChart></ResponsiveContainer> : null}</div><p className="panel-note">This chart shows detector confidence, not a calibrated probability that possession is correct.</p></div></div>}
    {tab === 'Shots & xG' && <ShotsPanel match={match} events={events} candidates={analysis.shot_candidates} detectionStatus={analysis.shot_detection_status} refresh={refresh} seek={seek} onError={onError} onNotice={onNotice}/>}
    {tab === 'Tactical' && <PitchCalibration key={analysis.analysis_run?.id} match={match} analysis={analysis} time={videoTime} onVideo={seek}/>}
    {tab === 'Players' && <PlayerPanel frames={frames} match={match}/>}
    {tab === 'Review' && <ReviewPanel match={match} refresh={refresh} onError={onError} onNotice={onNotice}/>}
    {tab === 'Exports' && <div className="panel export-panel"><div className="panel-heading"><div><div className="eyebrow">YOUR ANALYSIS FILES</div><h2>Export Center</h2></div><ArrowDownToLine size={21}/></div><div className="export-grid">{([{ kind: 'annotated.mp4', title: 'Reviewed video', detail: 'H.264 MP4 with corrections and detections' }, { kind: 'raw_annotated.mp4', title: 'Raw model video', detail: 'Original inference before review' }, { kind: 'timeline.csv', title: 'Possession timeline', detail: 'Frame-level evidence and corrections' }, { kind: 'events.csv', title: 'Reviewed events', detail: 'Shots, xG and analyst tags' }, { kind: 'possession_sequences.csv', title: 'Possession sequences', detail: 'State intervals, duration and review provenance' }, { kind: 'match_stats.csv', title: 'Match statistics', detail: 'Possession, reviewed shots and passes' }, { kind: 'player_tracks.csv', title: 'Player tracks', detail: 'Temporary track IDs and detection boxes in pixels' }, { kind: 'json', title: 'Full analysis', detail: 'Structured data, evidence and limitations' }] as const).map(item => <a key={item.kind} className={`export-item ${item.kind === 'annotated.mp4' && !isReady ? 'disabled' : ''}`} href={item.kind === 'annotated.mp4' && !isReady ? undefined : `/api/matches/${match.id}/export/${item.kind}`} download><span><ArrowDownToLine size={22}/></span><div><strong>{item.title}</strong><small>{item.detail}</small></div><span>↗</span></a>)}</div><p className="panel-note">Shot map images and tactical exports need validated pitch data. The JSON always includes provenance and unavailable metrics.</p></div>}
  </section>;
}

function PossessionStrip({ frames, onSeek }: { frames: Frame[]; onSeek: (seconds: number) => void }) {
  const buckets = useMemo(() => { const count = Math.min(120, frames.length); const size = Math.ceil(frames.length / count); return Array.from({ length: count }, (_, i) => { const segment = frames.slice(i * size, (i + 1) * size); return { state: segment.reduce<Record<string, number>>((acc, f) => ({ ...acc, [f.possession]: (acc[f.possession] || 0) + 1 }), {}), time: segment[0]?.time_seconds ?? 0 }; }); }, [frames]);
  return <div className="timeline-strip" aria-label="Possession timeline">{buckets.map((bucket, i) => <button key={i} className={`state-${Object.entries(bucket.state).sort((a, b) => b[1] - a[1])[0]?.[0] || 'unknown'}`} title={`${formatTime(bucket.time)} · click to inspect`} onClick={() => onSeek(bucket.time)}/>)}</div>;
}

function ShotsPanel({ match, events, candidates, detectionStatus, refresh, seek, onError, onNotice }: { match: Match; events: EventRecord[]; candidates: ShotCandidate[]; detectionStatus: string; refresh: () => Promise<void>; seek: (seconds: number) => void; onError: (text: string) => void; onNotice: (text: string) => void }) {
  const [time, setTime] = useState(0); const [team, setTeam] = useState<'A' | 'B'>('A'); const [x, setX] = useState<number | ''>(''); const [y, setY] = useState<number | ''>(''); const [bodyPart, setBodyPart] = useState('Right Foot'); const [technique, setTechnique] = useState('Normal'); const [busy, setBusy] = useState(false);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [padding, setPadding] = useState(2);
  const shotVideo = useRef<HTMLVideoElement>(null);
  const shots = events.filter(e => e.kind === 'shot');
  const reviewedXg = shots.filter(shot => shot.xg != null);
  const totals = { A: 0, B: 0 };
  const xgTimeline = reviewedXg.map(shot => {
    if (shot.team === 'A' || shot.team === 'B') totals[shot.team] += shot.xg!;
    return { time: shot.time_seconds, A: totals.A, B: totals.B };
  });
  const selectShot = (shot: EventRecord) => { if (shotVideo.current) { shotVideo.current.pause(); shotVideo.current.currentTime = shot.time_seconds; } setEditingId(shot.id); setTime(shot.time_seconds); setTeam(shot.team as 'A' | 'B'); setX(shot.x); setY(shot.y); setBodyPart(shot.body_part); setTechnique(shot.technique); };
  const add = async () => { if (x === '' || y === '') return; setBusy(true); try { const payload = { time_seconds: time, team, x, y, body_part: bodyPart, technique }; if (editingId) await api(`/api/events/${editingId}`, jsonInit('PATCH', payload)); else await api(`/api/matches/${match.id}/shots`, jsonInit('POST', payload)); await refresh(); onNotice(match.match_type === 'eleven_a_side' ? 'Verified shot saved and xG recalculated.' : 'Verified shot saved. xG is unavailable for this match format.'); setEditingId(null); } catch (e) { onError((e as Error).message); } finally { setBusy(false); } };
  const decideCue = async (candidate: ShotCandidate) => {
    setBusy(true);
    try {
      const dismissed = candidate.status === 'dismissed';
      await api(`/api/matches/${match.id}/shot-candidates/${candidate.id}`, jsonInit('PUT', { status: dismissed ? 'pending' : 'dismissed' }));
      await refresh();
      onNotice(dismissed ? 'Cue restored for review.' : 'Cue dismissed.');
    } catch (e) { onError((e as Error).message); }
    finally { setBusy(false); }
  };
  const reviewCue = (candidate: ShotCandidate) => {
    const reviewed = shots.find(event => event.id === candidate.reviewed_event_id);
    shotVideo.current?.scrollIntoView({ block: 'center' });
    if (reviewed) {
      selectShot(reviewed);
      return;
    }
    const time = Number(((candidate.start + candidate.end) / 2).toFixed(3));
    setEditingId(null); setTime(time); setTeam(candidate.team); setX(''); setY('');
    if (shotVideo.current) {
      shotVideo.current.pause();
      shotVideo.current.currentTime = time;
    }
  };
  return <><section className="panel shot-candidates">
    <h2>Possible shots</h2>
    {detectionStatus === 'unsupported_camera' ? <p className="panel-note">Shot cueing currently requires a standard camera view.</p>
      : candidates.length > 0 ? <>
        <p className="panel-note">Fast releases from a tracked player can also be passes. Review the video before recording a shot.</p>
        {candidates.map(candidate => <div className="candidate-row" key={candidate.id}>
          <div><strong>{candidate.start.toFixed(2)}–{candidate.end.toFixed(2)} s</strong>
            <small>{candidate.team === 'A' ? match.team_a : match.team_b} · Track {candidate.track_id}{candidate.evidence === 'close_release_motion' ? ' · Motion-supported release' : ''} · {candidate.reviewed_event_id ? 'Reviewed shot in range' : candidate.status === 'dismissed' ? 'Dismissed' : 'Needs review'}</small></div>
          <div className="analyst-actions">
            {candidate.status !== 'dismissed' && <button className="btn outline" onClick={() => reviewCue(candidate)}>Open review</button>}
            {!candidate.reviewed_event_id && <button className="btn outline" disabled={busy} onClick={() => void decideCue(candidate)}>{candidate.status === 'dismissed' ? 'Restore cue' : 'Dismiss cue'}</button>}
          </div>
        </div>)}
      </> : <p className="panel-note">No clear release was found in the observed ball positions. You can still review and record a shot manually.</p>}
  </section><div className="two-col shots-grid"><div className="panel"><div className="panel-heading"><div><div className="eyebrow">SHOT LOCATION</div><h2>Pitch map</h2></div><Target size={20}/></div><Pitch shots={shots} selected={editingId ?? undefined} onSelect={selectShot} onPlace={(px, py) => { setX(Number(px.toFixed(1))); setY(Number(py.toFixed(1))); }}/>{xgTimeline.length > 0 && <section aria-label="Reviewed expected goals">
    <div className="xg-summary">
      {(['A', 'B'] as const).map(team => <div key={team}>
        <span>{team === 'A' ? match.team_a : match.team_b}</span>
        <strong>{reviewedXg.some(shot => shot.team === team) ? totals[team].toFixed(2) : 'N/A'} xG</strong>
      </div>)}
    </div>
    <div className="chart-box"><ResponsiveContainer width="100%" height="100%">
      <LineChart data={[{ time: 0, A: 0, B: 0 }, ...xgTimeline]}>
        <CartesianGrid stroke="#385256" strokeDasharray="3 6"/>
        <XAxis dataKey="time" type="number" domain={[0, match.duration]} tickFormatter={formatTime} stroke="#9ab5b0"/>
        <YAxis stroke="#9ab5b0"/>
        <Tooltip labelFormatter={value => formatTime(Number(value))} formatter={value => Number(value).toFixed(3)} contentStyle={{ background: '#10232d' }}/>
        {reviewedXg.some(shot => shot.team === 'A') && <Line type="stepAfter" dataKey="A" name={match.team_a} stroke="#70dfab" strokeWidth={2}/>}
        {reviewedXg.some(shot => shot.team === 'B') && <Line type="stepAfter" dataKey="B" name={match.team_b} stroke="#fcb978" strokeWidth={2}/>}
      </LineChart>
    </ResponsiveContainer></div>
    <p className="panel-note">Cumulative xG from reviewed shots with model estimates.</p>
  </section>}<p className="panel-note">Click the pitch to set a reviewed shot location. The 120 × 80 map is a normalized illustration, not camera-calibrated pitch tracking. Attacking direction is toward the right goal. Match format: {match.match_type.replaceAll('_', ' ')}.</p><div className="studio-options"><label>Highlight padding <select value={padding} onChange={event => setPadding(Number(event.target.value))}>{[1, 2, 3, 5].map(seconds => <option key={seconds} value={seconds}>{seconds} s</option>)}</select></label></div><div className="event-list">{shots.length ? shots.map(shot => <div key={shot.id} className="shot-entry"><button onClick={() => selectShot(shot)}><span className={`event-dot ${shot.team === 'B' ? 'b' : ''}`}/><strong>{formatTime(shot.time_seconds)}</strong><span>{shot.team === 'A' ? match.team_a : match.team_b} · edit verified shot</span><b>{shot.xg == null ? 'xG unavailable' : `${shot.xg.toFixed(2)} xG`}</b></button><button className="shot-watch" onClick={() => seek(shot.time_seconds)}>Watch</button><a className="btn outline" download aria-label={`Download shot highlight at ${shot.time_seconds.toFixed(2)} seconds`} href={`/api/matches/${match.id}/highlights/${shot.id}.mp4?padding=${padding}`}>Clip</a></div>) : <div className="event-empty">No reviewed shots yet. Video-derived xG requires a verified 11 vs 11 shot.</div>}</div></div><div className="panel review-form"><div className="eyebrow">VIDEO-LINKED SHOT REVIEW</div><h2>{editingId ? 'Edit reviewed shot' : 'Verify a shot'}</h2><video ref={shotVideo} className="shot-review-video" src={`/api/matches/${match.id}/video/original`} poster={`/api/matches/${match.id}/thumbnail`} controls playsInline preload="metadata" onTimeUpdate={event => { if (!editingId) setTime(Number(event.currentTarget.currentTime.toFixed(2))); }}/><p className="panel-note">The trained event-data model estimates xG from your verified time, pitch location, body part, and technique. Match footage is not automatically classified as a shot. xG is only calculated for reviewed 11 vs 11 shots; other formats remain unavailable.</p><label>Video timestamp (seconds)<input type="number" min="0" max={match.duration} value={time} onChange={e => setTime(Number(e.target.value))}/></label><label>Attacking team<select value={team} onChange={e => setTeam(e.target.value as 'A' | 'B')}><option value="A">{match.team_a}</option><option value="B">{match.team_b}</option></select></label><div className="form-grid compact"><label>Pitch X (0–120)<input type="number" min="0" max="120" value={x} onChange={e => setX(e.target.value === '' ? '' : Number(e.target.value))}/></label><label>Pitch Y (0–80)<input type="number" min="0" max="80" value={y} onChange={e => setY(e.target.value === '' ? '' : Number(e.target.value))}/></label></div><label>Body part<select value={bodyPart} onChange={e => setBodyPart(e.target.value)}><option>Right Foot</option><option>Left Foot</option><option>Head</option><option>Other</option></select></label><label>Technique<select value={technique} onChange={e => setTechnique(e.target.value)}><option>Normal</option><option>Volley</option><option>Half Volley</option><option>Lob</option><option>Backheel</option><option>Diving Header</option><option>Overhead Kick</option></select></label><button className="btn primary full" onClick={add} disabled={busy || x === '' || y === '' || time < 0 || time > match.duration}>{busy ? <LoaderCircle className="spin" size={18}/> : <Plus size={18}/>} {editingId ? 'Save shot correction' : 'Save verified shot'}</button>{editingId && <button className="btn secondary full" onClick={() => setEditingId(null)}>Cancel edit</button>}</div></div></>;
}

function PlayerPanel({ frames, match }: { frames: Frame[]; match: Match }) {
  const tracks = useMemo(() => { const map = new Map<number, { frames: number; first: number; last: number; team: Record<string, number>; class: string }>(); frames.forEach(f => f.players.forEach(p => { if (p.track_id < 0) return; const item = map.get(p.track_id) || { frames: 0, first: f.time_seconds, last: f.time_seconds, team: {}, class: p.class }; item.frames++; item.last = f.time_seconds; item.team[p.team || 'unknown'] = (item.team[p.team || 'unknown'] || 0) + 1; map.set(p.track_id, item); })); return [...map.entries()].map(([id, value]) => ({ id, ...value, teamName: Object.entries(value.team).sort((a, b) => b[1] - a[1])[0]?.[0] || 'unknown' })).sort((a, b) => b.frames - a.frames); }, [frames]);
  return <div className="panel"><div className="panel-heading"><div><div className="eyebrow">CAMERA TRACKS</div><h2>Visible players</h2></div><Activity size={20}/></div><p className="panel-note">IDs come from the tracker and may switch across occlusions. Shirt-team labels are color estimates, not verified player identity.</p>{tracks.length ? <div className="table-wrap"><table><thead><tr><th>Track ID</th><th>Team estimate</th><th>Visible frames</th><th>First seen</th><th>Last seen</th></tr></thead><tbody>{tracks.map(p => <tr key={p.id}><td>#{p.id}</td><td><span className="track-dot" style={{ background: p.teamName === 'A' ? match.color_a : p.teamName === 'B' ? match.color_b : '#82939b' }}/>{p.teamName === 'A' ? match.team_a : p.teamName === 'B' ? match.team_b : 'Unknown'}</td><td>{p.frames}</td><td>{formatTime(p.first)}</td><td>{formatTime(p.last)}</td></tr>)}</tbody></table></div> : <Empty icon={Activity} title="No tracks yet" text="Visible player tracks will appear after analysis."/>}</div>;
}

function ReviewPanel({ match, refresh, onError, onNotice }: { match: Match; refresh: () => Promise<void>; onError: (text: string) => void; onNotice: (text: string) => void }) {
  const [start, setStart] = useState(0); const [end, setEnd] = useState(2); const [team, setTeam] = useState('A'); const [reason, setReason] = useState('Verified from video'); const [audit, setAudit] = useState<{ id: string; target_type: string; new_value: string; reason: string; created_at: string }[]>([]);
  useEffect(() => { api<typeof audit>(`/api/matches/${match.id}/corrections`).then(setAudit).catch(() => {}); }, [match.id]);
  const save = async () => { try { await api(`/api/matches/${match.id}/possession-corrections`, jsonInit('POST', { start, end, team, reason })); await refresh(); setAudit(await api(`/api/matches/${match.id}/corrections`)); onNotice('Correction saved separately from the model prediction. Possession totals updated.'); } catch (e) { onError((e as Error).message); } };
  return <div className="two-col"><div className="panel review-form"><div className="eyebrow">EVENT REVIEW STUDIO</div><h2>Correct a possession segment</h2><p className="panel-note">Watch the video, then override a time interval. The original AI state remains in the export and the correction is audited.</p><div className="form-grid compact"><label>Start (seconds)<input type="number" min="0" max={match.duration} value={start} onChange={e => setStart(Number(e.target.value))}/></label><label>End (seconds)<input type="number" min="0" max={match.duration} value={end} onChange={e => setEnd(Number(e.target.value))}/></label></div><label>Reviewed state<select value={team} onChange={e => setTeam(e.target.value)}><option value="A">{match.team_a}</option><option value="B">{match.team_b}</option><option value="contested">Contested</option><option value="unknown">Unknown</option></select></label><label>Evidence note<input value={reason} onChange={e => setReason(e.target.value)}/></label><button className="btn primary full" onClick={save} disabled={end <= start}>Save review correction</button></div><div className="panel"><div className="eyebrow">AUDIT TRAIL</div><h2>Review history</h2>{audit.length ? <div className="audit-list">{audit.map(item => <div key={item.id}><span className="audit-icon"><Check size={16}/></span><div><strong>{item.target_type.replaceAll('_', ' ')}</strong><small>{item.reason} · {item.created_at}</small></div></div>)}</div> : <Empty icon={ShieldCheck} title="No corrections yet" text="Reviewed changes will appear here, separate from model predictions."/>}</div></div>;
}

function SettingsPage({ data, onSaved, onError }: { data: SettingsResponse | null; onSaved: () => void; onError: (text: string) => void }) {
  const [form, setForm] = useState<Record<string, number | string>>({}); const [busy, setBusy] = useState(false);
  useEffect(() => { if (data) setForm(data.config.analysis); }, [data]);
  const update = (key: string, value: number | string) => setForm(current => ({ ...current, [key]: value }));
  const save = async () => { setBusy(true); try { await api('/api/settings', jsonInit('PATCH', form)); onSaved(); } catch (e) { onError((e as Error).message); } finally { setBusy(false); } };
  return <section><div className="page-heading"><div><div className="eyebrow">LOCAL RUNTIME</div><h1>Analysis settings</h1><p>Defaults for new jobs. Existing analyses retain their original parameters.</p></div></div><div className="two-col"><div className="panel settings-form"><div className="panel-heading"><div><div className="eyebrow">MODEL & INFERENCE</div><h2>Processing profile</h2></div><Settings2 size={20}/></div><label>Default detector<select value={String(form.model || 'football_v5')} onChange={e => update('model', e.target.value)}>{data?.models.map(m => <option value={m.id} disabled={!m.ready} key={m.id}>{m.name}{m.ready ? '' : ' · missing'}</option>)}</select></label><div className="form-grid compact">{([{ key: 'image_size', label: 'Model input size' }, { key: 'max_width', label: 'Maximum frame width' }, { key: 'frame_stride', label: 'Frame stride' }, { key: 'max_seconds', label: 'Maximum analysis seconds' }] as const).map(item => <label key={item.key}>{item.label}<input type="number" value={Number(form[item.key] ?? 0)} onChange={e => update(item.key, Number(e.target.value))}/></label>)}</div><div className="form-divider"><span>DETECTION & POSSESSION</span></div><div className="form-grid compact">{([{ key: 'player_confidence', label: 'Player confidence', step: 0.01 }, { key: 'ball_confidence', label: 'Ball confidence', step: 0.01 }, { key: 'ball_association_confidence', label: 'Ball association confidence', step: 0.01 }, { key: 'possession_distance_fraction', label: 'Possession distance fraction', step: 0.005 }, { key: 'confirmation_frames', label: 'Confirmation frames', step: 1 }, { key: 'missing_ball_grace_frames', label: 'Ball gap grace frames', step: 1 }] as const).map(item => <label key={item.key}>{item.label}<input type="number" step={item.step} value={Number(form[item.key] ?? 0)} onChange={e => update(item.key, Number(e.target.value))}/></label>)}</div><button className="btn primary" disabled={busy} onClick={save}>{busy ? <LoaderCircle className="spin" size={18}/> : <Check size={18}/>} Save defaults</button></div><div className="panel"><div className="panel-heading"><div><div className="eyebrow">MODEL REGISTRY</div><h2>Available checkpoints</h2></div><Database size={20}/></div>{data?.models.map(m => <div className="model-row" key={m.id}><div><strong>{m.name}</strong><small>{m.purpose}</small><small>{m.source}</small>{m.note && <small>{m.note}</small>}</div><span className={`tag ${m.ready ? 'tag-good' : ''}`}>{m.ready ? 'Installed' : 'Missing'}</span></div>)}<div className="analysis-note"><CircleHelp size={18}/><p>The football model was evaluated on one source clip. Ball recall was 19.35% there. Different kits and camera views can perform worse.</p></div></div></div></section>;
}

export default App;
