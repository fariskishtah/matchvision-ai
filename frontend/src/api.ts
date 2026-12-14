export type Job = {
  id: string; status: string; stage: string; progress: number; processed_frames: number; total_frames: number;
  error: string | null; warnings: string[]; params: Record<string, number | string>; eta_seconds?: number | null;
  frames_per_second?: number | null; elapsed_seconds?: number; resume_count?: number; checkpoint?: string | null;
};
export type Match = {
  id: string; title: string; team_a: string; team_b: string; competition?: string | null; color_a: string; color_b: string;
  match_date: string | null; match_type: string; file_name: string; file_bytes: number; duration: number;
  width: number; height: number; fps: number; created_at: string; job?: Job | null;
};
export type Player = { track_id: number; team: string | null; class: string; confidence: number | null; box: number[]; number?: number | null; number_source?: string };
export type Frame = {
  frame_number: number; time_seconds: number; ball_status: string; ball_source?: string | null; ball_x: number | null; ball_y: number | null;
  ball_confidence: number | null; possession: string; possession_reason: string; players: Player[]; ball_size?: number | null;
  controller_track?: number | null; play_state?: string; timeline_state?: string;
};
export type EventRecord = {
  id: string; time_seconds: number; kind: string; team: string; x: number; y: number; body_part: string; technique: string;
  xg: number | null; source: string; status: string; shooter_track?: number | null; shooter_number?: number | null; xg_source?: string | null;
};
export type Headline = {
  status: string; evidence?: 'measured' | 'none'; measured_percent?: { A: number; B: number } | null; estimated_percent?: { A: number; B: number } | null; percent: { A: number; B: number } | null;
  confirmed_control_seconds: number; live_seconds: number; control_coverage: number | null; seconds: Record<string, number>; reviewed_seconds: number;
  confirmed_percent?: Split | null; carried_seconds?: number; reviewed_control_seconds?: number;
  minimums?: { seconds: number; window_seconds: number };
  possession_coverage?: number | null; team_seconds?: { A: number; B: number };
};
export type Split = { A: number; B: number };
export type Carried = { start: number; end: number; team: 'A' | 'B'; confirmed_seconds: number };
export type PossessionWindow = { start: number; end: number; confirmed_control_seconds: number; percent: Split | null; measured_percent: Split | null };
/** Same snapping as the server: 50-50, 60-40, 70-30 or 80-20, always summing to 100. */
export function bucketSplit(shareA: number | null): Split {
  if (shareA == null) return { A: 50, B: 50 };
  const lead = Number((Math.abs(shareA - .5) * 100).toFixed(8));
  const bucket = lead < 5 ? 50 : lead < 15 ? 60 : lead < 25 ? 70 : 80;
  const a = shareA >= .5 ? bucket : 100 - bucket;
  return { A: a, B: 100 - a };
}
export type Interval = { start: number; end: number; duration: number; state: string; estimated_state?: string; fallback?: boolean; reviewed: boolean };
export type ShotCue = {
  id: string; evidence?: string; start: number; end: number; team: 'A' | 'B'; track_id: number; number?: number | null; status: string;
  reviewed_event_id?: string; classification?: string; replay_at?: number | null;
};
export type Analysis = {
  match: Match; job: Job | null; analysis_run: Job | null; frames: Frame[]; possession_intervals: Interval[]; events: EventRecord[];
  possession_carried?: Carried[]; possession_windows?: PossessionWindow[];
  shot_candidates: ShotCue[]; shot_detection_status: string; review_revision: string; corrections_revision?: string;
  summary: { analyzed_seconds: number; frames: number; ball_observed_frames: number; shots_verified: number; xg_verified_manual_shots: Record<string, number | null>; possession_headline?: Headline; model_possession_headline?: Headline | null };
  limitations: string[];
};
export type Model = { id: string; name: string; purpose: string; ready: boolean; source: string; note?: string };
export type Settings = { config: { analysis: Record<string, number | string>; resources: { max_workers: number } }; models: Model[] };
export type Dashboard = { matches: number; completed: number; active_jobs: number; video_hours: number };

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try { const data = await response.json(); message = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail); } catch { /* keep status */ }
    throw new Error(message);
  }
  return response.status === 204 ? undefined as T : response.json();
}
export const send = (method: string, body: unknown): RequestInit => ({ method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });

export const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
export const duration = (s: number) => s >= 3600 ? `${Math.floor(s / 3600)} h ${Math.round(s % 3600 / 60)} min` : s >= 60 ? `${Math.round(s / 60)} min` : `${Math.round(s)} s`;
export const bytes = (n: number) => n < 1024 ** 3 ? `${(n / 1024 ** 2).toFixed(0)} MB` : `${(n / 1024 ** 3).toFixed(1)} GB`;
export const teamName = (match: Match, team: string | null | undefined) => team === 'A' ? match.team_a : team === 'B' ? match.team_b : null;
export const teamColor = (match: Match, team: string | null | undefined) => team === 'A' ? match.color_a : team === 'B' ? match.color_b : '#94a3b8';
export const statusLabel: Record<string, string> = { completed: 'Ready', running: 'Analysing', queued: 'Queued', failed: 'Failed', cancelled: 'Stopped', uploaded: 'Not analysed' };
export const statusTone = (status?: string) => status === 'completed' ? 'good' : status === 'running' || status === 'queued' ? 'busy' : status === 'failed' ? 'bad' : 'muted';
