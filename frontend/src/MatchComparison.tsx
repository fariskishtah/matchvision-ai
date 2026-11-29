import { useEffect, useState } from 'react';
import type { Analysis, Match } from './App';

export function MatchComparison({ matches }: { matches: Match[] }) {
  const [left, setLeft] = useState('');
  const [right, setRight] = useState('');
  const [reports, setReports] = useState<Analysis[] | null>(null);
  const [error, setError] = useState('');
  const eligible = matches.filter(match => match.job?.status === 'completed');
  useEffect(() => {
    setReports(null);
    setError('');
    if (!left || !right || left === right) return;
    const controller = new AbortController();
    Promise.all([left, right].map(async id => {
      const response = await fetch(`/api/matches/${id}/analysis`, {signal: controller.signal});
      if (!response.ok) throw Error('Could not load one of the selected matches.');
      return await response.json() as Analysis;
    })).then(data => { if (!controller.signal.aborted) setReports(data); })
      .catch(err => { if (!controller.signal.aborted) setError(err.message); });
    return () => controller.abort();
  }, [left, right]);
  if (eligible.length < 2) return null;
  return <section className="panel comparison-panel">
    <h2>Compare match evidence</h2>
    <div className="form-grid compact">
      {[{name:'First match', value:left, change:setLeft}, {name:'Second match', value:right, change:setRight}].map(field =>
        <label key={field.name}>{field.name}<select value={field.value} onChange={event => field.change(event.target.value)}>
          <option value="">Select a completed match</option>
          {eligible.map(match => <option key={match.id} value={match.id}>{match.title}</option>)}
        </select></label>
      )}
    </div>
    {error && <p role="alert">{error}</p>}
    {left && left === right && <p>Select two different matches.</p>}
    {reports && <div className="form-grid compact">
      {reports.map(({match, summary, evidence_assessment, analysis_run}) => <article key={match.id} className="comparison-item">
        <h3>{match.title}</h3>
        <dl>
          <div><dt>Analyzed footage</dt><dd>{summary.analyzed_seconds.toFixed(2)} s</dd></div>
          <div><dt>Model and sampling</dt><dd>{String(analysis_run?.params.model)} · stride {analysis_run?.params.frame_stride}</dd></div>
          <div><dt>Evidence quality</dt><dd>{evidence_assessment.level.replaceAll('_', ' ')}</dd></div>
          <div><dt>Ball observed</dt><dd>{summary.ball_observed_frames}/{summary.frames} frames</dd></div>
          <div><dt>Unknown possession</dt><dd>{summary.possession_seconds.unknown.toFixed(2)} s</dd></div>
          <div><dt>Reviewed shots in video</dt><dd>{summary.shots_verified}</dd></div>
        </dl>
      </article>)}
    </div>}
    {reports && <p className="panel-note">Review durations, evidence quality and sampling before comparing counts. Shots cover reviewed events in the full video.</p>}
  </section>;
}
