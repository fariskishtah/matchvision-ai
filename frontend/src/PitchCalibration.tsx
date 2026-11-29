import { useEffect, useState } from 'react';
import type { Analysis, Match } from './App';

type Point = { image_x: number; image_y: number; pitch_x: number; pitch_y: number };
type Calibration = { length: number; width: number; landmarks: Point[]; dimension_basis: 'measured' | 'nominal' };
type Result = {
  calibration: Calibration;
  check_error_m: number;
  players: { track_id: number; team: string | null; point: [number, number] }[];
};

export function PitchCalibration({ match, analysis, time, onVideo }: {
  match: Match; analysis: Analysis; time: number; onVideo: (time: number) => void;
}) {
  const { frames, analysis_run: run } = analysis;
  const initialIndex = frames.findIndex(frame => frame.time_seconds >= time);
  const [index, setIndex] = useState(Math.max(0, initialIndex));
  const [length, setLength] = useState('');
  const [basis, setBasis] = useState<Calibration['dimension_basis']>('measured');
  const [width, setWidth] = useState('');
  const [pitchX, setPitchX] = useState('');
  const [pitchY, setPitchY] = useState('');
  const [landmarks, setLandmarks] = useState<Point[]>([]);
  const [result, setResult] = useState<Result | null>(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [pixel, setPixel] = useState<[number, number] | null>(null);
  const frame = frames[index];
  const base = frame && run ? `/api/matches/${match.id}/runs/${run.id}/frames/${frame.frame_number}` : '';
  useEffect(() => {
    if (!base) return;
    const controller = new AbortController();
    const previous = () => {
      setLandmarks([]); setResult(null); setPixel(null); setError(''); setLength(''); setWidth(''); setBasis('measured');
    };
    previous();
    fetch(`${base}/calibration`, { signal: controller.signal })
      .then(async response => {
        if (!response.ok) throw Error('Could not load this frame’s calibration.');
        const data: Result | null = await response.json();
        if (data && !controller.signal.aborted) {
          setResult(data);
          setLandmarks(data.calibration.landmarks);
          setBasis(data.calibration.dimension_basis);
          setLength(String(data.calibration.length));
          setWidth(String(data.calibration.width));
        }
      })
      .catch(err => { if (!controller.signal.aborted) setError(err.message); });
    return () => controller.abort();
  }, [base]);
  const add = () => {
    if (!pixel || !pitchX || !pitchY || landmarks.length >= 5) return;
    setLandmarks([...landmarks, { image_x: pixel[0], image_y: pixel[1], pitch_x: Number(pitchX), pitch_y: Number(pitchY) }]);
    setPixel(null); setPitchX(''); setPitchY(''); setResult(null);
  };
  const save = async () => {
    setBusy(true); setError('');
    try {
      const response = await fetch(`${base}/calibration`, {
        method: 'PUT', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ length: Number(length), width: Number(width), landmarks, dimension_basis: basis }),
      });
      const data = await response.json();
      if (!response.ok) throw Error(typeof data.detail === 'string' ? data.detail : 'Check the pitch dimensions and all five landmark coordinates.');
      setResult(data);
    } catch (err) { setError((err as Error).message); }
    finally { setBusy(false); }
  };
  if (!base) return <div className="panel"><h2>Pitch calibration</h2><p>Complete a video analysis to calibrate a sampled frame.</p></div>;
  return <section className="two-col calibration-layout">
    <div className="panel">
      <h2>Calibrate a video frame</h2>
      <label>Sampled frame {frame.frame_number} · {frame.time_seconds.toFixed(2)} s
        <input type="range" min="0" max={frames.length - 1} value={index} disabled={busy} onChange={e => setIndex(Number(e.target.value))}/>
      </label>
      <button className="btn outline" onClick={() => onVideo(frame.time_seconds)}>Watch this moment</button>
      <div className="calibration-image">
        <img src={`${base}.jpg`} alt="Original sampled frame for choosing pitch landmarks" draggable={false}
          onClick={e => {
            const rect = e.currentTarget.getBoundingClientRect();
            if (landmarks.length < 5 && !busy) setPixel([(e.clientX - rect.left) / rect.width, (e.clientY - rect.top) / rect.height]);
          }}/>
        {landmarks.map((point, i) => <b key={i} style={{ left: `${point.image_x * 100}%`, top: `${point.image_y * 100}%` }}>{i + 1}</b>)}
        {pixel && <b style={{left:`${pixel[0] * 100}%`, top:`${pixel[1] * 100}%`}}>+</b>}
      </div>
      <p className="panel-note">Pick four visible landmarks around the area of interest, then a fifth point to check the fit. Use nominal dimensions for approximate geometry when field measurements are unavailable. X runs along pitch length and Y across its width.</p>
      <label>Pitch dimensions<select value={basis} onChange={e => { setBasis(e.target.value as Calibration['dimension_basis']); setResult(null); }}><option value="measured">Measured</option><option value="nominal">Nominal (approximate)</option></select></label>
      <div className="form-grid compact">
        <label>Pitch length (m)<input type="number" min="1" max="120" value={length} onChange={e => { setLength(e.target.value); setResult(null); }}/></label>
        <label>Pitch width (m)<input type="number" min="1" max="90" value={width} onChange={e => { setWidth(e.target.value); setResult(null); }}/></label>
        <label>Landmark X (m)<input type="number" step="any" min="0" max={length || undefined} value={pitchX} onChange={e => setPitchX(e.target.value)}/></label>
        <label>Landmark Y (m)<input type="number" step="any" min="0" max={width || undefined} value={pitchY} onChange={e => setPitchY(e.target.value)}/></label>
      </div>
      <div className="studio-options">
        <button className="btn outline" disabled={busy || !pixel || !pitchX || !pitchY || landmarks.length >= 5} onClick={add}>Add landmark {Math.min(5, landmarks.length + 1)}</button>
        <button className="btn outline" disabled={busy || !landmarks.length} onClick={() => { setLandmarks(landmarks.slice(0, -1)); setResult(null); }}>Remove last</button>
        <button className="btn primary" disabled={busy || !length || !width || landmarks.length !== 5} onClick={save}>Save calibration</button>
      </div>
      {error && <p role="alert" className="banner banner-error">{error}</p>}
    </div>
    <div className="panel">
      <h2>Player positions</h2>
      {result ? <>
        <p>{result.calibration.dimension_basis === 'nominal' ? 'Nominal geometry · ' : ''}Check landmark error {result.check_error_m.toFixed(2)} m · {result.players.length} tracks inside the calibrated region.</p>
        <svg className="calibration-pitch" viewBox={`-4 -4 ${result.calibration.length + 8} ${result.calibration.width + 8}`} role="img" aria-label="Estimated player positions on the calibrated frame">
          <rect x="0" y="0" width={result.calibration.length} height={result.calibration.width} fill="#173a31" stroke="#93c3ae" strokeWidth=".3"/>
          <path d={`M ${result.calibration.length / 2} 0 v ${result.calibration.width}`} stroke="#93c3ae" strokeWidth=".25"/>
          {result.players.map(player => <g key={player.track_id}>
            <circle cx={player.point[0]} cy={player.point[1]} r="1.15" fill={player.team === 'A' ? match.color_a : player.team === 'B' ? match.color_b : '#919eac'} stroke="white" strokeWidth=".21"/>
            <text x={player.point[0]} y={player.point[1] - 1.6} fill="white" textAnchor="middle" fontSize="1.9">{player.track_id}</text>
          </g>)}
        </svg>
      </> : <p>Save five landmarks to project the detected players inside the marked area.</p>}
      <p className="panel-note">The map applies to this exact video frame. Player positions use estimated feet from tracking boxes. Movement, heatmaps and ball positions need additional verified geometry.</p>
    </div>
  </section>;
}
