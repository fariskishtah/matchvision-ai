import { Play, SlidersHorizontal, Trash2 } from 'lucide-react';
import type { Match } from './App';

const formatTime = (seconds: number) => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;

export function MatchCard({ match: m, onOpen, onDelete, onRename }: { match: Match; onOpen: () => void; onDelete: () => void; onRename: () => void }) {
  return <article className="match-card"><button className="match-cover" onClick={onOpen} aria-label={`Open ${m.title}`}><img src={`/api/matches/${m.id}/thumbnail`} alt="" loading="lazy"/><span className="cover-play"><Play size={24} fill="currentColor"/></span><span className="cover-duration">{formatTime(m.duration)}</span></button><div className="match-card-body"><div className="match-card-top"><span className={`tag ${m.job?.status === 'completed' ? 'tag-good' : ''}`}>{m.job?.status || 'Uploaded'}</span><span>{new Date(m.created_at + 'Z').toLocaleDateString()}</span></div><h3>{m.title}</h3><div className="match-format">{m.width} × {m.height} · {m.match_type.replaceAll('_', ' ')}</div><p><i style={{ background: m.color_a }}/> {m.team_a} <span>vs</span> <i style={{ background: m.color_b }}/> {m.team_b}</p><div className="match-actions"><button onClick={onOpen}>Open analysis →</button><button onClick={onRename} aria-label={`Rename ${m.title}`} title="Rename"><SlidersHorizontal size={16}/></button><button onClick={onDelete} aria-label={`Delete ${m.title}`} title="Delete"><Trash2 size={16}/></button></div></div></article>;
}
