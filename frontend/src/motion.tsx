import { animate, motion, useMotionValue, useTransform } from 'motion/react';
import { useEffect } from 'react';

export const ease = [0.22, 1, 0.36, 1] as const;

/** A whole number that counts to its new value instead of jumping. */
export function Count({ value, suffix = '' }: { value: number; suffix?: string }) {
  const shown = useMotionValue(value);
  const text = useTransform(shown, v => `${Math.round(v)}${suffix}`);
  useEffect(() => { const c = animate(shown, value, { duration: .7, ease }); return () => c.stop(); }, [shown, value]);
  return <motion.span>{text}</motion.span>;
}

export function Skeleton({ count }: { count: number }) {
  return <div className="grid" aria-busy="true" aria-label="Loading">{Array.from({ length: count }, (_, i) =>
    <div key={i} className="card skeleton"><div className="sk-cover"/><div className="sk-line"/><div className="sk-line short"/></div>)}</div>;
}
