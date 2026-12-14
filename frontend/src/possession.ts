import { bucketSplit } from './api.ts';
import type { Carried, Interval } from './api.ts';

// Intervals are disjoint and sorted. A seek should not scan a full match.
function firstAfter(items: { end: number }[], time: number) {
  let lo = 0, hi = items.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (items[mid].end <= time) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

export function currentInterval(items: Interval[], time: number) {
  const item = items[firstAfter(items, time)];
  return item?.start <= time ? item : null;
}

export function recentPossession(items: Carried[], now: number, minimum = 3) {
  const from = now - 60;
  const seconds = { A: 0, B: 0 };
  let direct = 0;
  for (let i = firstAfter(items, from); i < items.length && items[i].start < now; i++) {
    const item = items[i];
    const overlap = Math.min(item.end, now) - Math.max(item.start, from);
    seconds[item.team] += overlap;
    if (item.confirmed_seconds > 0) direct += overlap;
  }
  const total = seconds.A + seconds.B;
  return direct + 1e-6 >= minimum && total > 0 ? bucketSplit(seconds.A / total) : null;
}
