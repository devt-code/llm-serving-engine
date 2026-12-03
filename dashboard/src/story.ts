// Key moments in a recorded run, found from its events. The replay explains each one in a short
// caption as it plays past (or, if the visitor asks, pauses there), so a first-time visitor knows
// what they're looking at.

import { shortId, type EngineEvent } from "./model";

export type Moment = { t: number; title: string; text: string; id?: string; key?: string };

/** Replay seconds between two key moments: at normal speed each caption gets this long on its own,
 *  enough to read it, and it's shown while what it describes is happening. */
const MOMENT_GAP_S = 10;
/** How long a caption stays up unless the next moment replaces it. A bit longer than the gap, so
 *  the strip doesn't blink back to its hint between two captions. */
const CAPTION_S = 12;
const MAX_MOMENTS = 6;
const BURST_WINDOW_S = 0.25;
const BURST_MIN = 20;
const THRASH_AFTER = 3; // preemptions of one request before we call it thrashing
// When not every kind of moment fits in the run, keep the ones that explain the most about it...
const PRIORITY = ["burst", "preempt", "thrash", "resume", "evict", "hit", "continuous", "finish-cached"];
// ...and tell them in this order, so each builds on the one before (a request is preempted before it comes back).
const STORY = ["burst", "continuous", "hit", "preempt", "resume", "thrash", "evict", "finish-cached"];

/** The largest group of arrivals within BURST_WINDOW_S of each other, if it's big enough to call a burst. */
function findBurst(events: EngineEvent[]): { t: number; n: number } | null {
  const times = events.filter((e) => e.type === "request_arrived").map((e) => e.t);
  let best: { t: number; n: number } | null = null;
  for (let i = 0, j = 0; i < times.length; i++) {
    while (times[i] - times[j] > BURST_WINDOW_S) j++;
    const n = i - j + 1;
    if (n >= BURST_MIN && (!best || n > best.n)) best = { t: times[j], n };
  }
  return best;
}

/** Every instance of each kind of moment, in time order. Any instance of a kind tells the same story,
 *  so findMoments can pick ones that are spread out, not all bunched up in the first few seconds. */
function findInstances(events: EngineEvent[]): Map<string, Moment[]> {
  const found = new Map<string, Moment[]>();
  const add = (key: string, m: Moment) => {
    const list = found.get(key) ?? [];
    list.push({ ...m, key });
    found.set(key, list);
  };
  const burst = findBurst(events);
  if (burst) {
    add("burst", {
      t: burst.t, title: "A burst arrives",
      text: `${burst.n} requests arrive at once. The scheduler admits as many as fit in the KV cache, and the rest wait in the queue (gray).`,
    });
  }

  const hits: { m: Moment; cached: number }[] = [];
  const resumes: { m: Moment; cached: number }[] = [];
  const preemptions = new Map<string, number>();
  let blockSize = 16;
  let running = 0; // requests in the last step
  for (const e of events) {
    const who = e.id !== undefined ? shortId(e.id) : "";
    switch (e.type) {
      case "engine_started":
        blockSize = e.block_size ?? 16;
        break;
      case "step":
        running = (e.running as string[] | undefined)?.length ?? 0;
        break;
      case "request_started": {
        const cached = e.cached_tokens ?? 0;
        if (cached > 0) {
          hits.push({
            cached,
            m: {
              t: e.t, id: e.id, title: "Prefix cache hit",
              text: `Request ${who} starts with the same ${cached} tokens as an earlier request, so it reuses their ${Math.round(cached / blockSize)} cached blocks and skips that part of the prefill. The green blocks are one copy, shared by every request that starts this way.`,
            },
          });
        } else if (running >= 2) {
          add("continuous", {
            t: e.t, id: e.id, title: "Continuous batching",
            text: `Request ${who} joins while ${running} others are mid-answer. The batch is rebuilt at every step, so a new request doesn't wait for a whole batch to finish.`,
          });
        }
        break;
      }
      case "blocks_freed": {
        const kept = (e.cached as number[] | undefined)?.length ?? 0;
        if (kept > 0) {
          add("finish-cached", {
            t: e.t, id: e.id, title: "Finished, but kept",
            text: `Request ${who} is done, but ${kept} of its blocks stay behind as "Cached, idle" in case a later request starts the same way. They're evicted only when memory runs out.`,
          });
        }
        break;
      }
      case "request_preempted": {
        const n = (preemptions.get(e.id) ?? 0) + 1;
        preemptions.set(e.id, n);
        add("preempt", {
          t: e.t, id: e.id, title: "Preemption",
          text: `The KV cache is full, so request ${who}, the newest, gives back its blocks and goes back to the queue (orange). It will recompute its ${e.num_computed_lost ?? 0} tokens later. Its output doesn't change, only its timing.`,
        });
        if (n === THRASH_AFTER) {
          add("thrash", {
            t: e.t, id: e.id, title: "Thrashing",
            text: `Request ${who} has now been preempted ${n} times: admitted, run for a few steps, pushed out again. Under this much memory pressure, some work gets done more than once.`,
          });
        }
        break;
      }
      case "request_resumed": {
        const cached = e.cached_tokens ?? 0;
        resumes.push({
          cached,
          m: {
            t: e.t, id: e.id, title: "Back in the batch",
            text: cached > 0
              ? `Request ${who} is re-admitted. ${cached} of its tokens are still in the prefix cache, so only the rest is recomputed.`
              : `Request ${who} is re-admitted and recomputes its tokens.`,
          },
        });
        break;
      }
      case "block_evicted":
        add("evict", {
          t: e.t, title: "Eviction",
          text: "To make room, an idle cached block is evicted. The least recently used one goes first.",
        });
        break;
    }
  }
  // Show a hit that reuses a lot (a shared system prompt), not one that only shares the chat template.
  const most = hits.reduce((m, h) => Math.max(m, h.cached), 0);
  for (const h of hits) if (h.cached * 2 >= most) add("hit", h.m);
  // And a resume that gets help from the prefix cache, if any do.
  const helped = resumes.some((r) => r.cached > 0);
  for (const r of resumes) if (r.cached > 0 || !helped) add("resume", r.m);
  return found;
}

/** The kinds in story order, each at its first instance at least MOMENT_GAP_S after the one before.
 *  Null if one of them doesn't fit before the run ends. */
function place(kinds: Set<string>, found: Map<string, Moment[]>): Moment[] | null {
  const out: Moment[] = [];
  let last = -Infinity;
  for (const k of STORY) {
    if (!kinds.has(k)) continue;
    const m = found.get(k)?.find((c) => c.t >= last + MOMENT_GAP_S);
    if (!m) return null;
    out.push(m);
    last = m.t;
  }
  return out;
}

export function findMoments(events: EngineEvent[]): Moment[] {
  const found = findInstances(events);
  // Most important kind first; each one stays only if the whole story still fits in the run.
  const kinds = new Set<string>();
  let best: Moment[] = [];
  for (const k of PRIORITY) {
    if (kinds.size === MAX_MOMENTS || !found.has(k)) continue;
    kinds.add(k);
    const placed = place(kinds, found);
    if (placed) best = placed;
    else kinds.delete(k);
  }
  return best;
}

/** The caption at replay time t: the latest moment passed, if it was less than CAPTION_S ago. */
export function captionAt(moments: Moment[], t: number): Moment | null {
  let last: Moment | null = null;
  for (const m of moments) {
    if (m.t > t) break;
    last = m;
  }
  return last && t - last.t < CAPTION_S ? last : null;
}
