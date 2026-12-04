// Rebuilds the engine's state from its event stream (engine/events.py).
// The same model serves live mode (events from the WebSocket) and replay mode (events from a
// recorded JSONL trace): apply events in order, then read the derived state.

export type EngineEvent = { t: number; type: string; [k: string]: any };

export type SegmentKind = "waiting" | "running" | "preempted";
export type Segment = { kind: SegmentKind; start: number; end: number | null };

export type ReqState = {
  id: string;
  arrived: number;
  promptLen: number;
  maxNew: number;
  segments: Segment[];
  firstToken: number | null;
  finished: number | null;
  outputLen: number;
  reason: string | null;
  cachedTokens: number;
  preemptions: number;
};

export type BlockState = "free" | "used" | "shared" | "cached";

export type StepPoint = {
  t: number;
  kind: string;
  numSeqs: number;
  tokens: number; // tokens produced by this step (one per request in it)
  running: number;
  waiting: number;
  kvUsed: number;
  kvCached: number;
  durationMs: number;
};

/** One line of the engine log: a notable event, described in plain English. */
export type LogKind = "engine" | "join" | "hit" | "preempt" | "resume" | "evict" | "summary" | "milestone" | "cancel";
export type LogEntry = { t: number; kind: LogKind; id?: string; text: string };

const LOG_LIMIT = 200;
const SUMMARY_EVERY_S = 5;
const BURST = 10; // this many arrivals between two steps reads as "arrived at once"
// Throughput is never divided by less time than this. Joining a busy engine, the first step is only
// milliseconds old, and its tokens over that sliver would read as tens of thousands per second.
const MIN_RATE_SPAN_S = 1;

/** Short name for a request: "#12" for numbered ids, "chat ab12" for API requests. */
export function shortId(id: string): string {
  const n = /^(?:req|api|demo)-(\d+)$/.exec(id);
  if (n) return `#${n[1]}`;
  if (id.startsWith("chatcmpl-")) return `chat ${id.slice(-4)}`;
  if (id.startsWith("cmpl-")) return `api ${id.slice(-4)}`;
  return id;
}

export class EngineModel {
  numBlocks = 0;
  blockSize = 16;
  kvUnit = "block";
  policy = "";
  device = "";
  kvBytes = 0;
  maxSeqs = 0;
  now = 0;
  requests = new Map<string, ReqState>();
  order: string[] = []; // request ids by arrival
  refs: Int32Array = new Int32Array(0);
  cached: Uint8Array = new Uint8Array(0);
  owners: Map<number, Set<string>> = new Map();
  steps: StepPoint[] = [];
  /** The step the engine is running right now (from step_started), or null between steps. */
  stepNow: { step: number; kind: string; numSeqs: number; numTokens: number; since: number } | null = null;
  preemptions = 0;
  promptTokens = 0;
  cachedPromptTokens = 0;
  events = 0;
  log: LogEntry[] = [];
  // Counters behind the log's aggregated lines.
  private sawStart = false;
  private sawHit = false;
  private arrivedSinceStep = 0;
  private arrivedInWindow = 0;
  private finishedInWindow = 0;
  private evictedSinceStep = 0;
  private windowStart: number | null = null;

  apply(e: EngineEvent): void {
    this.events++;
    this.now = Math.max(this.now, e.t);
    const r = e.id !== undefined ? this.requests.get(e.id) : undefined;
    switch (e.type) {
      case "engine_started": {
        this.policy = e.policy ?? "";
        this.device = e.device ?? "";
        this.kvBytes = e.kv_cache_bytes ?? 0;
        this.kvUnit = e.kv_unit ?? "block";
        this.blockSize = e.block_size ?? 16;
        this.maxSeqs = e.max_num_seqs ?? 0;
        this.resizeBlocks(e.kv_total ?? 0);
        if (e.kv_total) {
          const mb = this.kvBytes ? ` (${Math.round(this.kvBytes / 1e6).toLocaleString()} MB)` : "";
          const unit = this.kvUnit === "block" ? `blocks of ${this.blockSize} tokens` : "slots";
          // `joined`: the page connected to an engine that was already running (live mode).
          const what = e.joined ? "Connected to the running engine" : `Engine started${this.device ? ` on ${this.device}` : ""}`;
          this.note(e.t, "engine", `${what}: ${e.kv_total} KV cache ${unit}${mb}`);
        }
        break;
      }
      case "request_arrived": {
        const req: ReqState = {
          id: e.id, arrived: e.t, promptLen: e.prompt_len ?? 0, maxNew: e.max_new_tokens ?? 0,
          segments: [{ kind: "waiting", start: e.t, end: null }], firstToken: null, finished: null,
          outputLen: 0, reason: null, cachedTokens: 0, preemptions: 0,
        };
        this.requests.set(e.id, req);
        this.order.push(e.id);
        this.promptTokens += req.promptLen;
        this.arrivedSinceStep++;
        this.arrivedInWindow++;
        this.windowStart ??= e.t;
        break;
      }
      case "request_started":
      case "request_resumed": {
        if (!r) break;
        this.close(r, e.t);
        r.segments.push({ kind: "running", start: e.t, end: null });
        const cached = e.cached_tokens ?? 0;
        if (e.type === "request_started") {
          r.cachedTokens = cached;
          this.cachedPromptTokens += Math.min(r.cachedTokens, r.promptLen);
          if (cached > 0) {
            const blocks = Math.round(cached / this.blockSize);
            this.note(e.t, "hit", `joined the batch and reused ${blocks} cached block${blocks === 1 ? "" : "s"}, skipping ${cached} prompt tokens`, e.id);
          } else if (!this.sawStart) {
            this.note(e.t, "join", `joined the batch: it computes its whole ${r.promptLen}-token prompt first (prefill), then one token per step`, e.id);
          }
          this.sawStart = true;
        } else {
          this.note(e.t, "resume", cached > 0
            ? `was re-admitted; ${cached} of its tokens were still cached, the rest is recomputed`
            : "was re-admitted and recomputes its tokens", e.id);
        }
        break;
      }
      case "request_preempted": {
        if (!r) break;
        this.close(r, e.t);
        r.segments.push({ kind: "preempted", start: e.t, end: null });
        r.preemptions++;
        this.preemptions++;
        const lost = e.num_computed_lost ?? 0;
        this.note(e.t, "preempt", r.preemptions === 1
          ? `was preempted: the KV cache is full, so the newest request gives back its blocks and will recompute ${lost} tokens later`
          : `was preempted again (${r.preemptions} times now): it keeps being re-admitted and pushed out`, e.id);
        break;
      }
      case "first_token": {
        if (r && r.firstToken === null) r.firstToken = e.t;
        break;
      }
      case "request_finished": {
        if (!r) break;
        this.close(r, e.t);
        r.finished = e.t;
        r.outputLen = e.output_len ?? 0;
        r.reason = e.reason ?? null;
        this.finishedInWindow++;
        this.windowStart ??= e.t;
        if (r.reason === "abort") this.note(e.t, "cancel", "was cancelled by its client", e.id);
        break;
      }
      case "blocks_allocated":
      case "prefix_cache_hit": {
        for (const b of e.blocks as number[]) this.take(b, e.id);
        if (e.type === "prefix_cache_hit" && !this.sawHit) {
          this.sawHit = true;
          this.note(e.t, "milestone", "First prefix-cache hit: requests that start with the same prompt now reuse its blocks instead of recomputing them");
        }
        break;
      }
      case "blocks_freed": {
        const cached = new Set<number>((e.cached as number[]) ?? []);
        for (const b of e.blocks as number[]) {
          if (b >= this.refs.length) continue;
          this.refs[b] = Math.max(0, this.refs[b] - 1);
          this.owners.get(b)?.delete(e.id);
          if (this.refs[b] === 0) this.cached[b] = cached.has(b) ? 1 : 0;
        }
        break;
      }
      case "block_evicted": {
        if (e.block < this.cached.length) this.cached[e.block] = 0;
        this.evictedSinceStep++;
        break;
      }
      case "step_started":
        this.stepNow = { step: e.step ?? 0, kind: e.kind ?? "", numSeqs: e.num_seqs ?? 0, numTokens: e.num_tokens ?? 0, since: e.t };
        break;
      case "step": {
        if (this.numBlocks === 0 && e.kv_total) this.resizeBlocks(e.kv_total);
        const running = (e.running as string[] | undefined)?.length ?? 0;
        const waiting = e.waiting ?? 0;
        this.steps.push({
          t: e.t, kind: e.kind, numSeqs: e.num_seqs, tokens: e.num_seqs,
          running, waiting,
          kvUsed: e.kv_used ?? 0, kvCached: e.kv_cached ?? 0, durationMs: e.duration_ms ?? 0,
        });
        this.stepNow = null;
        this.summarize(e.t, running, waiting);
        break;
      }
    }
  }

  /** Lines that stand for many events: bursts, evictions and a periodic traffic summary. */
  private summarize(t: number, running: number, waiting: number) {
    if (this.arrivedSinceStep >= BURST) {
      this.note(t, "summary", `${this.arrivedSinceStep} requests arrived at once. The batch takes what fits in the KV cache; the rest wait`);
      this.arrivedInWindow -= this.arrivedSinceStep;
    }
    this.arrivedSinceStep = 0;
    if (this.evictedSinceStep > 0) {
      const n = this.evictedSinceStep;
      this.note(t, "evict", `Evicted ${n} idle cached block${n === 1 ? "" : "s"} to make room, least recently used first`);
      this.evictedSinceStep = 0;
    }
    if (this.windowStart !== null && t - this.windowStart >= SUMMARY_EVERY_S) {
      const secs = Math.round(t - this.windowStart);
      if (this.arrivedInWindow > 0 || this.finishedInWindow > 0) {
        this.note(t, "summary", `Last ${secs} s: ${this.arrivedInWindow} arrived, ${this.finishedInWindow} finished. Now ${running} running, ${waiting} waiting`);
      }
      this.arrivedInWindow = 0;
      this.finishedInWindow = 0;
      this.windowStart = null;
    }
  }

  private note(t: number, kind: LogKind, text: string, id?: string) {
    this.log.push({ t, kind, id, text });
    if (this.log.length > LOG_LIMIT) this.log.splice(0, this.log.length - LOG_LIMIT);
  }

  private resizeBlocks(n: number) {
    this.numBlocks = n;
    this.refs = new Int32Array(n);
    this.cached = new Uint8Array(n);
    this.owners = new Map();
  }

  private take(b: number, id: string) {
    if (b >= this.refs.length) return;
    this.refs[b]++;
    this.cached[b] = 0;
    let s = this.owners.get(b);
    if (!s) this.owners.set(b, (s = new Set()));
    s.add(id);
  }

  private close(r: ReqState, t: number) {
    const last = r.segments[r.segments.length - 1];
    if (last && last.end === null) last.end = t;
  }

  // ------------------------------------------------------------ derived views

  blockState(b: number): BlockState {
    if (this.refs[b] > 1) return "shared";
    if (this.refs[b] === 1) return "used";
    return this.cached[b] ? "cached" : "free";
  }

  blockCounts() {
    const c = { free: 0, used: 0, shared: 0, cached: 0 };
    for (let b = 0; b < this.numBlocks; b++) c[this.blockState(b)]++;
    return c;
  }

  /** The blocks a request holds right now (its block table, as a set). */
  blocksOf(id: string): Set<number> {
    const out = new Set<number>();
    for (const [b, ids] of this.owners) if (ids.has(id)) out.add(b);
    return out;
  }

  /** The most requests that ran in one step between t0 and t1 (the batch a request was part of). */
  peakBatch(t0: number, t1: number): number {
    let peak = 0;
    for (const s of this.steps) {
      if (s.t < t0) continue;
      if (s.t > t1) break;
      peak = Math.max(peak, s.running);
    }
    return peak;
  }

  /** The window the throughput tile averages over: 3 s, or 4 steps when steps are slower than that
   *  (on a CPU one step can take 2 s, and a 3 s window would swing with every step). */
  rateWindow(): number {
    const recent = this.steps.slice(-5).map((s) => s.durationMs / 1000).sort((a, b) => a - b);
    return Math.max(3, 4 * (recent[Math.floor(recent.length / 2)] ?? 0));
  }

  /** Output tokens per second over the last `window` seconds. */
  throughput(window = 3): number {
    let tokens = 0;
    const from = this.now - window;
    for (let i = this.steps.length - 1; i >= 0 && this.steps[i].t >= from; i--) tokens += this.steps[i].tokens;
    const span = Math.min(window, Math.max(this.now - (this.steps[0]?.t ?? this.now), MIN_RATE_SPAN_S));
    return tokens / span;
  }

  current() {
    let running = 0, waiting = 0, finished = 0;
    for (const r of this.requests.values()) {
      if (r.finished !== null) finished++;
      else if (r.segments[r.segments.length - 1]?.kind === "running") running++;
      else waiting++;
    }
    return { running, waiting, finished };
  }

  ttfts(): number[] {
    const out: number[] = [];
    for (const r of this.requests.values()) if (r.firstToken !== null) out.push(r.firstToken - r.arrived);
    return out.sort((a, b) => a - b);
  }

  /** Time series binned to `bin` seconds, for the charts. */
  series(bin = 0.5, windowSec = 60) {
    // Only completed bins: the newest, still-filling bin would plot as a false drop.
    const end = Math.floor(this.now / bin) * bin;
    const start = Math.max(0, end - windowSec);
    const n = Math.max(1, Math.round((end - start) / bin));
    const rows = Array.from({ length: n }, (_, i) => ({
      t: +(start + (i + 1) * bin).toFixed(2), tokPerS: 0, running: 0, waiting: 0, kvUsed: 0, kvCached: 0, _n: 0,
    }));
    for (const s of this.steps) {
      if (s.t < start) continue;
      const i = Math.min(n - 1, Math.floor((s.t - start) / bin));
      const row = rows[i];
      row.tokPerS += s.tokens / bin;
      row.running += s.running;
      row.waiting += s.waiting;
      row.kvUsed += s.kvUsed;
      row.kvCached += s.kvCached;
      row._n++;
    }
    // Carry the last known state through empty bins (idle engine) so lines don't drop to 0 falsely.
    let prev = { running: 0, waiting: 0, kvUsed: 0, kvCached: 0 };
    for (const row of rows) {
      if (row._n) {
        row.running = Math.round(row.running / row._n);
        row.waiting = Math.round(row.waiting / row._n);
        row.kvUsed = Math.round(row.kvUsed / row._n);
        row.kvCached = Math.round(row.kvCached / row._n);
        prev = { running: row.running, waiting: row.waiting, kvUsed: row.kvUsed, kvCached: row.kvCached };
      } else {
        Object.assign(row, prev);
      }
      row.tokPerS = Math.round(row.tokPerS);
    }
    return rows;
  }
}

export function percentile(sorted: number[], p: number): number | null {
  if (!sorted.length) return null;
  return sorted[Math.min(sorted.length - 1, Math.round((p / 100) * (sorted.length - 1)))];
}

export function parseJsonl(text: string): EngineEvent[] {
  const out: EngineEvent[] = [];
  for (const line of text.split("\n")) {
    const s = line.trim();
    if (!s) continue;
    try {
      out.push(JSON.parse(s));
    } catch {
      /* skip a truncated last line */
    }
  }
  return out;
}
