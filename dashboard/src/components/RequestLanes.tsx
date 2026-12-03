import { useEffect, useMemo, useRef, useState } from "react";
import { shortId, type EngineModel, type ReqState } from "../model";
import type { Theme } from "../theme";

const ROW = 11;
const GAP = 3;
const LEFT = 64;
const MAX_ROWS = 40;

/** What the pointer is on, shared by the request timeline and the block map so each lights up the other. */
export type Focus = { kind: "request"; id: string } | { kind: "block"; b: number } | null;

/** Short row label: "you" for the visitor's own request. */
function label(id: string, highlight: string) {
  return id === highlight ? "you" : shortId(id);
}

/** One row per request on a moving time window: queued (gray), running (blue), preempted (orange).
 *  The highlighted request (the visitor's own prompt) is always shown and marked. Hovering a row
 *  focuses that request; hovering a block in the block map dims every request that doesn't hold it. */
export function RequestLanes({ model, theme, maxWindowSec = 30, version, highlight = "", focus = null, onFocus }: {
  model: EngineModel; theme: Theme; maxWindowSec?: number; version: number; highlight?: string;
  focus?: Focus; onFocus?: (f: Focus) => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [hover, setHover] = useState<{ r: ReqState; x: number; y: number } | null>(null);
  // Draw at the panel's real width, so labels stay readable on a phone instead of shrinking.
  const [width, setWidth] = useState(760);
  const hasRows = model.order.length > 0;
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const measure = () => setWidth(Math.max(300, Math.round(el.clientWidth)));
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [hasRows]);
  const now = model.now;
  // The window grows with the run until it reaches maxWindowSec, then scrolls.
  const windowSec = Math.min(maxWindowSec, Math.max(5, now));
  const t0 = Math.max(0, now - windowSec);

  // Pick the rows worth seeing: everything in the batch (running or preempted) first, then the
  // head of the queue, then the most recently finished. Shown in arrival order.
  const rows = useMemo(() => {
    const active: ReqState[] = [], queued: ReqState[] = [], done: ReqState[] = [];
    for (const id of model.order) {
      const r = model.requests.get(id)!;
      const kind = r.segments[r.segments.length - 1]?.kind;
      if (r.finished !== null) { if (r.finished >= t0) done.push(r); }
      else if (kind === "running" || kind === "preempted" || r.preemptions > 0) active.push(r);
      else queued.push(r);
    }
    const pick = active.slice(0, MAX_ROWS);
    pick.push(...queued.slice(0, Math.max(0, Math.min(8, MAX_ROWS - pick.length))));
    pick.push(...done.slice(-Math.max(0, MAX_ROWS - pick.length)));
    pick.push(...queued.slice(8, 8 + Math.max(0, MAX_ROWS - pick.length)));
    // Always show the visitor's request and the focused one (a story moment points at it).
    for (const keep of [highlight, focus?.kind === "request" ? focus.id : ""]) {
      const r = model.requests.get(keep);
      if (r && !pick.includes(r) && (r.finished === null || r.finished >= t0)) {
        if (pick.length >= MAX_ROWS) pick.pop();
        pick.push(r);
      }
    }
    const arrival = new Map(model.order.map((id, i) => [id, i]));
    return pick.sort((a, b) => arrival.get(a.id)! - arrival.get(b.id)!);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [version, t0, highlight, focus?.kind === "request" ? focus.id : ""]);

  if (!rows.length) return <div className="empty">No requests yet.</div>;

  const plotW = width - LEFT - 8;
  const x = (t: number) => LEFT + ((Math.max(t, t0) - t0) / Math.max(windowSec, 1e-6)) * plotW;
  const height = rows.length * (ROW + GAP) + 22;
  const color = { waiting: theme.waiting, running: theme["series-1"], preempted: theme["series-2"] };
  const ticks = Array.from({ length: 7 }, (_, i) => t0 + (i * windowSec) / 6);
  // A focused block dims the requests that don't hold it; a focused request dims the others a little.
  const holders = focus?.kind === "block" ? model.owners.get(focus.b) : undefined;
  const opacity = (id: string) =>
    focus?.kind === "block" ? (holders?.has(id) ? 1 : 0.2) : focus?.kind === "request" ? (focus.id === id ? 1 : 0.45) : 1;

  return (
    <div className="lanes" ref={ref} onMouseLeave={() => { setHover(null); onFocus?.(null); }}>
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Request timeline">
        {ticks.map((t) => (
          <g key={t.toFixed(3)}>
            <line x1={x(t)} x2={x(t)} y1={0} y2={height - 18} stroke={theme.grid} strokeWidth={1} />
            <text x={x(t)} y={height - 4} fontSize={10} fill={theme["text-muted"]} textAnchor="middle">
              {t.toFixed(0)}s
            </text>
          </g>
        ))}
        {rows.map((r, i) => {
          const y = i * (ROW + GAP);
          return (
            <g key={r.id} opacity={opacity(r.id)} style={{ transition: "opacity 120ms" }}
               onMouseEnter={() => onFocus?.({ kind: "request", id: r.id })}
               onMouseMove={(ev) => {
                 const box = ref.current!.getBoundingClientRect();
                 setHover({ r, x: ev.clientX - box.left, y: ev.clientY - box.top });
               }}>
              <rect x={0} y={y - 1.5} width={width} height={ROW + 3} rx={3}
                    fill={r.id === highlight || (focus?.kind === "request" && focus.id === r.id) ? theme["series-1"] : "transparent"}
                    fillOpacity={0.14} />
              <text x={LEFT - 8} y={y + ROW - 2} fontSize={9.5} textAnchor="end"
                    fill={r.id === highlight ? theme["text-primary"] : theme["text-muted"]}
                    fontWeight={r.id === highlight ? 700 : 400}>
                {label(r.id, highlight)}
              </text>
              {r.segments.map((s, j) => {
                const end = s.end ?? now;
                if (end < t0) return null;
                const x1 = x(s.start), x2 = Math.max(x(end), x1 + 1.5);
                return <rect key={j} x={x1} y={y} width={Math.max(0, x2 - x1 - 1)} height={ROW} rx={2}
                             fill={color[s.kind]} />;
              })}
              {r.firstToken !== null && r.firstToken >= t0 && (
                <line x1={x(r.firstToken)} x2={x(r.firstToken)} y1={y - 1} y2={y + ROW + 1}
                      stroke={theme["text-primary"]} strokeWidth={1.5} />
              )}
            </g>
          );
        })}
      </svg>
      <div className="legend">
        <span><i className="swatch" style={{ background: theme.waiting }} />Queued</span>
        <span><i className="swatch" style={{ background: theme["series-1"] }} />Running</span>
        <span><i className="swatch" style={{ background: theme["series-2"] }} />Preempted (blocks freed, will recompute)</span>
        <span><i className="swatch" style={{ background: theme["text-primary"], width: 2, borderRadius: 0 }} />First token</span>
      </div>
      {hover && <LaneTooltip r={hover.r} x={hover.x} y={hover.y} now={now} blocks={model.blocksOf(hover.r.id).size} maxX={width - 250} />}
    </div>
  );
}

function LaneTooltip({ r, x, y, now, blocks, maxX }: { r: ReqState; x: number; y: number; now: number; blocks: number; maxX: number }) {
  const state = r.finished !== null ? `finished (${r.reason})` : r.segments[r.segments.length - 1]?.kind;
  const ttft = r.firstToken !== null ? `${((r.firstToken - r.arrived) * 1000).toFixed(0)} ms` : "—";
  const total = ((r.finished ?? now) - r.arrived).toFixed(2);
  return (
    <div className="tooltip" style={{ left: Math.max(0, Math.min(x + 14, maxX)), top: y + 12 }}>
      <div><b>{r.id}</b> · {state}</div>
      {blocks > 0 && <div><span className="k">Holds</span> {blocks} KV cache block{blocks === 1 ? "" : "s"} (lit up in the block map)</div>}
      <div><span className="k">Prompt</span> {r.promptLen} tokens{r.cachedTokens ? ` (${r.cachedTokens} from prefix cache)` : ""}</div>
      <div><span className="k">Output</span> {r.outputLen || "…"} / {r.maxNew} tokens</div>
      <div><span className="k">Time to first token</span> {ttft}</div>
      <div><span className="k">Elapsed</span> {total} s{r.preemptions ? ` · preempted ${r.preemptions}×` : ""}</div>
    </div>
  );
}
