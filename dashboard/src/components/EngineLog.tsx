import { shortId, type EngineModel, type LogEntry, type LogKind } from "../model";

const SHOWN = 14;

const DOT: Record<LogKind, string> = {
  engine: "var(--text-muted)", join: "var(--series-1)", hit: "var(--series-3)", preempt: "var(--series-2)",
  resume: "var(--series-1)", evict: "var(--text-muted)", summary: "var(--text-muted)",
  milestone: "var(--series-3)", cancel: "var(--text-muted)",
};

/** The visitor's own request as log lines, built from its state (live mode). */
function yourLines(model: EngineModel, mine: string): LogEntry[] {
  const r = mine ? model.requests.get(mine) : undefined;
  if (!r) return [];
  const out: LogEntry[] = [{ t: r.arrived, kind: "join", id: mine, text: `arrived with a ${r.promptLen}-token prompt` }];
  const start = r.segments.find((s) => s.kind === "running");
  if (start) {
    const others = Math.max(0, model.peakBatch(start.start, start.start + 1) - 1);
    const cache = r.cachedTokens ? `, reusing ${r.cachedTokens} cached prompt tokens` : "";
    const company = others === 0 ? "joined the batch on its own" : `joined the batch alongside ${others} other request${others === 1 ? "" : "s"}`;
    out.push({ t: start.start, kind: "join", id: mine, text: `${company}${cache}` });
  }
  if (r.firstToken !== null) out.push({ t: r.firstToken, kind: "join", id: mine, text: `got its first token after ${(r.firstToken - r.arrived).toFixed(2)} s` });
  if (r.finished !== null) out.push({ t: r.finished, kind: "join", id: mine, text: `finished: ${r.outputLen} tokens` });
  return out;
}

/** Notable engine events in plain English, newest first, built from the same event stream as every
 *  other panel. Routine arrivals and finishes are summarized every few seconds instead of listed. */
export function EngineLog({ model, mine = "" }: { model: EngineModel; version: number; mine?: string }) {
  // The visitor's join is described by yourLines, so drop the log's own line for it.
  const base = model.log.filter((l) => !(mine && l.id === mine && (l.kind === "hit" || l.kind === "join")));
  const lines = [...base, ...yourLines(model, mine)]
    .filter((l) => l.t <= model.now)
    .sort((a, b) => b.t - a.t)
    .slice(0, SHOWN);
  if (!lines.length) return <div className="empty">Events show up here as the engine runs.</div>;
  return (
    <ol className="log">
      {lines.map((l) => {
        const you = !!mine && l.id === mine;
        return (
          <li key={`${l.t}|${l.kind}|${l.id ?? ""}|${l.text.slice(0, 24)}`} className={you ? "you" : undefined}>
            <span className="t">{l.t.toFixed(1)}s</span>
            <i className="dot" style={{ background: you ? "var(--series-1)" : DOT[l.kind] }} />
            <span>
              {l.id !== undefined && <b>{you ? "Your request" : shortId(l.id)} </b>}
              {l.text}
            </span>
          </li>
        );
      })}
    </ol>
  );
}
