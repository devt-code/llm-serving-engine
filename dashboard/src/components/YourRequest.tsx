import type { EngineModel } from "../model";

/** What the engine did with the visitor's own prompt, from the event stream (live mode). */
export function YourRequest({ model, id }: { model: EngineModel; id: string; version: number }) {
  const r = id ? model.requests.get(id) : undefined;
  if (!r) return null;
  const last = r.segments[r.segments.length - 1]?.kind;
  const status = r.finished !== null ? "Finished"
    : last === "running" ? "In the batch now"
    : last === "preempted" ? "Preempted, waiting to resume"
    : "Waiting in the queue";
  const start = r.segments.find((s) => s.kind === "running")?.start ?? null;
  const others = start !== null ? Math.max(0, model.peakBatch(start, r.finished ?? model.now) - 1) : null;
  return (
    <div className="you-card" aria-live="polite">
      <span className="you-title">Your request in the engine</span>
      <span>{status}</span>
      {others !== null && (others === 0
        ? <span>ran alone in the batch</span>
        : <span>ran alongside up to <b>{others}</b> other request{others === 1 ? "" : "s"}</span>)}
      <span>{r.cachedTokens > 0
        ? <>reused <b>{r.cachedTokens}</b> of {r.promptLen} prompt tokens from the prefix cache</>
        : <>computed all <b>{r.promptLen}</b> prompt tokens</>}</span>
      {r.firstToken !== null && <span>first token after <b>{(r.firstToken - r.arrived).toFixed(2)} s</b> in the engine</span>}
      {r.finished !== null && <span><b>{r.outputLen}</b> tokens generated</span>}
      {r.preemptions > 0 && <span>preempted <b>{r.preemptions}×</b></span>}
    </div>
  );
}
