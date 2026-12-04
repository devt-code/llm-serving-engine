import { percentile, type EngineModel } from "../model";
import { Help } from "./Help";

function Tile({ label, value, unit, note, help }: { label: string; value: string; unit?: string; note?: string; help?: string }) {
  return (
    <div className="tile">
      <div className="label">{label}{help && <Help text={help} />}</div>
      <div className="value">{value}{unit && <span className="unit">{unit}</span>}</div>
      {note && <div className="note">{note}</div>}
    </div>
  );
}

const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;

/** What the engine is doing right now. The numbers only change when a step finishes, so during a long
 *  step (about 2 s on a 2-core CPU) this line shows the step in progress instead of a frozen page. */
function EngineNow({ model, active }: { model: EngineModel; active: boolean }) {
  const now = model.stepNow;
  const elapsed = now ? model.now - now.since : 0;
  const last = model.steps[model.steps.length - 1];
  // A step shows once it has run for 0.3 s (so fast GPU steps don't flicker), or at once if there's no
  // earlier step to show instead.
  const showNow = now !== null && (elapsed >= 0.3 || !last);
  let text: string;
  if (now && showNow) {
    text = now.kind === "prefill"
      ? `Step ${now.step}: reading ${plural(now.numSeqs, "new prompt")} (${now.numTokens.toLocaleString()} tokens) · ${elapsed.toFixed(1)} s`
      : `Step ${now.step}: writing the next token for ${plural(now.numSeqs, "request")} · ${elapsed.toFixed(1)} s`;
  } else if (last && (active || now)) {
    const secs = last.durationMs / 1000;
    text = `Last step: ${plural(last.numSeqs, "request")} in ${secs < 1 ? `${Math.round(secs * 1000)} ms` : `${secs.toFixed(1)} s`}`;
  } else if (active) {
    text = "Requests are waiting for the engine's next step";
  } else {
    text = "Engine idle";
  }
  return (
    <div className={`engine-now${showNow ? " busy" : ""}`} aria-live="off">
      <i className="dot" aria-hidden="true" />
      <span className="text">{text}</span>
      <Help text="Each step is one forward pass: a prefill reads new prompts, and a decode writes one more token for every running request. The numbers above update when a step finishes." />
    </div>
  );
}

/** Four headline numbers, what the engine is doing right now, then the secondary numbers in a single line. */
export function StatTiles({ model }: { model: EngineModel }) {
  const cur = model.current();
  const counts = model.blockCounts();
  const ttfts = model.ttfts();
  const p50 = percentile(ttfts, 50);
  const hit = model.promptTokens ? model.cachedPromptTokens / model.promptTokens : 0;
  const used = counts.used + counts.shared;
  const win = model.rateWindow();
  const ms = (s: number | null) => (s === null ? "—" : s < 1 ? (s * 1000).toFixed(0) : s.toFixed(2));
  return (
    <>
      <div className="tiles">
        <Tile label="Output throughput" value={model.throughput(win).toFixed(0)} unit="tok/s" note={`last ${Math.round(win)} s`}
              help="Tokens generated per second, added up over every request in the batch." />
        <Tile label="Requests in the batch" value={String(cur.running)} note={`${cur.waiting} waiting`}
              help="Requests the engine runs together in one step. With continuous batching they join and leave at every step." />
        <Tile label="KV cache in use" value={model.numBlocks ? ((100 * used) / model.numBlocks).toFixed(0) : "—"} unit="%"
              note={`${used} of ${model.numBlocks} blocks`}
              help={`The model's memory of every token it has seen: a key and a value per layer. It's split into ${model.blockSize}-token blocks, handed out as requests grow.`} />
        <Tile label="Time to first token" value={ms(p50)} unit={p50 === null ? undefined : p50 < 1 ? "ms" : "s"} note="median"
              help="How long a request waits before the first word of its answer: time in the queue plus computing its prompt." />
      </div>
      <EngineNow model={model} active={cur.running + cur.waiting > 0} />
      <div className="minor-stats">
        <span>Prefix cache hits <b>{(100 * hit).toFixed(0)}%</b> of prompt tokens
          <Help text="A request whose beginning matches one already computed reuses those blocks instead of recomputing them." /></span>
        <span>Completed <b>{cur.finished}</b></span>
        <span>Preemptions <b>{model.preemptions}</b>
          <Help text="When the KV cache is full, the newest request gives back its blocks and waits. It recomputes them later, and its output doesn't change." /></span>
      </div>
    </>
  );
}
