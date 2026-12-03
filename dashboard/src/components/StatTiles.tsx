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

/** Four headline numbers, then the secondary ones in a single line. */
export function StatTiles({ model }: { model: EngineModel }) {
  const cur = model.current();
  const counts = model.blockCounts();
  const ttfts = model.ttfts();
  const p50 = percentile(ttfts, 50);
  const hit = model.promptTokens ? model.cachedPromptTokens / model.promptTokens : 0;
  const used = counts.used + counts.shared;
  const ms = (s: number | null) => (s === null ? "—" : s < 1 ? (s * 1000).toFixed(0) : s.toFixed(2));
  return (
    <>
      <div className="tiles">
        <Tile label="Output throughput" value={model.throughput().toFixed(0)} unit="tok/s" note="last 3 s"
              help="Tokens generated per second, added up over every request in the batch." />
        <Tile label="Requests in the batch" value={String(cur.running)} note={`${cur.waiting} waiting`}
              help="Requests the engine runs together in one step. With continuous batching they join and leave at every step." />
        <Tile label="KV cache in use" value={model.numBlocks ? ((100 * used) / model.numBlocks).toFixed(0) : "—"} unit="%"
              note={`${used} of ${model.numBlocks} blocks`}
              help={`The model's memory of every token it has seen: a key and a value per layer. It's split into ${model.blockSize}-token blocks, handed out as requests grow.`} />
        <Tile label="Time to first token" value={ms(p50)} unit={p50 === null ? undefined : p50 < 1 ? "ms" : "s"} note="median"
              help="How long a request waits before the first word of its answer: time in the queue plus computing its prompt." />
      </div>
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
