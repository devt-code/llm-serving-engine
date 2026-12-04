import { useEffect, useState } from "react";
import { AskBox } from "./components/AskBox";
import { BlockMap } from "./components/BlockMap";
import { KvChart, QueueChart, ThroughputChart } from "./components/Charts";
import { EngineLog } from "./components/EngineLog";
import { Help } from "./components/Help";
import { RequestLanes, type Focus } from "./components/RequestLanes";
import { StatTiles } from "./components/StatTiles";
import { YourRequest } from "./components/YourRequest";
import type { EngineModel } from "./model";
import { useLive, useLoadGenerator, useReplay, type TraceInfo } from "./sources";
import { useTheme } from "./theme";

type Mode = "replay" | "live";
const REPO = "https://github.com/devt-code/llm-serving-engine";
const LIVE_DEMO = "https://devt-code--llm-serving-engine.us-east.modal.run"; // deploy/modal/app.py
// Set when the engine serves this dashboard itself (the Docker image and the live demo): Live mode
// then talks to the same server and opens first.
const SAME_ORIGIN = import.meta.env.VITE_SAME_ORIGIN === "1";

export default function App() {
  const params = new URLSearchParams(location.search);
  const [mode, setMode] = useState<Mode>(params.has("live") || SAME_ORIGIN ? "live" : "replay");
  const [server, setServer] = useState(params.get("server") ?? (SAME_ORIGIN ? location.origin : "http://localhost:8000"));
  const theme = useTheme();
  const live = useLive(server, mode === "live");
  const replay = useReplay();
  const [traces, setTraces] = useState<TraceInfo[]>([]);
  const [trace, setTrace] = useState("");
  const [mine, setMine] = useState(""); // id of the visitor's latest prompt, marked in the timeline

  useEffect(() => {
    fetch("traces/index.json")
      .then((r) => (r.ok ? r.json() : []))
      .then((list: TraceInfo[]) => {
        setTraces(list);
        if (list.length) setTrace(list[0].file);
      })
      .catch(() => setTraces([]));
  }, []);

  useEffect(() => {
    if (mode === "replay" && trace) void replay.loadUrl(`traces/${trace}`);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [trace, mode]);

  const model = mode === "live" ? live.model : replay.model;
  const version = mode === "live" ? live.version : replay.version;
  if (import.meta.env.DEV) (window as unknown as { __model: EngineModel }).__model = model; // for debugging in devtools
  const info = traces.find((t) => t.file === trace);

  // "Watch it run": the first recording from the start, with captions at its key moments.
  const watch = () => {
    const first = traces[0]?.file;
    if (mode !== "replay") setMode("replay");
    else if (first && trace !== first) setTrace(first);
    else replay.restart();
    document.getElementById("engine")?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  return (
    <div className="app">
      <header className="hero">
        <div className="hero-text">
          <h1>LLM Serving Engine</h1>
          <p className="lede">
            An inference engine for Qwen3-0.6B, built from scratch in PyTorch: continuous batching, a paged KV cache and
            prefix caching. Every scheduling decision is streamed to this page as it happens.
          </p>
          <div className="hero-actions">
            <button className="btn primary" onClick={watch}>Watch it run</button>
            <button className="btn" onClick={() => setMode("live")}>Try the live engine</button>
            <a href={REPO}>Code and write-ups</a>
          </div>
        </div>
        <ul className="results" aria-label="Headline results">
          <li><b>7.2 s → 29 ms</b><span>median time to first token at 6 requests/s with prefix caching, when requests share a system prompt</span></li>
          <li><b>3.2×</b><span>the throughput of Hugging Face's generate() on a laptop GPU, with the same KV memory</span></li>
          <li><b>23%</b><span>of vLLM's throughput on an NVIDIA L4 with the same KV memory</span></li>
        </ul>
      </header>

      <div className="toolbar" id="engine">
        <div className="tabs" role="tablist">
          <button role="tab" aria-selected={mode === "replay"} onClick={() => setMode("replay")}>Replay a recorded run</button>
          <button role="tab" aria-selected={mode === "live"} onClick={() => setMode("live")}>Live engine</button>
        </div>
      </div>

      {mode === "replay" ? <ReplayControls replay={replay} traces={traces} trace={trace} setTrace={setTrace} />
                         : <LiveControls server={server} setServer={setServer} live={live} onRequest={setMine} />}
      {mode === "replay" && info && <p className="hint" style={{ marginTop: -6, marginBottom: 12, color: "var(--text-secondary)" }}>{info.description}</p>}
      {mode === "replay" && replay.error && <p className="hint" style={{ color: "var(--critical)" }}>{replay.error}</p>}
      {mode === "replay" && (replay.moment ? <StoryCallout replay={replay} /> : <Caption replay={replay} />)}
      {mode === "live" && <YourRequest model={live.model} id={mine} version={live.version} />}

      <Panels model={model} version={version} theme={theme} highlight={mode === "live" ? mine : ""}
              storyFocus={mode === "replay" ? (replay.moment ?? replay.caption)?.id : undefined} />

      <div className="footer">
        Every panel is rebuilt from the engine's event stream: request arrivals, scheduler steps, KV block
        allocations, preemptions and prefix-cache hits. <a href={REPO}>Source on GitHub</a>.
      </div>
    </div>
  );
}

/** A one-line explanation of the key moment the replay just passed. Playback never stops for it.
 *  The slot keeps its height when empty, so the panels below don't jump as captions come and go. */
function Caption({ replay }: { replay: ReturnType<typeof useReplay> }) {
  const c = replay.caption;
  return (
    <div className={`caption${c ? " on" : ""}`} role="status" aria-live="polite">
      {c ? (
        <span key={`${c.t}-${c.title}`} className="caption-body"><b>{c.title}.</b> {c.text}</span>
      ) : (
        <span className="caption-idle">
          {replay.moments.length > 0 ? "Key moments are explained here as the replay plays. The green dots under the timeline jump to them." : ""}
        </span>
      )}
    </div>
  );
}

/** Pause mode: the key moment playback stopped at, with a button to keep going. */
function StoryCallout({ replay }: { replay: ReturnType<typeof useReplay> }) {
  const m = replay.moment!;
  const i = replay.moments.indexOf(m);
  return (
    <div className="story" role="status">
      <div className="story-step">Key moment {i + 1} of {replay.moments.length}</div>
      <h2>{m.title}</h2>
      <p>{m.text}</p>
      <div className="story-actions">
        <button className="btn primary" onClick={replay.proceed}>Continue</button>
        <button className="btn" onClick={() => { replay.setStory(false); replay.proceed(); }}>Play without stopping</button>
      </div>
    </div>
  );
}

function Panels({ model, version, theme, highlight, storyFocus }: {
  model: EngineModel; version: number; theme: ReturnType<typeof useTheme>; highlight: string; storyFocus?: string;
}) {
  const data = model.series(0.5, 60);
  // Hovering a request or a block links the two panels; a story moment points at its request.
  const [hover, setHover] = useState<Focus>(null);
  const focus: Focus = hover ?? (storyFocus ? { kind: "request", id: storyFocus } : null);
  return (
    <>
      <StatTiles model={model} />
      <div className="grid-2">
        <section className="card">
          <h2>Requests in the batch</h2>
          <p className="hint">Each row is a request. With continuous batching, requests join and leave at every step. Hover a row to see its memory blocks.</p>
          <RequestLanes model={model} theme={theme} version={version} highlight={highlight} focus={focus} onFocus={setHover} />
        </section>
        <div className="stack">
          <section className="card">
            <h2>KV cache blocks
              <Help text="KV cache: the model's memory of every token it has seen. Paging hands it out in blocks as each request grows, instead of reserving the maximum length up front." /></h2>
            <p className="hint">Each square is a {model.blockSize}-token block of memory. Hover one to see which requests share it.</p>
            <BlockMap model={model} theme={theme} version={version} focus={focus} onFocus={setHover} />
          </section>
          <section className="card">
            <h2>Engine log</h2>
            <p className="hint">What the scheduler just did, in plain English. Newest first.</p>
            <EngineLog model={model} version={version} mine={highlight} />
          </section>
        </div>
      </div>
      <div className="grid-3">
        <section className="card">
          <h2>Output tokens per second</h2>
          <p className="hint">Last 60 s</p>
          <ThroughputChart data={data} theme={theme} />
        </section>
        <section className="card">
          <h2>Running vs waiting requests</h2>
          <p className="hint">Last 60 s</p>
          <QueueChart data={data} theme={theme} />
        </section>
        <section className="card">
          <h2>KV cache blocks over time</h2>
          <p className="hint">Of {model.numBlocks || "—"} blocks</p>
          <KvChart data={data} total={model.numBlocks} theme={theme} />
        </section>
      </div>
    </>
  );
}

function ReplayControls({ replay, traces, trace, setTrace }: {
  replay: ReturnType<typeof useReplay>; traces: TraceInfo[]; trace: string; setTrace: (s: string) => void;
}) {
  return (
    <div className="controls">
      {traces.length > 0 && (
        <label>Recording
          <select value={trace} onChange={(e) => setTrace(e.target.value)}>
            {traces.map((t) => <option key={t.file} value={t.file}>{t.title}</option>)}
          </select>
        </label>
      )}
      <button className="btn primary"
              onClick={() => (replay.moment ? replay.proceed()
                : replay.time >= replay.duration ? replay.restart() : replay.setPlaying(!replay.playing))}
              disabled={!replay.duration}>
        {replay.playing ? "Pause" : replay.time >= replay.duration && replay.duration ? "Replay" : "Play"}
      </button>
      <label>Speed
        <select value={replay.speed} onChange={(e) => replay.setSpeed(Number(e.target.value))}>
          {[0.5, 1, 2, 4, 8].map((s) => <option key={s} value={s}>{s}×</option>)}
        </select>
      </label>
      <label><input type="checkbox" checked={replay.story} onChange={(e) => replay.setStory(e.target.checked)} /> Pause at key moments</label>
      <div className="scrub">
        <div className="scrub-track">
          <input type="range" min={0} max={replay.duration || 1} step={0.01} value={replay.time}
                 aria-label="Playback position"
                 onChange={(e) => { replay.setPlaying(false); replay.seek(Number(e.target.value)); }} />
          {replay.duration > 0 && (
            <div className="marks">
              {replay.moments.map((m) => (
                <button key={`${m.t}-${m.title}`} type="button" className="mark" title={m.title} aria-label={`Jump to: ${m.title}`}
                        style={{ left: `${(100 * m.t) / replay.duration}%` }} onClick={() => replay.jumpTo(m)} />
              ))}
            </div>
          )}
        </div>
        <span className="mono" style={{ color: "var(--text-secondary)", fontSize: 13 }}>
          {replay.time.toFixed(1)} / {replay.duration.toFixed(1)} s
        </span>
      </div>
      <label className="btn" style={{ cursor: "pointer" }}>
        Open trace…
        <input type="file" accept=".jsonl,.json,.txt" hidden
               onChange={(e) => e.target.files?.[0] && replay.loadFile(e.target.files[0])} />
      </label>
    </div>
  );
}

function LiveControls({ server, setServer, live, onRequest }: {
  server: string; setServer: (s: string) => void; live: ReturnType<typeof useLive>; onRequest: (id: string) => void;
}) {
  const [draft, setDraft] = useState(server);
  const load = useLoadGenerator(server);
  const [maxTokens, setMaxTokens] = useState(96);
  const [shared, setShared] = useState(true);
  load.opts.current = { maxTokens, sharedPrefix: shared };
  // Generated load stops when the connection drops. On a public server it also stops when the page
  // is hidden and after 3 minutes, so a forgotten tab can't keep the server busy (and paid for).
  const [stopped, setStopped] = useState("");
  const { rate, setRate } = load;
  useEffect(() => {
    if (rate <= 0) return;
    if (live.status !== "open") {
      setRate(0);
      return;
    }
    if (!SAME_ORIGIN) return;
    setStopped("");
    const stop = (why: string) => {
      setRate(0);
      setStopped(why);
    };
    const onVisibility = () => document.hidden && stop("stopped while the page was hidden");
    document.addEventListener("visibilitychange", onVisibility);
    const timer = window.setTimeout(() => stop("stopped after 3 minutes"), 3 * 60_000);
    return () => {
      document.removeEventListener("visibilitychange", onVisibility);
      clearTimeout(timer);
    };
  }, [rate, setRate, live.status]);
  const statusClass = live.status === "open" ? "ok" : live.status === "error" || live.status === "closed" ? "bad" : "";
  const statusText = {
    idle: "Not connected", connecting: "Connecting…", open: `Connected${live.servedModel ? ` · ${live.servedModel}` : ""}`,
    closed: "Disconnected", error: "Can't reach the server. Is `python -m server.api` running?",
  }[live.status];
  // A page served from the public internet can't open connections to localhost (browsers block
  // public sites from reaching the local network). Live mode needs the dashboard served locally.
  const hosted = !SAME_ORIGIN && !["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);
  const failed = live.status === "error" || live.status === "closed";
  return (
    <>
    {hosted && live.status !== "open" && (
      <div className="card notice">
        <h2>Watch the engine live</h2>
        <p>
          <a href={LIVE_DEMO}><b>Open the live demo</b></a>: the same dashboard, connected to the engine running on a cloud
          CPU. It sleeps while nobody is using it, so the first load can take up to a minute.
        </p>
        <p>
          Or run it on your own computer. Browsers don't let a website connect to programs on your machine, so run this
          dashboard locally too (Python 3.11 and Node 18+, about 4 GB):
        </p>
        <pre>{`git clone ${REPO}.git && cd llm-serving-engine
python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-0.6B', local_dir='models/qwen3-0.6b')"
python -m server.api                      # terminal 1
cd dashboard && npm install && npx vite   # terminal 2`}</pre>
        <p>Then open <a href="http://localhost:5173/?live">http://localhost:5173/?live</a>.</p>
      </div>
    )}
    <div className="controls" style={hosted && failed ? { opacity: 0.55 } : undefined}>
      <label>Server
        <input type="text" value={draft} onChange={(e) => setDraft(e.target.value)}
               onKeyDown={(e) => e.key === "Enter" && setServer(draft)} onBlur={() => setServer(draft)} />
      </label>
      <span className={`status-dot ${statusClass}`}>{statusText}</span>
      <button className="btn primary" onClick={() => load.burst(50)} disabled={live.status !== "open"}>Send 50 requests</button>
      <label>Arrival rate
        <input type="range" min={0} max={20} step={1} value={load.rate} onChange={(e) => load.setRate(Number(e.target.value))}
               disabled={live.status !== "open"} />
        <span className="mono" style={{ minWidth: 52 }}>{load.rate} req/s</span>
      </label>
      <label>Max tokens
        <input type="range" min={16} max={256} step={16} value={maxTokens} onChange={(e) => setMaxTokens(Number(e.target.value))} />
        <span className="mono" style={{ minWidth: 28 }}>{maxTokens}</span>
      </label>
      <label><input type="checkbox" checked={shared} onChange={(e) => setShared(e.target.checked)} /> Shared system prompt</label>
      <span className="mono" style={{ color: "var(--text-muted)", fontSize: 12 }}>
        {load.sent} sent{load.errors ? ` · ${load.errors} errors` : ""}{stopped && rate === 0 ? ` · load ${stopped}` : ""}
      </span>
    </div>
    <p className="hint" style={{ marginTop: -6, marginBottom: 12 }}>
      <b>Send 50 requests</b> is a one-time burst. The <b>arrival rate</b> adds new requests every second until you set
      it back to 0. Both run on the server, so a burst keeps going if you reload the page.
    </p>
    {SAME_ORIGIN && live.status === "closed" && live.closeReason === "idle" && (
      <p className="hint" style={{ marginTop: -6, marginBottom: 12, color: "var(--text-secondary)" }}>
        Disconnected after a couple of quiet minutes, so the server can shut down while nobody is using it. Reload the
        page to reconnect.
      </p>
    )}
    {live.status === "open" && (/CPU/.test(live.device) ? (
      // The live numbers on a CPU are far below the GPU benchmarks; say so where the numbers are.
      <div className="callout">
        <b>This copy runs on {live.device.replace("threads", "cores").replace("thread", "core")}</b>, so each request
        gets a few tokens per second and bursts queue up. On an NVIDIA L4 GPU the same engine serves{" "}
        <b>1,357 tokens/s</b> (<a href={`${REPO}#against-vllm-on-an-nvidia-gpu`}>benchmarks</a>).
        {SAME_ORIGIN && " Everyone with this page open shares this engine."}
      </div>
    ) : SAME_ORIGIN && live.device ? (
      <p className="hint" style={{ marginTop: -6, marginBottom: 12, color: "var(--text-secondary)" }}>
        Running on {live.device}. Everyone with this page open watches the same engine.
      </p>
    ) : null)}
    {live.status === "open" && <AskBox server={server} model={live.servedModel} connected onRequest={onRequest} />}
    </>
  );
}
