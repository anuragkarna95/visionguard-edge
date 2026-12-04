import React, { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion, useMotionValue, useTransform } from "framer-motion";
import {
  Activity,
  AlertOctagon,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Cpu,
  Database,
  Layers,
  Lock,
  Radio,
  Send,
  Settings,
  ShieldAlert,
  ShieldCheck,
  Sliders,
  Sparkles,
  Terminal,
  Unlock,
  X,
  Zap,
} from "lucide-react";

const TABS = [
  { id: "live", label: "Live Deck", icon: Activity },
  { id: "coverflow", label: "SKU Cover Flow", icon: Layers },
  { id: "audit", label: "Verification & Audit", icon: ShieldCheck },
  { id: "commander", label: "Commander (VG-DSL)", icon: Terminal },
  { id: "roi", label: "ROI & FAT Readiness", icon: Sparkles },
];

const BARREL_SPRING = { type: "spring", stiffness: 380, damping: 26, mass: 0.9 };

const barrelVariants = {
  enter: (dir) => ({
    rotateY: dir >= 0 ? 52 : -52,
    x: dir >= 0 ? 110 : -110,
    scale: 0.9,
    opacity: 0,
  }),
  center: {
    rotateY: 0,
    x: 0,
    scale: 1,
    opacity: 1,
  },
  exit: (dir) => ({
    rotateY: dir >= 0 ? -52 : 52,
    x: dir >= 0 ? -110 : 110,
    scale: 0.9,
    opacity: 0,
  }),
};

function SlideToApprove({ onApprove, disabled }) {
  const trackRef = useRef(null);
  const x = useMotionValue(0);
  const [maxDrag, setMaxDrag] = useState(240);
  const [unlocked, setUnlocked] = useState(false);

  useEffect(() => {
    if (trackRef.current) {
      setMaxDrag(Math.max(120, trackRef.current.offsetWidth - 58));
    }
  }, []);

  const labelOpacity = useTransform(x, [0, maxDrag * 0.6], [1, 0]);
  const fillWidth = useTransform(x, [0, maxDrag], ["0%", "100%"]);

  const handleDragEnd = () => {
    if (disabled || unlocked) return;
    if (x.get() >= maxDrag * 0.78) {
      setUnlocked(true);
      onApprove();
    }
  };

  return (
    <div
      ref={trackRef}
      className="relative h-14 rounded-full bg-black/50 border border-white/20 overflow-hidden select-none flex items-center px-1.5 shadow-inner"
    >
      <motion.div
        style={{ width: fillWidth }}
        className="absolute inset-y-0 left-0 bg-gradient-to-r from-emerald-500/40 via-sky-400/40 to-emerald-400/50 pointer-events-none"
      />
      <motion.span
        style={{ opacity: labelOpacity }}
        className="w-full text-center text-xs font-semibold uppercase tracking-[0.2em] text-white/75 pointer-events-none"
      >
        {unlocked ? "Approved · Executing..." : "Slide to Approve"}
      </motion.span>
      <motion.div
        drag={disabled || unlocked ? false : "x"}
        dragConstraints={{ left: 0, right: maxDrag }}
        dragElastic={0.08}
        dragSnapToOrigin={!unlocked}
        style={{ x }}
        onDragEnd={handleDragEnd}
        whileTap={{ scale: 0.94 }}
        transition={BARREL_SPRING}
        className="absolute left-1.5 w-11 h-11 rounded-full bg-gradient-to-br from-emerald-300 to-sky-400 text-slate-950 flex items-center justify-center shadow-lg cursor-grab active:cursor-grabbing"
      >
        <ChevronRight className="w-6 h-6 stroke-[2.5]" />
      </motion.div>
    </div>
  );
}

function CoverFlowCarousel({ items, mode }) {
  const [index, setIndex] = useState(0);
  const safeIndex = items.length ? Math.min(index, items.length - 1) : 0;

  const shift = (delta) => {
    if (!items.length) return;
    setIndex((prev) => Math.max(0, Math.min(items.length - 1, prev + delta)));
  };

  if (!items.length) {
    return (
      <div className="liquid-glass rounded-3xl p-12 text-center text-white/50 text-sm">
        No {mode === "skus" ? "calibrated SKUs" : "defect snapshots"} available yet.
      </div>
    );
  }

  return (
    <div className="space-y-5">
      <div className="relative h-[340px] w-full flex items-center justify-center overflow-hidden perspective-1200">
        <motion.div
          drag="x"
          dragConstraints={{ left: 0, right: 0 }}
          dragElastic={0.28}
          onDragEnd={(_, info) => {
            if (info.offset.x < -55) shift(1);
            else if (info.offset.x > 55) shift(-1);
          }}
          className="relative w-full h-full flex items-center justify-center cursor-grab active:cursor-grabbing"
        >
          {items.map((item, i) => {
            const offset = i - safeIndex;
            const abs = Math.abs(offset);
            if (abs > 3) return null;
            const rotateY = offset === 0 ? 0 : offset < 0 ? 48 : -48;
            const translateX = offset * 175;
            const translateZ = offset === 0 ? 70 : -110 - abs * 30;
            const scale = offset === 0 ? 1 : 0.78;
            const opacity = offset === 0 ? 1 : Math.max(0.28, 0.85 - abs * 0.22);

            return (
              <motion.div
                key={item.id || item.sku || i}
                onClick={() => setIndex(i)}
                animate={{
                  x: translateX,
                  z: translateZ,
                  rotateY,
                  scale,
                  opacity,
                }}
                transition={BARREL_SPRING}
                style={{ zIndex: 20 - abs, transformStyle: "preserve-3d" }}
                className="absolute w-[290px] sm:w-[340px] liquid-glass-strong rounded-3xl overflow-hidden cursor-pointer"
              >
                {mode === "defects" ? (
                  <>
                    <div className="relative aspect-[4/3] bg-black">
                      <img
                        src={item.image_url}
                        alt={`Defect ${item.id}`}
                        className="w-full h-full object-cover"
                        draggable={false}
                      />
                      <span
                        className={`absolute top-3 left-3 px-2.5 py-1 rounded-full text-[10px] font-bold uppercase tracking-wider ${
                          item.severity === "CRITICAL"
                            ? "bg-rose-500/90 text-white"
                            : "bg-amber-400/90 text-slate-950"
                        }`}
                      >
                        {item.severity} · {Number(item.anomaly_score).toFixed(3)}
                      </span>
                    </div>
                    <div className="p-4 space-y-1">
                      <div className="flex justify-between text-xs font-mono">
                        <span className="font-bold text-white">{item.sku}</span>
                        <span className="text-white/50">{String(item.timestamp || "").slice(11, 19)} UTC</span>
                      </div>
                      <p className="text-[11px] text-sky-300/90 line-clamp-2">
                        {item.vlm_root_cause || `VLM: ${item.vlm_status}`}
                      </p>
                    </div>
                  </>
                ) : (
                  <div className="p-6 h-[270px] flex flex-col justify-between bg-gradient-to-br from-sky-500/15 via-purple-500/10 to-rose-500/15">
                    <div className="flex items-center justify-between">
                      <span className="px-2.5 py-1 rounded-full text-[10px] font-mono bg-white/10 border border-white/15 text-sky-300">
                        SHARD #{item.sku_id ?? i}
                      </span>
                      <Database className="w-5 h-5 text-purple-300" />
                    </div>
                    <div>
                      <div className="text-xl font-bold tracking-tight text-white">{item.sku}</div>
                      <div className="text-xs text-white/60 font-mono mt-1">
                        {item.shard_vectors ?? 0} active vectors · {item.absorbed_vectors ?? 0} absorbed
                      </div>
                    </div>
                    <div className="text-[11px] text-white/45 font-mono">
                      Updated: {String(item.updated_at || "Live").replace("T", " ").slice(0, 19)}
                    </div>
                  </div>
                )}
              </motion.div>
            );
          })}
        </motion.div>
      </div>

      <div className="flex items-center justify-center gap-4">
        <button
          onClick={() => shift(-1)}
          disabled={safeIndex === 0}
          className="liquid-glass p-2.5 rounded-full disabled:opacity-30 hover:bg-white/15 transition"
        >
          <ChevronLeft className="w-5 h-5" />
        </button>
        <span className="text-xs font-mono text-white/70">
          {safeIndex + 1} / {items.length}
        </span>
        <button
          onClick={() => shift(1)}
          disabled={safeIndex >= items.length - 1}
          className="liquid-glass p-2.5 rounded-full disabled:opacity-30 hover:bg-white/15 transition"
        >
          <ChevronRight className="w-5 h-5" />
        </button>
      </div>
    </div>
  );
}

export default function App() {
  const [activeTab, setActiveTab] = useState("live");
  const [tabDir, setTabDir] = useState(1);
  const [wsConnected, setWsConnected] = useState(false);
  const [frame, setFrame] = useState(null);
  const [status, setStatus] = useState(null);
  const [security, setSecurity] = useState(null);
  const [defects, setDefects] = useState([]);
  const [coverMode, setCoverMode] = useState("defects");

  // Controls
  const [threshold, setThreshold] = useState(0.55);
  const [absorbBusy, setAbsorbBusy] = useState(false);
  const [plcToast, setPlcToast] = useState("");

  // Commander (VG-DSL) & DecisionCard modal
  const [dslInput, setDslInput] = useState("");
  const [consoleLog, setConsoleLog] = useState([
    {
      role: "system",
      text: "Hydrogen Control Plane ready. Try: INSPECT · GUARD THRESHOLD 0.60 · ABSORB default_sku 10 · VERIFY_CHAIN · LOCKDOWN",
    },
  ]);
  const [activeCard, setActiveCard] = useState(null);

  // Apple Music Mini-Player Sheet & LLM Settings Drawer
  const [sheetOpen, setSheetOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [llmForm, setLlmForm] = useState({
    base_url: "https://generativelanguage.googleapis.com/v1beta/openai",
    api_key: "",
    model: "gemini-2.5-flash",
  });
  const [llmSavedMsg, setLlmSavedMsg] = useState("");
  const [quoteForm, setQuoteForm] = useState({
    customer_name: "Acme Pharma Packaging Pvt Ltd",
    plant_location: "Noida Sector 63, NCR",
    line_speed_ppm: 75,
    current_scrap_pct: 1.5,
    unit_cost_inr: 18,
    station_price_inr: 450000,
  });
  const [quoteResult, setQuoteResult] = useState(null);
  const [quoteBusy, setQuoteBusy] = useState(false);

  const switchTab = (nextId) => {
    const curIdx = TABS.findIndex((t) => t.id === activeTab);
    const nextIdx = TABS.findIndex((t) => t.id === nextId);
    setTabDir(nextIdx >= curIdx ? 1 : -1);
    setActiveTab(nextId);
  };

  // WebSocket live stream
  useEffect(() => {
    let ws;
    let timer;
    const connect = () => {
      const proto = window.location.protocol === "https:" ? "wss" : "ws";
      ws = new WebSocket(`${proto}://${window.location.host}/ws/stream`);
      ws.onopen = () => setWsConnected(true);
      ws.onclose = () => {
        setWsConnected(false);
        timer = setTimeout(connect, 1500);
      };
      ws.onerror = () => ws.close();
      ws.onmessage = (evt) => {
        try {
          setFrame(JSON.parse(evt.data));
        } catch {}
      };
    };
    connect();
    return () => {
      clearTimeout(timer);
      if (ws) ws.close();
    };
  }, []);

  // Poll REST status, security, defects
  const refreshAll = async () => {
    try {
      const [stRes, secRes, defRes] = await Promise.all([
        fetch("/api/status"),
        fetch("/api/security/status"),
        fetch("/api/defects?limit=16"),
      ]);
      if (stRes.ok) {
        const st = await stRes.json();
        setStatus(st);
        if (st.thresholds?.anomaly_threshold != null) {
          setThreshold((prev) => (Math.abs(prev - st.thresholds.anomaly_threshold) > 0.001 ? st.thresholds.anomaly_threshold : prev));
        }
      }
      if (secRes.ok) setSecurity(await secRes.json());
      if (defRes.ok) {
        const d = await defRes.json();
        setDefects(d.defects || []);
      }
    } catch {}
  };

  useEffect(() => {
    refreshAll();
    const id = setInterval(refreshAll, 2500);
    return () => clearInterval(id);
  }, []);

  useEffect(() => {
    fetch("/api/config/llm")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d) setLlmForm((prev) => ({ ...prev, base_url: d.base_url || prev.base_url, model: d.model || prev.model }));
      })
      .catch(() => {});
  }, []);

  const handleThresholdCommit = async (val) => {
    await fetch("/api/config/threshold", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ anomaly_threshold: val }),
    });
    refreshAll();
  };

  const handlePlcTest = async () => {
    const res = await fetch("/api/plc/test", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    if (res.ok) {
      const d = await res.json();
      setPlcToast(`Coil ${d.plc_event.coil_address} pulsed in ${d.plc_event.latency_ms}ms`);
      setTimeout(() => setPlcToast(""), 3000);
    }
  };

  const handleAbsorb = async () => {
    setAbsorbBusy(true);
    try {
      const sku = status?.engine?.active_sku || "default_sku";
      const res = await fetch("/api/calibrate/absorb", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sku, count: 10, interval_ms: 50 }),
      });
      if (res.ok) {
        const d = await res.json();
        setPlcToast(`ContCore absorbed ${d.absorbed_frames} frames (${d.contcore.bank_size}/${d.contcore.max_vectors})`);
        setTimeout(() => setPlcToast(""), 3500);
        refreshAll();
      }
    } finally {
      setAbsorbBusy(false);
    }
  };

  const handleKillSwitch = async () => {
    const currentlyActive = Boolean(security?.kill_switch?.active);
    await fetch("/api/security/killswitch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ active: !currentlyActive, reason: "Liquid Glass Mini-Player toggle" }),
    });
    refreshAll();
  };

  const runDslCommand = async (cmd) => {
    const trimmed = (cmd || dslInput).trim();
    if (!trimmed) return;
    setDslInput("");
    setConsoleLog((prev) => [...prev, { role: "user", text: trimmed }]);

    const res = await fetch("/api/agent/command", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ command: trimmed, actor: "operator" }),
    });
    const data = await res.json();
    setConsoleLog((prev) => [
      ...prev,
      { role: "agent", text: data.message || JSON.stringify(data), meta: data.status },
    ]);
    if (data.decision_card) {
      setActiveCard(data.decision_card);
    }
    refreshAll();
  };

  const handleDecision = async (approved) => {
    if (!activeCard) return;
    const res = await fetch("/api/agent/approve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        thread_id: activeCard.thread_id,
        proposal_hash: activeCard.proposal_hash,
        approved,
        operator: "operator",
      }),
    });
    const data = await res.json();
    setConsoleLog((prev) => [
      ...prev,
      {
        role: "agent",
        text: `Decision ${data.status}${data.error ? `: ${data.error}` : ""}`,
        meta: data.status,
      },
    ]);
    setActiveCard(null);
    refreshAll();
  };

  const saveLlmConfig = async () => {
    const res = await fetch("/api/config/llm", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(llmForm),
    });
    if (res.ok) {
      setLlmSavedMsg("Saved live OpenAI-compatible endpoint.");
      setTimeout(() => setLlmSavedMsg(""), 2500);
      refreshAll();
    }
  };

  const generateClientQuote = async () => {
    setQuoteBusy(true);
    try {
      const res = await fetch("/api/commercial/generate-quote", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...quoteForm,
          line_speed_ppm: Number(quoteForm.line_speed_ppm),
          current_scrap_pct: Number(quoteForm.current_scrap_pct),
          unit_cost_inr: Number(quoteForm.unit_cost_inr),
          station_price_inr: Number(quoteForm.station_price_inr),
        }),
      });
      if (res.ok) {
        const data = await res.json();
        setQuoteResult(data);
        setPlcToast(`Client quote generated: ${data.roi.payback_months} mo payback!`);
        setTimeout(() => setPlcToast(""), 3500);
      }
    } finally {
      setQuoteBusy(false);
    }
  };

  const killActive = Boolean(security?.kill_switch?.active);
  const contcore = status?.engine?.contcore || { size: 0, max_vectors: 2048, utilization_pct: 0, skus: [] };
  const oee = status?.oee || { total: 0, pass_pct: 100, rejected: 0, avg_inference_ms: 0 };
  const liveScore = frame?.anomaly_score ?? 0;
  const isDefect = Boolean(frame?.is_defect);

  return (
    <div className="min-h-screen pb-28 text-white">
      {/* Top Liquid Glass Navigation Bar */}
      <header className="sticky top-0 z-30 backdrop-blur-2xl bg-[#05070d]/70 border-b border-white/10">
        <div className="max-w-7xl mx-auto px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-2xl bg-gradient-to-br from-sky-400 via-indigo-500 to-fuchsia-500 flex items-center justify-center font-black text-sm shadow-lg shadow-sky-500/20">
              VG
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight">VisionGuard Edge</h1>
                <span className="px-2 py-0.5 text-[10px] font-semibold rounded-full bg-white/10 border border-white/15 text-sky-300">
                  Liquid Glass · ContCore
                </span>
              </div>
              <p className="text-[11px] text-white/50 font-mono">
                {status?.engine?.runtime_backend || "initializing"} · {status?.camera?.active_mode || "--"}
              </p>
            </div>
          </div>

          {/* 3D Barrel Tab Switcher */}
          <nav className="flex items-center gap-1 p-1 rounded-2xl bg-white/[0.06] border border-white/10">
            {TABS.map((t) => {
              const Icon = t.icon;
              const active = activeTab === t.id;
              return (
                <button
                  key={t.id}
                  onClick={() => switchTab(t.id)}
                  className={`relative px-3 py-1.5 rounded-xl text-xs font-semibold flex items-center gap-1.5 transition ${
                    active ? "text-white" : "text-white/55 hover:text-white/85"
                  }`}
                >
                  {active && (
                    <motion.span
                      layoutId="activeTabPill"
                      transition={BARREL_SPRING}
                      className="absolute inset-0 rounded-xl bg-white/15 border border-white/20 shadow-[inset_0_1px_0_rgba(255,255,255,0.28)]"
                    />
                  )}
                  <Icon className="w-3.5 h-3.5 relative z-10" />
                  <span className="relative z-10 hidden sm:inline">{t.label}</span>
                </button>
              );
            })}
          </nav>

          <div className="flex items-center gap-2">
            <span
              className={`px-2.5 py-1 rounded-full text-[11px] font-mono flex items-center gap-1.5 border ${
                wsConnected
                  ? "bg-emerald-500/15 border-emerald-400/30 text-emerald-300"
                  : "bg-rose-500/15 border-rose-400/30 text-rose-300"
              }`}
            >
              <Radio className="w-3 h-3" />
              {wsConnected ? "LIVE" : "OFFLINE"}
            </span>
            <button
              onClick={() => setSettingsOpen(true)}
              className="liquid-glass p-2 rounded-xl hover:bg-white/15 transition"
              title="OpenAI-Compatible LLM Settings"
            >
              <Settings className="w-4 h-4 text-white/80" />
            </button>
          </div>
        </div>
      </header>

      {/* Main 3D Perspective Viewport */}
      <main className="max-w-7xl mx-auto px-4 pt-5 perspective-1200">
        {plcToast && (
          <motion.div
            initial={{ opacity: 0, y: -12 }}
            animate={{ opacity: 1, y: 0 }}
            className="mb-4 px-4 py-2.5 rounded-2xl liquid-glass-strong border-sky-400/30 text-xs font-mono text-sky-200 flex items-center justify-between"
          >
            <span>{plcToast}</span>
            <Sparkles className="w-4 h-4 text-sky-300" />
          </motion.div>
        )}

        <AnimatePresence mode="wait" custom={tabDir}>
          <motion.div
            key={activeTab}
            custom={tabDir}
            variants={barrelVariants}
            initial="enter"
            animate="center"
            exit="exit"
            transition={BARREL_SPRING}
            style={{ transformStyle: "preserve-3d" }}
          >
            {/* TAB 1: LIVE DECK */}
            {activeTab === "live" && (
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
                <section className="lg:col-span-8 liquid-glass rounded-3xl overflow-hidden flex flex-col">
                  <div className="px-5 py-3 border-b border-white/10 flex items-center justify-between">
                    <div className="flex items-center gap-2.5">
                      <span className="text-xs font-bold uppercase tracking-wider text-white/80">
                        Optical + Acoustic Inspection
                      </span>
                      <span className="px-2 py-0.5 text-[10px] font-mono rounded-full bg-sky-400/15 text-sky-300 border border-sky-400/30">
                        {frame?.sku || status?.engine?.active_sku || "default_sku"}
                      </span>
                    </div>
                    <div className="flex items-center gap-4 text-xs font-mono text-white/70">
                      <span>{Number(frame?.fps || 0).toFixed(1)} FPS</span>
                      <span>{Number(frame?.inference_ms || 0).toFixed(1)} ms</span>
                    </div>
                  </div>

                  <div className="relative aspect-[4/3] bg-black/80 flex items-center justify-center">
                    {frame?.frame_b64 ? (
                      <img
                        src={`data:image/jpeg;base64,${frame.frame_b64}`}
                        alt="Live Inspection"
                        className="w-full h-full object-contain"
                      />
                    ) : (
                      <span className="text-xs font-mono text-white/40">Connecting to /ws/stream...</span>
                    )}
                    <div
                      className={`absolute top-4 right-4 px-4 py-1.5 rounded-2xl font-black text-sm tracking-wider backdrop-blur-xl border ${
                        isDefect
                          ? "bg-rose-500/80 border-rose-200/50 text-white shadow-lg shadow-rose-500/30"
                          : "bg-emerald-400/85 border-emerald-100/60 text-slate-950 shadow-lg shadow-emerald-500/20"
                      }`}
                    >
                      {isDefect ? `FAIL · ${frame?.severity || "DEFECT"}` : "PASS"}
                    </div>
                  </div>

                  <div className="p-5 space-y-4">
                    <div className="space-y-1.5">
                      <div className="flex justify-between text-xs font-mono">
                        <span className="text-white/60">KALMAN FUSED ANOMALY SCORE</span>
                        <span className={isDefect ? "text-rose-300 font-bold" : "text-emerald-300 font-bold"}>
                          {Number(liveScore).toFixed(3)}
                        </span>
                      </div>
                      <div className="relative h-2.5 rounded-full bg-white/10 overflow-hidden">
                        <div
                          className={`h-full transition-all duration-150 ${
                            isDefect ? "bg-gradient-to-r from-amber-400 to-rose-500" : "bg-gradient-to-r from-sky-400 to-emerald-400"
                          }`}
                          style={{ width: `${Math.min(100, liveScore * 100)}%` }}
                        />
                        <div
                          className="absolute inset-y-0 w-0.5 bg-white"
                          style={{ left: `${threshold * 100}%` }}
                        />
                      </div>
                    </div>

                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-xs font-mono">
                      <div className="rounded-2xl bg-white/[0.05] border border-white/10 p-3">
                        <div className="text-[10px] text-white/50 uppercase">Causal Lag</div>
                        <div className="text-sm font-bold text-sky-300 mt-0.5">
                          {Number(frame?.causal?.best_lag_seconds || 0).toFixed(2)}s
                        </div>
                      </div>
                      <div className="rounded-2xl bg-white/[0.05] border border-white/10 p-3">
                        <div className="text-[10px] text-white/50 uppercase">RUL Forecast</div>
                        <div className="text-sm font-bold text-amber-300 mt-0.5">
                          {Number(frame?.economics?.rul_hours || 120).toFixed(1)} hr
                        </div>
                      </div>
                      <div className="rounded-2xl bg-white/[0.05] border border-white/10 p-3">
                        <div className="text-[10px] text-white/50 uppercase">Conformal FPR</div>
                        <div className="text-sm font-bold text-emerald-300 mt-0.5">
                          {(Number(frame?.conformal?.empirical_fpr || 0) * 100).toFixed(1)}%
                        </div>
                      </div>
                      <div className="rounded-2xl bg-white/[0.05] border border-white/10 p-3">
                        <div className="text-[10px] text-white/50 uppercase">RSI Champion</div>
                        <div className="text-sm font-bold text-purple-300 mt-0.5 truncate">
                          {frame?.rsi?.active_version || "v0_baseline"}
                        </div>
                      </div>
                    </div>
                  </div>
                </section>

                {/* Right Control Column */}
                <aside className="lg:col-span-4 space-y-4">
                  {/* ContCore O(1) Memory Bank */}
                  <div className="liquid-glass rounded-3xl p-5 space-y-3">
                    <div className="flex items-center justify-between">
                      <h2 className="text-xs font-bold uppercase tracking-wider text-sky-300 flex items-center gap-1.5">
                        <Database className="w-4 h-4" /> ContCore O(1) Bank
                      </h2>
                      <span className="text-xs font-mono text-white/70">
                        {contcore.size} / {contcore.max_vectors}
                      </span>
                    </div>
                    <div className="h-2 rounded-full bg-white/10 overflow-hidden">
                      <div
                        className="h-full bg-gradient-to-r from-sky-400 to-purple-400"
                        style={{ width: `${Math.min(100, contcore.utilization_pct || 0)}%` }}
                      />
                    </div>
                    <button
                      onClick={handleAbsorb}
                      disabled={absorbBusy}
                      className="w-full py-2.5 rounded-2xl text-xs font-bold bg-gradient-to-r from-sky-500/80 to-indigo-500/80 hover:from-sky-400 hover:to-indigo-400 border border-white/20 shadow-lg transition disabled:opacity-50"
                    >
                      {absorbBusy ? "Absorbing Live Frames..." : "Absorb 10 Normal Frames (Zero-Retrain)"}
                    </button>
                  </div>

                  {/* Sensitivity Slider */}
                  <div className="liquid-glass rounded-3xl p-5 space-y-3">
                    <div className="flex items-center justify-between">
                      <h2 className="text-xs font-bold uppercase tracking-wider text-white/80 flex items-center gap-1.5">
                        <Sliders className="w-4 h-4 text-sky-300" /> Sensitivity Threshold
                      </h2>
                      <span className="text-sm font-bold font-mono text-sky-300">{Number(threshold).toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min="0.15"
                      max="0.90"
                      step="0.01"
                      value={threshold}
                      onChange={(e) => setThreshold(parseFloat(e.target.value))}
                      onMouseUp={(e) => handleThresholdCommit(parseFloat(e.target.value))}
                      onTouchEnd={(e) => handleThresholdCommit(parseFloat(e.target.value))}
                      className="w-full cursor-pointer"
                    />
                  </div>

                  {/* Shift OEE & PLC */}
                  <div className="liquid-glass rounded-3xl p-5 space-y-3">
                    <div className="flex items-center justify-between">
                      <h2 className="text-xs font-bold uppercase tracking-wider text-white/80">Shift OEE & PLC</h2>
                      <span className="text-xs font-mono text-emerald-300">{Number(oee.pass_pct).toFixed(1)}% Yield</span>
                    </div>
                    <div className="grid grid-cols-2 gap-2 text-center font-mono">
                      <div className="rounded-2xl bg-white/[0.05] border border-white/10 p-2.5">
                        <div className="text-[10px] text-white/50">INSPECTED</div>
                        <div className="text-base font-black">{Number(oee.total).toLocaleString()}</div>
                      </div>
                      <div className="rounded-2xl bg-white/[0.05] border border-white/10 p-2.5">
                        <div className="text-[10px] text-white/50">REJECTED</div>
                        <div className="text-base font-black text-rose-300">{Number(oee.rejected).toLocaleString()}</div>
                      </div>
                    </div>
                    <button
                      onClick={handlePlcTest}
                      className="w-full py-2.5 rounded-2xl text-xs font-bold bg-rose-500/80 hover:bg-rose-500 border border-rose-300/30 flex items-center justify-center gap-1.5 transition"
                    >
                      <Zap className="w-4 h-4" /> Test PLC Rejector (Coil 0x01)
                    </button>
                  </div>
                </aside>
              </div>
            )}

            {/* TAB 2: SKU COVER FLOW (Classic iPod Touch 4th Gen 3D Carousel) */}
            {activeTab === "coverflow" && (
              <div className="space-y-5">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h2 className="text-lg font-bold tracking-tight">3D Kinetic Cover Flow</h2>
                    <p className="text-xs text-white/55">
                      Swipe or click cards with spring momentum across ContCore SKU shards and live defects.
                    </p>
                  </div>
                  <div className="flex p-1 rounded-2xl bg-white/[0.06] border border-white/10">
                    <button
                      onClick={() => setCoverMode("defects")}
                      className={`px-3.5 py-1.5 rounded-xl text-xs font-semibold transition ${
                        coverMode === "defects" ? "bg-white/15 text-white" : "text-white/55"
                      }`}
                    >
                      Defect Snapshots ({defects.length})
                    </button>
                    <button
                      onClick={() => setCoverMode("skus")}
                      className={`px-3.5 py-1.5 rounded-xl text-xs font-semibold transition ${
                        coverMode === "skus" ? "bg-white/15 text-white" : "text-white/55"
                      }`}
                    >
                      ContCore SKUs ({contcore.skus?.length || 0})
                    </button>
                  </div>
                </div>
                <CoverFlowCarousel items={coverMode === "defects" ? defects : contcore.skus || []} mode={coverMode} />
              </div>
            )}

            {/* TAB 3: VERIFICATION & AUDIT (Double-Hard 4-Control) */}
            {activeTab === "audit" && (
              <div className="space-y-5">
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                  <div className="liquid-glass rounded-3xl p-5 space-y-1.5">
                    <div className="text-[11px] uppercase text-white/50">1. Kill Switch (&lt;0.1ms)</div>
                    <div className={`text-xl font-black ${killActive ? "text-rose-400" : "text-emerald-300"}`}>
                      {killActive ? "LOCKDOWN ACTIVE" : "DISARMED"}
                    </div>
                    <button
                      onClick={handleKillSwitch}
                      className="mt-2 px-3 py-1.5 rounded-xl text-xs font-bold bg-white/10 hover:bg-white/20 border border-white/15"
                    >
                      {killActive ? "Release Lockdown" : "Engage Kill Switch"}
                    </button>
                  </div>

                  <div className="liquid-glass rounded-3xl p-5 space-y-1.5">
                    <div className="text-[11px] uppercase text-white/50">2. Invariant Verifier</div>
                    <div className="text-xl font-black text-sky-300 font-mono">
                      Δ {security?.invariants?.remaining_hourly_delta ?? 0.10} / hr left
                    </div>
                    <div className="text-[11px] text-white/50 font-mono">
                      Bounds [0.15, 0.90] · PLC ≥ 500ms
                    </div>
                  </div>

                  <div className="liquid-glass rounded-3xl p-5 space-y-1.5">
                    <div className="text-[11px] uppercase text-white/50">3. Hysteresis Monitor</div>
                    <div className="text-xl font-black text-amber-300 font-mono">
                      {security?.hysteresis?.current_streak ?? 0} / {security?.hysteresis?.consecutive_required ?? 3}
                    </div>
                    <div className="text-[11px] text-white/50 font-mono">3 consecutive breach windows</div>
                  </div>

                  <div className="liquid-glass rounded-3xl p-5 space-y-1.5">
                    <div className="text-[11px] uppercase text-white/50">4. SHA-256 Audit Chain</div>
                    <div
                      className={`text-xl font-black ${
                        security?.audit_chain?.valid ? "text-emerald-300" : "text-rose-400"
                      }`}
                    >
                      {security?.audit_chain?.valid ? "INTACT" : "TAMPERED"}
                    </div>
                    <div className="text-[11px] text-white/50 font-mono">
                      {security?.audit_chain?.entries ?? 0} chained entries
                    </div>
                  </div>
                </div>

                <div className="liquid-glass rounded-3xl p-5 space-y-3">
                  <div className="flex items-center justify-between">
                    <h3 className="text-xs font-bold uppercase tracking-wider text-white/80">
                      Hash-Chained Audit Ledger (data/agent_audit.jsonl)
                    </h3>
                    <button
                      onClick={() => runDslCommand("VERIFY_CHAIN")}
                      className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-sky-500/20 border border-sky-400/30 text-sky-200 hover:bg-sky-500/30"
                    >
                      Verify Chain Now
                    </button>
                  </div>
                  <div className="space-y-2 max-h-[360px] overflow-y-auto pr-1 font-mono text-xs">
                    {(security?.audit_tail || []).map((entry, idx) => (
                      <div
                        key={entry.entry_hash || idx}
                        className="rounded-2xl bg-black/35 border border-white/10 p-3 flex flex-wrap items-center justify-between gap-2"
                      >
                        <div>
                          <span className="text-sky-300 font-bold">{entry.action}</span>{" "}
                          <span className="text-white/50">by {entry.actor}</span>{" "}
                          <span className="px-2 py-0.5 rounded-full text-[10px] bg-white/10">{entry.status}</span>
                        </div>
                        <div className="text-[10px] text-white/40 truncate max-w-[260px]">
                          sha256: {String(entry.entry_hash || "").slice(0, 20)}...
                        </div>
                      </div>
                    ))}
                    {!(security?.audit_tail || []).length && (
                      <div className="text-center py-8 text-white/40">No audit entries logged yet.</div>
                    )}
                  </div>
                </div>
              </div>
            )}

            {/* TAB 4: COMMANDER (VG-DSL + OpenAI-Compatible LangGraph) */}
            {activeTab === "commander" && (
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
                <section className="lg:col-span-8 liquid-glass rounded-3xl p-5 flex flex-col h-[500px]">
                  <div className="flex flex-wrap items-center gap-2 pb-3 border-b border-white/10">
                    {[
                      "INSPECT",
                      "GUARD THRESHOLD 0.60",
                      "ABSORB default_sku 10",
                      "VERIFY_CHAIN",
                      "LOCKDOWN",
                      "LOCKDOWN RELEASE",
                    ].map((preset) => (
                      <button
                        key={preset}
                        onClick={() => runDslCommand(preset)}
                        className="px-2.5 py-1 rounded-xl text-[11px] font-mono bg-white/[0.08] hover:bg-white/15 border border-white/15 text-sky-200 transition"
                      >
                        {preset}
                      </button>
                    ))}
                  </div>

                  <div className="flex-1 overflow-y-auto py-4 space-y-3 font-mono text-xs">
                    {consoleLog.map((item, i) => (
                      <div
                        key={i}
                        className={`p-3 rounded-2xl max-w-[90%] ${
                          item.role === "user"
                            ? "ml-auto bg-sky-500/25 border border-sky-400/30 text-white"
                            : "bg-black/40 border border-white/10 text-white/85"
                        }`}
                      >
                        <div className="whitespace-pre-wrap">{item.text}</div>
                      </div>
                    ))}
                  </div>

                  <form
                    onSubmit={(e) => {
                      e.preventDefault();
                      runDslCommand();
                    }}
                    className="pt-3 border-t border-white/10 flex gap-2"
                  >
                    <input
                      value={dslInput}
                      onChange={(e) => setDslInput(e.target.value)}
                      placeholder="Enter VG-DSL (e.g. GUARD THRESHOLD 0.60) or ask Hydrogen..."
                      className="flex-1 rounded-2xl bg-black/45 border border-white/15 px-4 py-2.5 text-xs font-mono text-white focus:outline-none focus:border-sky-400"
                    />
                    <button
                      type="submit"
                      className="px-4 py-2.5 rounded-2xl bg-gradient-to-r from-sky-500 to-indigo-500 font-bold text-xs flex items-center gap-1.5"
                    >
                      <Send className="w-3.5 h-3.5" /> Run
                    </button>
                  </form>
                </section>

                <aside className="lg:col-span-4 liquid-glass rounded-3xl p-5 space-y-3">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-amber-300">
                    Pending Dual-Hash Approvals
                  </h3>
                  {(security?.pending_decisions || []).map((card) => (
                    <div
                      key={card.thread_id}
                      onClick={() => setActiveCard(card)}
                      className="rounded-2xl bg-amber-500/10 border border-amber-400/30 p-3.5 cursor-pointer hover:bg-amber-500/20 transition space-y-1"
                    >
                      <div className="flex justify-between text-xs font-bold">
                        <span>{card.action}</span>
                        <span className="text-amber-300">{card.risk_level}</span>
                      </div>
                      <p className="text-[11px] text-white/75">{card.summary}</p>
                      <div className="text-[10px] font-mono text-white/45 truncate">
                        hash: {card.proposal_hash}
                      </div>
                    </div>
                  ))}
                  {!(security?.pending_decisions || []).length && (
                    <p className="text-xs text-white/45">
                      No pending approvals. Run <code className="text-sky-300">GUARD THRESHOLD 0.60</code> to trigger a Dual-Hash DecisionCard.
                    </p>
                  )}
                </aside>
              </div>
            )}

            {/* TAB 5: ROI & FAT READINESS (Commercial Proposal Generator) */}
            {activeTab === "roi" && (
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
                <section className="lg:col-span-7 liquid-glass rounded-3xl p-6 space-y-4">
                  <div>
                    <span className="px-2.5 py-0.5 rounded-full text-[10px] font-bold uppercase bg-emerald-400/20 text-emerald-300 border border-emerald-400/30">
                      Delhi NCR · Model VG-OCR-01
                    </span>
                    <h2 className="text-lg font-bold mt-2">Generate ₹4.5L Client Quote (Print-to-PDF)</h2>
                    <p className="text-xs text-white/60">
                      Create a tailored commercial quotation + ROI payback sheet live during a plant walkthrough.
                    </p>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
                    <div>
                      <label className="text-white/60 block mb-1">Customer Name</label>
                      <input
                        value={quoteForm.customer_name}
                        onChange={(e) => setQuoteForm({ ...quoteForm, customer_name: e.target.value })}
                        className="w-full rounded-2xl bg-black/45 border border-white/15 px-3 py-2 font-mono"
                      />
                    </div>
                    <div>
                      <label className="text-white/60 block mb-1">Plant Location</label>
                      <input
                        value={quoteForm.plant_location}
                        onChange={(e) => setQuoteForm({ ...quoteForm, plant_location: e.target.value })}
                        className="w-full rounded-2xl bg-black/45 border border-white/15 px-3 py-2 font-mono"
                      />
                    </div>
                    <div>
                      <label className="text-white/60 block mb-1">Line Speed (PPM)</label>
                      <input
                        type="number"
                        value={quoteForm.line_speed_ppm}
                        onChange={(e) => setQuoteForm({ ...quoteForm, line_speed_ppm: e.target.value })}
                        className="w-full rounded-2xl bg-black/45 border border-white/15 px-3 py-2 font-mono"
                      />
                    </div>
                    <div>
                      <label className="text-white/60 block mb-1">Current Scrap / Defect Rate (%)</label>
                      <input
                        type="number"
                        step="0.1"
                        value={quoteForm.current_scrap_pct}
                        onChange={(e) => setQuoteForm({ ...quoteForm, current_scrap_pct: e.target.value })}
                        className="w-full rounded-2xl bg-black/45 border border-white/15 px-3 py-2 font-mono"
                      />
                    </div>
                    <div>
                      <label className="text-white/60 block mb-1">Unit Pack Cost (₹)</label>
                      <input
                        type="number"
                        value={quoteForm.unit_cost_inr}
                        onChange={(e) => setQuoteForm({ ...quoteForm, unit_cost_inr: e.target.value })}
                        className="w-full rounded-2xl bg-black/45 border border-white/15 px-3 py-2 font-mono"
                      />
                    </div>
                    <div>
                      <label className="text-white/60 block mb-1">Station Price (₹ Ex-GST)</label>
                      <input
                        type="number"
                        value={quoteForm.station_price_inr}
                        onChange={(e) => setQuoteForm({ ...quoteForm, station_price_inr: e.target.value })}
                        className="w-full rounded-2xl bg-black/45 border border-white/15 px-3 py-2 font-mono"
                      />
                    </div>
                  </div>

                  <button
                    onClick={generateClientQuote}
                    disabled={quoteBusy}
                    className="w-full py-3 rounded-2xl font-bold text-xs uppercase tracking-wider bg-gradient-to-r from-emerald-500 to-sky-500 hover:from-emerald-400 hover:to-sky-400 text-slate-950 shadow-lg transition disabled:opacity-50"
                  >
                    {quoteBusy ? "Generating Proposal..." : "Generate ₹4.5L Client Quote"}
                  </button>

                  {quoteResult && (
                    <div className="rounded-2xl bg-emerald-500/10 border border-emerald-400/30 p-4 space-y-2 text-xs font-mono">
                      <div className="flex items-center justify-between">
                        <span className="text-emerald-300 font-bold">Quote Ready · {quoteResult.roi.payback_months} mo Payback</span>
                        <a
                          href={quoteResult.quote_url}
                          target="_blank"
                          rel="noreferrer"
                          className="px-3 py-1 rounded-xl bg-emerald-400 text-slate-950 font-bold hover:bg-emerald-300"
                        >
                          Open Print-to-PDF Quote ↗
                        </a>
                      </div>
                      <div className="text-white/75">
                        Monthly Savings: ₹{Number(quoteResult.roi.monthly_savings_inr).toLocaleString()} · Grand Total (incl. GST): ₹{Number(quoteResult.pricing.grand_total_inr).toLocaleString()}
                      </div>
                    </div>
                  )}
                </section>

                <aside className="lg:col-span-5 liquid-glass rounded-3xl p-6 space-y-4">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-sky-300">
                    PO &amp; FAT Delivery Readiness
                  </h3>
                  <div className="space-y-2.5 text-xs font-mono">
                    {[
                      ["Default Mode", "OPERATION_MODE=SHADOW (Zero Line Risk)"],
                      ["Double-Hard Controls", "KillSwitch + InvariantVerifier + SHA-256 Audit"],
                      ["Automated FAT Gate", "FAT-01 through FAT-07 (100% PASS)"],
                      ["Payment Milestones", "30% PO · 40% FAT/Dispatch · 30% SAT/48-Hr Shadow"],
                      ["Optional AMC", "₹45,000 / year (10% of CapEx)"],
                    ].map(([k, v]) => (
                      <div key={k} className="rounded-2xl bg-black/35 border border-white/10 p-3">
                        <div className="text-[10px] text-white/45 uppercase">{k}</div>
                        <div className="text-white/90 mt-0.5">{v}</div>
                      </div>
                    ))}
                  </div>
                </aside>
              </div>
            )}
          </motion.div>
        </AnimatePresence>
      </main>

      {/* Apple Music Floating Mini-Player Bar */}
      <div className="fixed bottom-4 inset-x-4 z-40 flex justify-center pointer-events-none">
        <motion.div
          layout
          transition={BARREL_SPRING}
          className="pointer-events-auto w-full max-w-3xl liquid-glass-strong rounded-3xl px-4 py-3 flex items-center justify-between gap-3"
        >
          <button onClick={() => setSheetOpen((v) => !v)} className="flex items-center gap-3 text-left min-w-0">
            <div
              className={`w-10 h-10 rounded-2xl flex items-center justify-center shrink-0 ${
                isDefect ? "bg-rose-500/30 border border-rose-400/40" : "bg-emerald-500/25 border border-emerald-400/40"
              }`}
            >
              <span
                className={`w-3 h-3 rounded-full animate-pulse ${
                  isDefect ? "bg-rose-400" : "bg-emerald-400"
                }`}
              />
            </div>
            <div className="min-w-0">
              <div className="text-xs font-bold truncate">
                {frame?.sku || status?.engine?.active_sku || "default_sku"}{" "}
                <span className="text-white/50 font-mono font-normal">
                  · {Number(frame?.fps || 0).toFixed(1)} FPS
                </span>
              </div>
              <div className="text-[11px] font-mono text-white/60 truncate">
                {isDefect ? "DEFECT DETECTED" : "PASSING"} · Score {Number(liveScore).toFixed(3)} · Yield{" "}
                {Number(oee.pass_pct).toFixed(1)}%
              </div>
            </div>
          </button>

          <div className="flex items-center gap-2 shrink-0">
            <button
              onClick={handleKillSwitch}
              className={`px-3 py-1.5 rounded-2xl text-xs font-bold flex items-center gap-1.5 border transition ${
                killActive
                  ? "bg-rose-600 border-rose-300/60 text-white"
                  : "bg-white/10 hover:bg-white/15 border-white/15 text-white/85"
              }`}
            >
              {killActive ? <Lock className="w-3.5 h-3.5" /> : <Unlock className="w-3.5 h-3.5" />}
              <span className="hidden sm:inline">{killActive ? "LOCKED" : "Kill Switch"}</span>
            </button>
            <button
              onClick={() => setSheetOpen((v) => !v)}
              className="p-2 rounded-2xl bg-white/10 hover:bg-white/20 transition"
              title="Expand Now-Inspecting Sheet"
            >
              <ChevronUp className={`w-4 h-4 transition-transform ${sheetOpen ? "rotate-180" : ""}`} />
            </button>
          </div>
        </motion.div>
      </div>

      {/* Expandable Now-Inspecting Sheet */}
      <AnimatePresence>
        {sheetOpen && (
          <motion.div
            initial={{ opacity: 0, y: 120 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 120 }}
            transition={BARREL_SPRING}
            className="fixed bottom-24 inset-x-4 z-40 flex justify-center"
          >
            <div className="w-full max-w-3xl liquid-glass-strong rounded-3xl p-5 space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-xs font-bold uppercase tracking-wider text-sky-300">
                  Now Inspecting · Live Telemetry Sheet
                </span>
                <button onClick={() => setSheetOpen(false)} className="p-1 rounded-xl hover:bg-white/10">
                  <X className="w-4 h-4" />
                </button>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono">
                <div className="rounded-2xl bg-black/35 p-3 border border-white/10">
                  <div className="text-[10px] text-white/45">RUNTIME</div>
                  <div className="font-bold text-white mt-0.5">{status?.engine?.runtime_backend || "--"}</div>
                </div>
                <div className="rounded-2xl bg-black/35 p-3 border border-white/10">
                  <div className="text-[10px] text-white/45">CONTCORE BANK</div>
                  <div className="font-bold text-sky-300 mt-0.5">{contcore.size}/{contcore.max_vectors}</div>
                </div>
                <div className="rounded-2xl bg-black/35 p-3 border border-white/10">
                  <div className="text-[10px] text-white/45">VALUE SAVED</div>
                  <div className="font-bold text-emerald-300 mt-0.5">
                    ${Number(frame?.economics?.dollars_saved_per_hr || 0).toLocaleString()}/hr
                  </div>
                </div>
                <div className="rounded-2xl bg-black/35 p-3 border border-white/10">
                  <div className="text-[10px] text-white/45">LLM ENDPOINT</div>
                  <div className="font-bold text-purple-300 mt-0.5 truncate">{status?.security?.llm?.model || "--"}</div>
                </div>
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Tactile DecisionCard Modal with Slide-to-Approve */}
      <AnimatePresence>
        {activeCard && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 z-50 bg-black/70 backdrop-blur-md flex items-center justify-center p-4"
          >
            <motion.div
              initial={{ scale: 0.86, rotateX: 16, opacity: 0 }}
              animate={{ scale: 1, rotateX: 0, opacity: 1 }}
              exit={{ scale: 0.9, opacity: 0 }}
              transition={BARREL_SPRING}
              className="w-full max-w-md liquid-glass-strong rounded-3xl p-6 space-y-4"
            >
              <div className="flex items-start justify-between">
                <div>
                  <span className="px-2.5 py-0.5 rounded-full text-[10px] font-bold uppercase bg-amber-400/20 text-amber-300 border border-amber-400/30">
                    RISK: {activeCard.risk_level}
                  </span>
                  <h3 className="text-lg font-bold mt-2">{activeCard.action}</h3>
                  <p className="text-xs text-white/70">{activeCard.summary}</p>
                </div>
                <button onClick={() => setActiveCard(null)} className="p-1.5 rounded-xl hover:bg-white/10">
                  <X className="w-4 h-4" />
                </button>
              </div>

              <div className="rounded-2xl bg-black/45 border border-white/10 p-3.5 font-mono text-[11px] space-y-1.5">
                <div className="text-white/50">PROPOSED DIFF</div>
                <pre className="text-sky-200 overflow-x-auto">{JSON.stringify(activeCard.diff, null, 2)}</pre>
                <div className="pt-1 border-t border-white/10 text-[10px] text-white/45 break-all">
                  proposal_hash: {activeCard.proposal_hash}
                </div>
              </div>

              <SlideToApprove onApprove={() => handleDecision(true)} disabled={killActive} />

              <button
                onClick={() => handleDecision(false)}
                className="w-full py-2.5 rounded-2xl text-xs font-semibold bg-white/10 hover:bg-rose-500/30 border border-white/15 transition"
              >
                Deny Proposal
              </button>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* OpenAI-Compatible LLM Settings Drawer */}
      <AnimatePresence>
        {settingsOpen && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex justify-end"
          >
            <motion.div
              initial={{ x: 380 }}
              animate={{ x: 0 }}
              exit={{ x: 380 }}
              transition={BARREL_SPRING}
              className="w-full max-w-md h-full liquid-glass-strong border-l border-white/15 p-6 flex flex-col justify-between"
            >
              <div className="space-y-4">
                <div className="flex items-center justify-between">
                  <h3 className="text-base font-bold flex items-center gap-2">
                    <Cpu className="w-4 h-4 text-sky-300" /> OpenAI-Compatible LLM Settings
                  </h3>
                  <button onClick={() => setSettingsOpen(false)} className="p-1.5 rounded-xl hover:bg-white/10">
                    <X className="w-4 h-4" />
                  </button>
                </div>

                <div className="flex flex-wrap gap-1.5">
                  {[
                    { name: "Gemini", url: "https://generativelanguage.googleapis.com/v1beta/openai", model: "gemini-2.5-flash" },
                    { name: "Ollama Gemma 4", url: "http://localhost:11434/v1", model: "gemma4:e4b" },
                    { name: "OpenRouter", url: "https://openrouter.ai/api/v1", model: "google/gemini-2.5-flash" },
                    { name: "OpenAI", url: "https://api.openai.com/v1", model: "gpt-4o-mini" },
                  ].map((p) => (
                    <button
                      key={p.name}
                      onClick={() => setLlmForm((prev) => ({ ...prev, base_url: p.url, model: p.model }))}
                      className="px-2.5 py-1 rounded-xl text-[11px] bg-white/10 hover:bg-white/20 border border-white/15"
                    >
                      {p.name}
                    </button>
                  ))}
                </div>

                <div className="space-y-3 text-xs">
                  <div>
                    <label className="text-white/60 block mb-1">Base URL</label>
                    <input
                      value={llmForm.base_url}
                      onChange={(e) => setLlmForm({ ...llmForm, base_url: e.target.value })}
                      className="w-full rounded-2xl bg-black/45 border border-white/15 px-3 py-2 font-mono"
                    />
                  </div>
                  <div>
                    <label className="text-white/60 block mb-1">API Key</label>
                    <input
                      type="password"
                      value={llmForm.api_key}
                      onChange={(e) => setLlmForm({ ...llmForm, api_key: e.target.value })}
                      placeholder="Enter API key (or 'ollama' for local)"
                      className="w-full rounded-2xl bg-black/45 border border-white/15 px-3 py-2 font-mono"
                    />
                  </div>
                  <div>
                    <label className="text-white/60 block mb-1">Model</label>
                    <input
                      value={llmForm.model}
                      onChange={(e) => setLlmForm({ ...llmForm, model: e.target.value })}
                      className="w-full rounded-2xl bg-black/45 border border-white/15 px-3 py-2 font-mono"
                    />
                  </div>
                </div>

                {llmSavedMsg && <p className="text-xs text-emerald-300 font-mono">{llmSavedMsg}</p>}
              </div>

              <button
                onClick={saveLlmConfig}
                className="w-full py-3 rounded-2xl bg-gradient-to-r from-sky-500 to-indigo-500 font-bold text-xs"
              >
                Save & Apply Live
              </button>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
