import { useState, useEffect, useRef, useCallback } from "react";

// ─── Pure math utilities (no libraries — so you see EXACTLY what happens) ───

function computeMean(arr) {
  return arr.reduce((s, v) => s + v, 0) / arr.length;
}

function computeSlope(xs, ys) {
  const mx = computeMean(xs), my = computeMean(ys);
  const num = xs.reduce((s, x, i) => s + (x - mx) * (ys[i] - my), 0);
  const den = xs.reduce((s, x) => s + (x - mx) ** 2, 0);
  return den === 0 ? 0 : num / den;
}

function computeIntercept(xs, ys, slope) {
  return computeMean(ys) - slope * computeMean(xs);
}

function predict(x, slope, intercept) {
  return slope * x + intercept;
}

function computeMSE(xs, ys, slope, intercept) {
  return xs.reduce((s, x, i) => s + (ys[i] - predict(x, slope, intercept)) ** 2, 0) / xs.length;
}

function computeR2(xs, ys, slope, intercept) {
  const my = computeMean(ys);
  const sst = ys.reduce((s, y) => s + (y - my) ** 2, 0);
  const sse = xs.reduce((s, x, i) => s + (ys[i] - predict(x, slope, intercept)) ** 2, 0);
  return sst === 0 ? 1 : 1 - sse / sst;
}

// ─── Gradient Descent step-by-step ───

function gradientDescentStep(xs, ys, w, b, lr) {
  const n = xs.length;
  let dw = 0, db = 0;
  for (let i = 0; i < n; i++) {
    const err = (w * xs[i] + b) - ys[i];
    dw += err * xs[i];
    db += err;
  }
  return { w: w - (lr * 2 / n) * dw, b: b - (lr * 2 / n) * db };
}

// ─── Preset datasets ───

const DATASETS = {
  "House Prices": {
    label: "Size (100 sqft)",
    ylabel: "Price ($10k)",
    points: [[5,10],[6,12],[7,13],[8,16],[9,18],[10,20],[11,22],[12,23],[13,26],[14,27],[15,30],[16,32],[17,33],[18,35],[20,38]],
  },
  "Study vs Score": {
    label: "Study Hours",
    ylabel: "Exam Score",
    points: [[1,40],[2,45],[3,52],[4,58],[5,61],[6,67],[7,72],[8,75],[9,80],[10,85],[11,88],[12,92],[13,94],[14,96],[15,97]],
  },
  "Ad Spend vs Revenue": {
    label: "Ad Spend ($k)",
    ylabel: "Revenue ($k)",
    points: [[1,5],[2,8],[3,10],[4,15],[5,17],[6,20],[7,23],[8,26],[9,28],[10,31],[11,35],[12,37],[13,40],[14,42],[16,47]],
  },
};

const PHASES = ["data", "preprocessing", "training", "model", "inference"];
const PHASE_LABELS = ["① Data", "② Preprocess", "③ Train", "④ Model", "⑤ Inference"];

const lerp = (a, b, t) => a + (b - a) * t;
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

export default function LinearRegressionPOC() {
  const [dataset, setDataset] = useState("House Prices");
  const [phase, setPhase] = useState("data");
  const [points, setPoints] = useState(DATASETS["House Prices"].points);
  const [slope, setSlope] = useState(0);
  const [intercept, setIntercept] = useState(0);
  const [trained, setTrained] = useState(false);
  const [gdSteps, setGdSteps] = useState([]);
  const [gdIndex, setGdIndex] = useState(0);
  const [inferX, setInferX] = useState("");
  const [inferResult, setInferResult] = useState(null);
  const [showResiduals, setShowResiduals] = useState(false);
  const [animating, setAnimating] = useState(false);
  const canvasRef = useRef(null);
  const animRef = useRef(null);

  const ds = DATASETS[dataset];
  const xs = points.map(p => p[0]);
  const ys = points.map(p => p[1]);

  // Normalization params
  const xMin = Math.min(...xs), xMax = Math.max(...xs);
  const yMin = Math.min(...ys), yMax = Math.max(...ys);
  const xRange = xMax - xMin || 1;
  const yRange = yMax - yMin || 1;

  // Canvas mapping
  const PAD = { l: 50, r: 20, t: 20, b: 40 };
  const CW = 520, CH = 300;
  const plotW = CW - PAD.l - PAD.r;
  const plotH = CH - PAD.t - PAD.b;

  function toCanvas(x, y) {
    const cx = PAD.l + ((x - xMin) / xRange) * plotW;
    const cy = PAD.t + plotH - ((y - yMin) / yRange) * plotH;
    return [cx, cy];
  }

  // ─── Run gradient descent precomputation ───
  function buildGDSteps() {
    const steps = [];
    let w = 0, b = computeMean(ys);
    const lr = 0.001;
    for (let i = 0; i < 300; i++) {
      const mse = computeMSE(xs, ys, w, b);
      steps.push({ w, b, mse, epoch: i });
      const next = gradientDescentStep(xs, ys, w, b, lr);
      w = next.w; b = next.b;
    }
    return steps;
  }

  function startTraining() {
    const steps = buildGDSteps();
    setGdSteps(steps);
    setGdIndex(0);
    setAnimating(true);
    setSlope(0);
    setIntercept(computeMean(ys));
    setTrained(false);
  }

  // Animate gradient descent
  useEffect(() => {
    if (!animating || gdSteps.length === 0) return;
    const target = gdSteps.length - 1;
    let start = null;
    const duration = 2400;

    function frame(ts) {
      if (!start) start = ts;
      const t = clamp((ts - start) / duration, 0, 1);
      const idx = Math.floor(t * target);
      const step = gdSteps[idx];
      setSlope(step.w);
      setIntercept(step.b);
      setGdIndex(idx);

      if (t < 1) {
        animRef.current = requestAnimationFrame(frame);
      } else {
        const final = gdSteps[target];
        setSlope(final.w);
        setIntercept(final.b);
        setGdIndex(target);
        setAnimating(false);
        setTrained(true);
      }
    }
    animRef.current = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(animRef.current);
  }, [animating, gdSteps]);

  // Switch dataset
  useEffect(() => {
    setPoints(DATASETS[dataset].points);
    setSlope(0); setIntercept(0);
    setTrained(false); setGdSteps([]); setGdIndex(0);
    setInferResult(null);
  }, [dataset]);

  // Draw canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, CW, CH);

    // Background grid
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 5; i++) {
      const gx = PAD.l + (i / 5) * plotW;
      const gy = PAD.t + (i / 5) * plotH;
      ctx.beginPath(); ctx.moveTo(gx, PAD.t); ctx.lineTo(gx, PAD.t + plotH); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(PAD.l, gy); ctx.lineTo(PAD.l + plotW, gy); ctx.stroke();
    }

    // Axes
    ctx.strokeStyle = "#475569"; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(PAD.l, PAD.t); ctx.lineTo(PAD.l, PAD.t + plotH); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(PAD.l, PAD.t + plotH); ctx.lineTo(PAD.l + plotW, PAD.t + plotH); ctx.stroke();

    // Axis labels
    ctx.fillStyle = "#64748b"; ctx.font = "10px 'DM Mono', monospace"; ctx.textAlign = "center";
    for (let i = 0; i <= 4; i++) {
      const v = xMin + (i / 4) * xRange;
      const [cx] = toCanvas(v, yMin);
      ctx.fillText(v.toFixed(0), cx, PAD.t + plotH + 16);
    }
    ctx.textAlign = "right";
    for (let i = 0; i <= 4; i++) {
      const v = yMin + (i / 4) * yRange;
      const [, cy] = toCanvas(xMin, v);
      ctx.fillText(v.toFixed(0), PAD.l - 6, cy + 4);
    }

    // Residuals
    if (showResiduals && (slope !== 0 || intercept !== 0)) {
      xs.forEach((x, i) => {
        const yPred = predict(x, slope, intercept);
        const [cx, cy] = toCanvas(x, ys[i]);
        const [, py] = toCanvas(x, yPred);
        ctx.strokeStyle = ys[i] > yPred ? "#34d399" : "#f87171";
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 2]);
        ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx, py); ctx.stroke();
        ctx.setLineDash([]);
      });
    }

    // Regression line
    if (slope !== 0 || intercept !== 0) {
      const y0 = predict(xMin, slope, intercept);
      const y1 = predict(xMax, slope, intercept);
      const [cx0, cy0] = toCanvas(xMin, y0);
      const [cx1, cy1] = toCanvas(xMax, y1);
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 2.5;
      ctx.shadowColor = "#f59e0b44";
      ctx.shadowBlur = 8;
      ctx.beginPath(); ctx.moveTo(cx0, cy0); ctx.lineTo(cx1, cy1); ctx.stroke();
      ctx.shadowBlur = 0;
    }

    // Data points
    xs.forEach((x, i) => {
      const [cx, cy] = toCanvas(x, ys[i]);
      ctx.fillStyle = "#38bdf8";
      ctx.shadowColor = "#38bdf844";
      ctx.shadowBlur = 6;
      ctx.beginPath(); ctx.arc(cx, cy, 5, 0, Math.PI * 2); ctx.fill();
      ctx.shadowBlur = 0;
      ctx.strokeStyle = "#0ea5e9"; ctx.lineWidth = 1.5;
      ctx.stroke();
    });

    // Inference point
    if (inferResult !== null) {
      const xVal = parseFloat(inferX);
      const [cx, cy] = toCanvas(xVal, inferResult);
      ctx.fillStyle = "#a78bfa";
      ctx.shadowColor = "#a78bfa88";
      ctx.shadowBlur = 12;
      ctx.beginPath(); ctx.arc(cx, cy, 8, 0, Math.PI * 2); ctx.fill();
      ctx.shadowBlur = 0;
      ctx.strokeStyle = "#7c3aed"; ctx.lineWidth = 2;
      ctx.stroke();
    }
  }, [points, slope, intercept, showResiduals, inferResult, inferX, dataset]);

  const mse = trained ? computeMSE(xs, ys, slope, intercept) : null;
  const r2 = trained ? computeR2(xs, ys, slope, intercept) : null;
  const currentStep = gdSteps[gdIndex];

  function handleInfer() {
    const x = parseFloat(inferX);
    if (isNaN(x)) return;
    setInferResult(predict(x, slope, intercept));
  }

  const phaseIdx = PHASES.indexOf(phase);

  return (
    <div style={{ fontFamily: "'DM Sans', sans-serif", background: "#020c1b", minHeight: "100vh", color: "#e2e8f0", padding: "24px 16px" }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Mono:wght@400;500&family=Syne:wght@700;800&display=swap');
        * { box-sizing: border-box; }
        .btn { cursor: pointer; border: none; border-radius: 8px; font-family: inherit; font-weight: 500; transition: all 0.15s; }
        .btn:hover { transform: translateY(-1px); }
        .btn:active { transform: translateY(0); }
        .chip { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 11px; font-weight: 500; font-family: 'DM Mono', monospace; }
        .phase-tab { cursor: pointer; padding: 8px 14px; border-radius: 8px; font-size: 13px; font-weight: 500; transition: all 0.2s; border: 1px solid transparent; }
        .phase-tab:hover { background: #1e293b; }
        .panel { background: #0f172a; border: 1px solid #1e293b; border-radius: 12px; padding: 18px; }
        canvas { border-radius: 8px; background: #0a1628; display: block; }
        .metric-card { background: #0a1628; border: 1px solid #1e293b; border-radius: 10px; padding: 12px 16px; }
        .code-block { background: #010a18; border: 1px solid #1e293b; border-radius: 8px; padding: 14px; font-family: 'DM Mono', monospace; font-size: 12px; line-height: 1.7; overflow-x: auto; }
        input[type=range] { accent-color: #f59e0b; width: 100%; }
        .progress-bar { height: 4px; background: #1e293b; border-radius: 2px; overflow: hidden; }
        .progress-fill { height: 100%; background: linear-gradient(90deg, #3b82f6, #f59e0b); border-radius: 2px; transition: width 0.1s; }
      `}</style>

      {/* Header */}
      <div style={{ maxWidth: 900, margin: "0 auto" }}>
        <div style={{ marginBottom: 24 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 8 }}>
            <div style={{ background: "linear-gradient(135deg, #3b82f6, #f59e0b)", borderRadius: 10, padding: "8px 14px", fontFamily: "'Syne', sans-serif", fontWeight: 800, fontSize: 16, letterSpacing: 1 }}>LR</div>
            <div>
              <div style={{ fontFamily: "'Syne', sans-serif", fontWeight: 800, fontSize: 22 }}>Linear Regression POC</div>
              <div style={{ fontSize: 12, color: "#64748b" }}>Algorithm → Trained Model — step by step, zero libraries</div>
            </div>
          </div>

          {/* Phase tabs */}
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: 16 }}>
            {PHASES.map((p, i) => (
              <div key={p} className="phase-tab"
                onClick={() => setPhase(p)}
                style={{
                  background: phase === p ? "#1e3a5f" : "transparent",
                  border: phase === p ? "1px solid #3b82f6" : "1px solid #1e293b",
                  color: phase === p ? "#93c5fd" : "#64748b",
                }}>
                {PHASE_LABELS[i]}
              </div>
            ))}
          </div>
        </div>

        {/* ─── PHASE: DATA ─── */}
        {phase === "data" && (
          <div>
            <div style={{ display: "flex", gap: 12, marginBottom: 16, flexWrap: "wrap" }}>
              {Object.keys(DATASETS).map(d => (
                <button key={d} className="btn"
                  onClick={() => setDataset(d)}
                  style={{ padding: "8px 16px", background: dataset === d ? "#1d4ed8" : "#1e293b", color: dataset === d ? "#fff" : "#94a3b8", fontSize: 13 }}>
                  {d}
                </button>
              ))}
            </div>
            <div className="panel">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
                <div style={{ fontSize: 13, fontWeight: 600, color: "#94a3b8" }}>Dataset: <span style={{ color: "#38bdf8" }}>{dataset}</span> — {points.length} samples</div>
                <span className="chip" style={{ background: "#0c2d4a", color: "#38bdf8" }}>RAW DATA</span>
              </div>
              <canvas ref={canvasRef} width={CW} height={CH} style={{ width: "100%", maxWidth: CW }} />
              <div style={{ marginTop: 12, fontSize: 12, color: "#475569" }}>
                X: {ds.label} &nbsp;|&nbsp; Y: {ds.ylabel} &nbsp;|&nbsp; x ∈ [{xMin}, {xMax}] &nbsp;|&nbsp; y ∈ [{yMin.toFixed(0)}, {yMax.toFixed(0)}]
              </div>
            </div>
            <div className="panel" style={{ marginTop: 12 }}>
              <div style={{ fontSize: 12, color: "#64748b", marginBottom: 8, fontFamily: "'DM Mono', monospace" }}>WHAT'S HAPPENING</div>
              <p style={{ fontSize: 14, color: "#94a3b8", lineHeight: 1.7, margin: 0 }}>
                This is your raw dataset — {points.length} (X, Y) pairs. The blue dots are your data points. Right now the algorithm exists but <strong style={{ color: "#f59e0b" }}>no learning has happened</strong>. There are no weights, no line. Next: preprocessing.
              </p>
            </div>
          </div>
        )}

        {/* ─── PHASE: PREPROCESSING ─── */}
        {phase === "preprocessing" && (
          <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <div className="panel">
              <div style={{ fontSize: 12, color: "#64748b", marginBottom: 12, fontFamily: "'DM Mono', monospace" }}>STEP 1 — COMPUTE STATISTICS</div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
                {[
                  ["Mean X (μx)", computeMean(xs).toFixed(2)],
                  ["Mean Y (μy)", computeMean(ys).toFixed(2)],
                  ["Std X (σx)", Math.sqrt(xs.reduce((s,x)=>s+(x-computeMean(xs))**2,0)/xs.length).toFixed(2)],
                  ["Std Y (σy)", Math.sqrt(ys.reduce((s,y)=>s+(y-computeMean(ys))**2,0)/ys.length).toFixed(2)],
                  ["X Range", `[${xMin}, ${xMax}]`],
                  ["Samples (n)", points.length],
                ].map(([k, v]) => (
                  <div key={k} className="metric-card" style={{ display: "flex", justifyContent: "space-between" }}>
                    <span style={{ fontSize: 12, color: "#64748b" }}>{k}</span>
                    <span style={{ fontSize: 13, color: "#38bdf8", fontFamily: "'DM Mono', monospace" }}>{v}</span>
                  </div>
                ))}
              </div>
            </div>
            <div className="panel">
              <div style={{ fontSize: 12, color: "#64748b", marginBottom: 12, fontFamily: "'DM Mono', monospace" }}>STEP 2 — STANDARDIZE FEATURES</div>
              <div className="code-block">
                <span style={{ color: "#64748b" }}># Why? So gradient descent converges faster</span>{"\n"}
                <span style={{ color: "#f59e0b" }}>X_scaled</span> = (X - μx) / σx{"\n"}
                <span style={{ color: "#f59e0b" }}>Y_scaled</span> = (Y - μy) / σy{"\n\n"}
                <span style={{ color: "#64748b" }}># After scaling: mean≈0, std≈1 for both axes</span>
              </div>
            </div>
            <div className="panel">
              <div style={{ fontSize: 12, color: "#64748b", marginBottom: 12, fontFamily: "'DM Mono', monospace" }}>STEP 3 — TRAIN / TEST SPLIT</div>
              <div style={{ display: "flex", height: 32, borderRadius: 8, overflow: "hidden", marginBottom: 12 }}>
                <div style={{ flex: 0.8, background: "#1d4ed8", display: "flex", alignItems: "center", justifyContent: "center", fontSize: 12, fontWeight: 600 }}>80% TRAIN ({Math.floor(points.length * 0.8)} samples)</div>
                <div style={{ flex: 0.2, background: "#7c3aed", display: "flex", alignItems: "center", justifyContent: "center", fontSize: 12, fontWeight: 600 }}>20% TEST</div>
              </div>
              <p style={{ fontSize: 13, color: "#64748b", margin: 0 }}>Train set teaches the model. Test set evaluates it on <em>unseen</em> data — the model never touches it during training.</p>
            </div>
          </div>
        )}

        {/* ─── PHASE: TRAINING ─── */}
        {phase === "training" && (
          <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <div className="panel">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
                <div style={{ fontSize: 12, color: "#64748b", fontFamily: "'DM Mono', monospace" }}>GRADIENT DESCENT — LIVE</div>
                <button className="btn"
                  onClick={() => { if (!animating) { setPhase("training"); startTraining(); } }}
                  disabled={animating}
                  style={{ padding: "8px 18px", background: animating ? "#1e293b" : "linear-gradient(135deg, #1d4ed8, #7c3aed)", color: "#fff", fontSize: 13 }}>
                  {animating ? "⟳ Training…" : trained ? "↺ Retrain" : "▶ Start Training"}
                </button>
              </div>
              <canvas ref={canvasRef} width={CW} height={CH} style={{ width: "100%", maxWidth: CW }} />

              {gdSteps.length > 0 && (
                <>
                  <div className="progress-bar" style={{ marginTop: 10 }}>
                    <div className="progress-fill" style={{ width: `${(gdIndex / (gdSteps.length - 1)) * 100}%` }} />
                  </div>
                  <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr 1fr", gap: 8, marginTop: 12 }}>
                    {[
                      ["Epoch", gdIndex],
                      ["Weight (w)", currentStep?.w.toFixed(4)],
                      ["Bias (b)", currentStep?.b.toFixed(4)],
                      ["MSE Loss", currentStep?.mse.toFixed(4)],
                    ].map(([k, v]) => (
                      <div key={k} className="metric-card">
                        <div style={{ fontSize: 10, color: "#475569", marginBottom: 4 }}>{k}</div>
                        <div style={{ fontSize: 14, color: "#f59e0b", fontFamily: "'DM Mono', monospace" }}>{v}</div>
                      </div>
                    ))}
                  </div>
                </>
              )}
            </div>

            <div className="panel">
              <div style={{ fontSize: 12, color: "#64748b", marginBottom: 10, fontFamily: "'DM Mono', monospace" }}>WHAT GRADIENT DESCENT IS DOING</div>
              <div className="code-block">
                <span style={{ color: "#64748b" }}># Each epoch:</span>{"\n"}
                <span style={{ color: "#38bdf8" }}>ŷ</span> = w * X + b &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span style={{ color: "#475569" }}># 1. Predict</span>{"\n"}
                <span style={{ color: "#38bdf8" }}>loss</span> = mean((ŷ - Y)²) &nbsp;&nbsp;&nbsp;&nbsp;<span style={{ color: "#475569" }}># 2. Compute MSE</span>{"\n"}
                <span style={{ color: "#38bdf8" }}>∂w</span> = (2/n)·Σ(ŷ-Y)·X &nbsp;&nbsp;&nbsp;<span style={{ color: "#475569" }}># 3. Gradient w.r.t w</span>{"\n"}
                <span style={{ color: "#38bdf8" }}>∂b</span> = (2/n)·Σ(ŷ-Y) &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span style={{ color: "#475569" }}># 4. Gradient w.r.t b</span>{"\n"}
                <span style={{ color: "#f59e0b" }}>w</span> = w - α * ∂w &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span style={{ color: "#475569" }}># 5. Update weights</span>{"\n"}
                <span style={{ color: "#f59e0b" }}>b</span> = b - α * ∂b &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span style={{ color: "#475569" }}># learning rate α=0.001</span>
              </div>
            </div>
          </div>
        )}

        {/* ─── PHASE: MODEL ─── */}
        {phase === "model" && (
          <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            {!trained && (
              <div className="panel" style={{ textAlign: "center", padding: 32 }}>
                <div style={{ fontSize: 32, marginBottom: 12 }}>⚠️</div>
                <div style={{ color: "#f59e0b", fontWeight: 600 }}>Model not trained yet.</div>
                <div style={{ fontSize: 13, color: "#64748b", marginTop: 8 }}>Go to ③ Train tab and run training first.</div>
              </div>
            )}
            {trained && (
              <>
                <div className="panel" style={{ border: "1px solid #1d4ed8" }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 16 }}>
                    <div style={{ fontFamily: "'Syne', sans-serif", fontWeight: 700, fontSize: 16 }}>✅ Trained Model</div>
                    <span className="chip" style={{ background: "#052e16", color: "#4ade80" }}>WEIGHTS LEARNED</span>
                  </div>
                  <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, marginBottom: 16 }}>
                    {[
                      ["Weight (slope)", slope.toFixed(6), "#f59e0b"],
                      ["Bias (intercept)", intercept.toFixed(6), "#f59e0b"],
                      ["MSE", mse?.toFixed(4), "#f87171"],
                      ["R² Score", r2?.toFixed(4), r2 > 0.9 ? "#4ade80" : r2 > 0.7 ? "#fbbf24" : "#f87171"],
                    ].map(([k, v, c]) => (
                      <div key={k} className="metric-card">
                        <div style={{ fontSize: 11, color: "#475569", marginBottom: 6 }}>{k}</div>
                        <div style={{ fontSize: 20, color: c, fontFamily: "'DM Mono', monospace", fontWeight: 500 }}>{v}</div>
                      </div>
                    ))}
                  </div>
                  <div className="code-block">
                    <span style={{ color: "#64748b" }}># Final learned equation:</span>{"\n"}
                    <span style={{ color: "#f59e0b" }}>ŷ</span> = <span style={{ color: "#38bdf8" }}>{slope.toFixed(4)}</span> * X + <span style={{ color: "#38bdf8" }}>{intercept.toFixed(4)}</span>{"\n\n"}
                    <span style={{ color: "#64748b" }}># Serialized model (what gets saved to disk):</span>{"\n"}
                    {"{"}{"\n"}
                    {"  "}<span style={{ color: "#a78bfa" }}>"algorithm"</span>: <span style={{ color: "#4ade80" }}>"LinearRegression"</span>,{"\n"}
                    {"  "}<span style={{ color: "#a78bfa" }}>"weights"</span>: [<span style={{ color: "#38bdf8" }}>{slope.toFixed(6)}</span>],{"\n"}
                    {"  "}<span style={{ color: "#a78bfa" }}>"bias"</span>: <span style={{ color: "#38bdf8" }}>{intercept.toFixed(6)}</span>,{"\n"}
                    {"  "}<span style={{ color: "#a78bfa" }}>"r2_score"</span>: <span style={{ color: "#38bdf8" }}>{r2?.toFixed(4)}</span>{"\n"}
                    {"}"}
                  </div>
                </div>
                <div className="panel">
                  <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 12 }}>
                    <div style={{ fontSize: 12, color: "#64748b", fontFamily: "'DM Mono', monospace" }}>RESIDUALS VISUALIZATION</div>
                    <button className="btn" onClick={() => setShowResiduals(!showResiduals)}
                      style={{ padding: "4px 12px", background: showResiduals ? "#14532d" : "#1e293b", color: showResiduals ? "#4ade80" : "#94a3b8", fontSize: 12 }}>
                      {showResiduals ? "Hide" : "Show"} Residuals
                    </button>
                  </div>
                  <canvas ref={canvasRef} width={CW} height={CH} style={{ width: "100%", maxWidth: CW }} />
                  <div style={{ marginTop: 10, fontSize: 12, color: "#475569" }}>
                    <span style={{ color: "#34d399" }}>■</span> Under-prediction &nbsp;
                    <span style={{ color: "#f87171" }}>■</span> Over-prediction &nbsp;
                    <span style={{ color: "#f59e0b" }}>— </span> Regression line
                  </div>
                </div>
              </>
            )}
          </div>
        )}

        {/* ─── PHASE: INFERENCE ─── */}
        {phase === "inference" && (
          <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            {!trained ? (
              <div className="panel" style={{ textAlign: "center", padding: 32 }}>
                <div style={{ fontSize: 32, marginBottom: 12 }}>⚠️</div>
                <div style={{ color: "#f59e0b", fontWeight: 600 }}>Train the model first (③ Train tab).</div>
              </div>
            ) : (
              <>
                <div className="panel" style={{ border: "1px solid #7c3aed" }}>
                  <div style={{ fontSize: 12, color: "#64748b", marginBottom: 14, fontFamily: "'DM Mono', monospace" }}>INFERENCE — PREDICT NEW VALUE</div>
                  <div style={{ fontSize: 13, color: "#94a3b8", marginBottom: 12 }}>
                    Enter a value for <strong style={{ color: "#38bdf8" }}>{ds.label}</strong> (range: {xMin}–{xMax + 5}):
                  </div>
                  <div style={{ display: "flex", gap: 10 }}>
                    <input type="number"
                      value={inferX}
                      onChange={e => { setInferX(e.target.value); setInferResult(null); }}
                      placeholder={`e.g. ${Math.round((xMin + xMax) / 2)}`}
                      style={{ flex: 1, background: "#0a1628", border: "1px solid #1e293b", borderRadius: 8, padding: "10px 14px", color: "#e2e8f0", fontSize: 15, fontFamily: "'DM Mono', monospace" }} />
                    <button className="btn" onClick={handleInfer}
                      style={{ padding: "10px 24px", background: "linear-gradient(135deg, #7c3aed, #1d4ed8)", color: "#fff", fontSize: 14 }}>
                      Predict →
                    </button>
                  </div>

                  {inferResult !== null && (
                    <div style={{ marginTop: 16, padding: 16, background: "#150b2e", border: "1px solid #7c3aed", borderRadius: 10 }}>
                      <div style={{ fontSize: 12, color: "#64748b", marginBottom: 8, fontFamily: "'DM Mono', monospace" }}>PREDICTION RESULT</div>
                      <div className="code-block">
                        ŷ = <span style={{ color: "#38bdf8" }}>{slope.toFixed(4)}</span> × <span style={{ color: "#f59e0b" }}>{inferX}</span> + <span style={{ color: "#38bdf8" }}>{intercept.toFixed(4)}</span>{"\n"}
                        ŷ = <span style={{ color: "#a78bfa", fontSize: 18, fontWeight: 500 }}>{inferResult.toFixed(2)}</span>
                      </div>
                      <div style={{ marginTop: 10, fontSize: 13, color: "#94a3b8" }}>
                        For <strong style={{ color: "#38bdf8" }}>{ds.label} = {inferX}</strong>, predicted <strong style={{ color: "#a78bfa" }}>{ds.ylabel} ≈ {inferResult.toFixed(2)}</strong>
                      </div>
                    </div>
                  )}
                </div>

                <div className="panel">
                  <canvas ref={canvasRef} width={CW} height={CH} style={{ width: "100%", maxWidth: CW }} />
                  {inferResult !== null && (
                    <div style={{ marginTop: 10, fontSize: 12, color: "#475569" }}>
                      <span style={{ color: "#a78bfa" }}>● Purple dot</span> = your inference point on the regression line
                    </div>
                  )}
                </div>

                <div className="panel">
                  <div style={{ fontSize: 12, color: "#64748b", marginBottom: 10, fontFamily: "'DM Mono', monospace" }}>WHAT INFERENCE LOOKS LIKE IN PRODUCTION</div>
                  <div className="code-block">
                    <span style={{ color: "#64748b" }}># Load saved model (no retraining)</span>{"\n"}
                    model = joblib.load(<span style={{ color: "#4ade80" }}>'model.pkl'</span>){"\n\n"}
                    <span style={{ color: "#64748b" }}># Predict on new data</span>{"\n"}
                    prediction = model.predict([[<span style={{ color: "#f59e0b" }}>{inferX || "YOUR_VALUE"}</span>]]){"\n"}
                    <span style={{ color: "#64748b" }}># → [{inferResult !== null ? inferResult.toFixed(2) : "..."}]</span>
                  </div>
                </div>
              </>
            )}
          </div>
        )}

        {/* Bottom nav hint */}
        <div style={{ display: "flex", justifyContent: "space-between", marginTop: 20 }}>
          {phaseIdx > 0 && (
            <button className="btn" onClick={() => setPhase(PHASES[phaseIdx - 1])}
              style={{ padding: "8px 16px", background: "#1e293b", color: "#94a3b8", fontSize: 13 }}>
              ← {PHASE_LABELS[phaseIdx - 1]}
            </button>
          )}
          <div style={{ flex: 1 }} />
          {phaseIdx < PHASES.length - 1 && (
            <button className="btn" onClick={() => { if (phase === "training" && !trained) startTraining(); setPhase(PHASES[phaseIdx + 1]); }}
              style={{ padding: "8px 16px", background: "#1d4ed8", color: "#fff", fontSize: 13 }}>
              {PHASE_LABELS[phaseIdx + 1]} →
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
