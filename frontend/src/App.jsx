import { useState } from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Cell,
  ReferenceLine,
  Legend,
} from "recharts";
import {
  ShieldAlert,
  ShieldCheck,
  AlertTriangle,
  HelpCircle,
  Loader2,
  Sparkles,
  Code2,
  Activity,
  Target,
} from "lucide-react";

const API_URL = `${(import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "")}/analyze`;
const TAG_PRESETS = ["DP", "GRAPHS", "GREEDY"];

const VERDICT_STYLES = {
  HIGH_ANOMALY: {
    bg: "bg-rose-500/10 border-rose-500/30 text-rose-400",
    label: "HIGH ANOMALY",
    Icon: ShieldAlert,
  },
  MODERATE_ANOMALY: {
    bg: "bg-amber-500/10 border-amber-500/30 text-amber-400",
    label: "MODERATE ANOMALY",
    Icon: AlertTriangle,
  },
  NORMAL: {
    bg: "bg-emerald-500/10 border-emerald-500/30 text-emerald-400",
    label: "NORMAL",
    Icon: ShieldCheck,
  },
  INSUFFICIENT_DATA: {
    bg: "bg-zinc-800/60 border-zinc-700 text-zinc-300",
    label: "INSUFFICIENT DATA",
    Icon: HelpCircle,
  },
};

export default function App() {
  const [handle, setHandle] = useState("thegreatdude");
  const [problemRating, setProblemRating] = useState(2200);
  const [tagsInput, setTagsInput] = useState("DP, GRAPHS");
  const [submittedCode, setSubmittedCode] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  const activeTags = tagsInput
    .split(",")
    .map((t) => t.trim().toUpperCase())
    .filter(Boolean);

  const toggleTag = (tag) => {
    const updated = activeTags.includes(tag)
      ? activeTags.filter((t) => t !== tag)
      : [...activeTags, tag];
    setTagsInput(updated.join(", "));
  };

  const handleAnalyze = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError("");

    try {
      const tags = tagsInput
        .split(",")
        .map((t) => t.trim().toLowerCase())
        .filter(Boolean);

      const res = await fetch(API_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          handle: handle.trim(),
          problem_rating: Number(problemRating),
          tags,
          submitted_code: submittedCode,
        }),
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Failed to analyze candidate.");
      }
      setResult(data);
    } catch (err) {
      setError(err.message || "Could not connect to FastAPI backend on port 8000.");
    } finally {
      setLoading(false);
    }
  };

  const verdictMeta = result
    ? VERDICT_STYLES[result.verdict] || VERDICT_STYLES.INSUFFICIENT_DATA
    : null;

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100 font-sans selection:bg-zinc-700">
      <main className="max-w-7xl mx-auto px-6 py-10 space-y-8">
        {/* Clean Inline Title */}
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-2 pb-6 border-b border-zinc-800/80">
          <div>
            <h1 className="text-2xl font-bold tracking-widest text-zinc-50">
              GREAT PREDICTOR
            </h1>
            <p className="text-xs text-zinc-400 mt-1">
              Assessment Integrity & Skill-Calibration Engine
            </p>
          </div>
          <span className="text-[11px] font-mono tracking-wide text-zinc-400 bg-zinc-900 border border-zinc-800 px-3 py-1 rounded-md w-fit">
            LightGBM • SHAP • Gemini
          </span>
        </div>

        {/* Main Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Left Input Panel */}
          <section className="lg:col-span-4 bg-zinc-900/70 border border-zinc-800/90 rounded-xl p-6 h-fit">
            <h2 className="text-xs font-semibold uppercase tracking-widest text-zinc-400 mb-5">
              Candidate & Problem Telemetry
            </h2>

            <form onSubmit={handleAnalyze} className="space-y-5">
              <div>
                <label className="block text-xs font-medium text-zinc-300 mb-1.5">
                  Codeforces Handle
                </label>
                <input
                  type="text"
                  spellCheck={false}
                  required
                  value={handle}
                  onChange={(e) => setHandle(e.target.value)}
                  placeholder="e.g. tourist, thegreatdude"
                  className="w-full rounded-lg bg-zinc-950 border border-zinc-800 px-3.5 py-2.5 text-sm text-zinc-100 placeholder:text-zinc-600 focus:outline-none focus:border-zinc-500 transition"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs font-medium text-zinc-300 mb-1.5">
                  <span>Problem Difficulty</span>
                  <span className="text-zinc-100 font-mono font-semibold">
                    {problemRating}
                  </span>
                </div>
                <input
                  type="range"
                  min="800"
                  max="3000"
                  step="100"
                  value={problemRating}
                  onChange={(e) => setProblemRating(e.target.value)}
                  className="w-full accent-zinc-200 cursor-pointer"
                />
                <div className="flex justify-between text-[11px] text-zinc-500 mt-1 font-mono">
                  <span>800</span>
                  <span>1600</span>
                  <span>2400+</span>
                </div>
              </div>

              <div>
                <label className="block text-xs font-medium text-zinc-300 mb-1.5">
                  Problem Tags (comma-separated)
                </label>
                <input
                  type="text"
                  spellCheck={false}
                  value={tagsInput}
                  onChange={(e) => setTagsInput(e.target.value.toUpperCase())}
                  placeholder="DP, GRAPHS, GREEDY"
                  className="w-full rounded-lg bg-zinc-950 border border-zinc-800 px-3.5 py-2.5 text-sm text-zinc-100 uppercase placeholder:text-zinc-600 focus:outline-none focus:border-zinc-500 transition"
                />
                <div className="flex flex-wrap gap-1.5 mt-2">
                  {TAG_PRESETS.map((preset) => {
                    const isActive = activeTags.includes(preset);
                    return (
                      <button
                        key={preset}
                        type="button"
                        onClick={() => toggleTag(preset)}
                        className={`text-[11px] font-mono px-2.5 py-1 rounded-md border transition cursor-pointer ${
                          isActive
                            ? "bg-zinc-100 text-zinc-950 border-zinc-100 font-semibold"
                            : "bg-zinc-950 border-zinc-800 hover:border-zinc-600 text-zinc-400 hover:text-zinc-200"
                        }`}
                      >
                        {preset}
                      </button>
                    );
                  })}
                </div>
              </div>

              <div>
                <label className="block text-xs font-medium text-zinc-300 mb-1.5">
                  Submitted Code (Optional)
                </label>
                <textarea
                  spellCheck={false}
                  rows={7}
                  value={submittedCode}
                  onChange={(e) => setSubmittedCode(e.target.value)}
                  placeholder="Paste candidate's C++ / Python / Java submission..."
                  className="w-full rounded-lg bg-zinc-950 border border-zinc-800 p-3 text-xs font-mono text-zinc-200 placeholder:text-zinc-600 focus:outline-none focus:border-zinc-500 transition"
                />
              </div>

              {error && (
                <div className="p-3 rounded-lg bg-rose-500/10 border border-rose-500/30 text-xs text-rose-400">
                  {error}
                </div>
              )}

              <button
                type="submit"
                disabled={loading}
                className="w-full py-2.5 rounded-lg bg-zinc-100 hover:bg-white text-zinc-950 disabled:opacity-50 font-semibold text-sm flex items-center justify-center gap-2 transition cursor-pointer"
              >
                {loading ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin" />
                    Running ML + CodeBERT + Gemini...
                  </>
                ) : (
                  <>
                    <Activity className="w-4 h-4" />
                    Analyze Integrity Signal
                  </>
                )}
              </button>
            </form>
          </section>

          {/* Right Results Panel */}
          <section className="lg:col-span-8 space-y-6">
            {!result ? (
              <div className="h-full min-h-[480px] bg-zinc-900/30 border border-dashed border-zinc-800 rounded-xl flex flex-col items-center justify-center text-center p-8">
                <Target className="w-9 h-9 text-zinc-600 mb-3" />
                <h3 className="text-sm font-semibold text-zinc-300">
                  Ready for Candidate Evaluation
                </h3>
                <div className="flex flex-wrap items-center justify-center gap-2 mt-4 text-xs font-mono">
                  <span className="px-3 py-1.5 rounded-lg bg-zinc-900 border border-zinc-700 text-zinc-200">
                    Codeforces Handle
                  </span>
                  <span className="text-zinc-500 font-bold">+</span>
                  <span className="px-3 py-1.5 rounded-lg bg-zinc-900 border border-zinc-700 text-zinc-200">
                    Problem Data
                  </span>
                  <span className="text-zinc-500 font-bold">=</span>
                  <span className="px-3 py-1.5 rounded-lg bg-emerald-500/15 border border-emerald-500/40 text-emerald-300 font-semibold">
                    Prediction
                  </span>
                </div>
              </div>
            ) : (
              <>
                {/* Top Verdict & KPI Strip */}
                <div className="grid grid-cols-1 sm:grid-cols-4 gap-4">
                  <div className={`sm:col-span-2 rounded-xl border p-5 ${verdictMeta.bg}`}>
                    <div className="flex items-center justify-between">
                      <span className="text-[11px] font-semibold uppercase tracking-widest opacity-80">
                        Integrity Verdict
                      </span>
                      <verdictMeta.Icon className="w-4 h-4" />
                    </div>
                    <div className="text-2xl font-bold tracking-tight mt-2">
                      {verdictMeta.label}
                    </div>
                    <div className="text-xs opacity-80 mt-1 font-mono">
                      {result.handle} • {result.user_rating} ({result.rank})
                    </div>
                  </div>

                  <div className="rounded-xl bg-zinc-900/70 border border-zinc-800/90 p-5">
                    <div className="text-xs text-zinc-400">Anomaly Risk</div>
                    <div className="text-3xl font-bold font-mono text-zinc-100 mt-1">
                      {result.anomaly_risk_score}
                      <span className="text-xs font-normal text-zinc-500">/100</span>
                    </div>
                    <div className="text-xs text-zinc-500 mt-1">
                      Confidence: {result.profile_confidence}%
                    </div>
                  </div>

                  <div className="rounded-xl bg-zinc-900/70 border border-zinc-800/90 p-5">
                    <div className="text-xs text-zinc-400">Solve Probability</div>
                    <div className="text-3xl font-bold font-mono text-zinc-100 mt-1">
                      {result.solve_probability}%
                    </div>
                    <div className="text-xs text-zinc-500 mt-1">
                      LightGBM calibrated
                    </div>
                  </div>
                </div>

                {/* Charts Row */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  {/* SHAP Explainability Chart */}
                  <div className="bg-zinc-900/70 border border-zinc-800/90 rounded-xl p-5">
                    <h3 className="text-sm font-semibold text-zinc-100 mb-1">
                      SHAP Feature Attribution
                    </h3>
                    <p className="text-xs text-zinc-500 mb-4">
                      Red pulls solve probability down; Green pushes it up.
                    </p>
                    <div className="h-60">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart
                          data={result.shap_drivers}
                          layout="vertical"
                          margin={{ top: 5, right: 20, left: 20, bottom: 5 }}
                        >
                          <XAxis type="number" stroke="#52525b" fontSize={11} />
                          <YAxis
                            type="category"
                            dataKey="feature"
                            stroke="#a1a1aa"
                            fontSize={11}
                            width={125}
                          />
                          <Tooltip
                            contentStyle={{
                              backgroundColor: "#09090b",
                              borderColor: "#27272a",
                              borderRadius: "8px",
                              fontSize: "12px",
                            }}
                          />
                          <ReferenceLine x={0} stroke="#3f3f46" />
                          <Bar dataKey="impact" radius={[4, 4, 4, 4]}>
                            {result.shap_drivers.map((entry, idx) => (
                              <Cell
                                key={idx}
                                fill={entry.impact < 0 ? "#f43f5e" : "#10b981"}
                              />
                            ))}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  {/* Tag Mastery vs Problem Difficulty */}
                  <div className="bg-zinc-900/70 border border-zinc-800/90 rounded-xl p-5">
                    <h3 className="text-sm font-semibold text-zinc-100 mb-1">
                      Tag Mastery vs. Problem Difficulty
                    </h3>
                    <p className="text-xs text-zinc-500 mb-4">
                      Candidate's highest solved rating per tag vs. problem rating.
                    </p>
                    <div className="h-60">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart
                          data={result.tag_breakdown}
                          margin={{ top: 5, right: 15, left: 0, bottom: 5 }}
                        >
                          <XAxis dataKey="tag" stroke="#a1a1aa" fontSize={12} />
                          <YAxis stroke="#52525b" fontSize={11} domain={[0, 3000]} />
                          <Tooltip
                            contentStyle={{
                              backgroundColor: "#09090b",
                              borderColor: "#27272a",
                              borderRadius: "8px",
                              fontSize: "12px",
                            }}
                          />
                          <Legend wrapperStyle={{ fontSize: "12px" }} />
                          <Bar
                            dataKey="max_rating"
                            name="Candidate Max"
                            fill="#e4e4e7"
                            radius={[5, 5, 0, 0]}
                          />
                          <Bar
                            dataKey="oa_rating"
                            name="Problem Rating"
                            fill="#f59e0b"
                            radius={[5, 5, 0, 0]}
                          />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </div>

                {/* CodeBERT Neural Stylometry Card */}
                {result.codebert_analysis && (
                  <div className="bg-zinc-900/70 border border-zinc-800/90 rounded-xl p-6">
                    <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
                      <div className="flex items-center gap-2">
                        <Code2 className="w-4 h-4 text-zinc-300" />
                        <h3 className="text-sm font-semibold uppercase tracking-wider text-zinc-200">
                          CodeBERT Neural Stylometry
                        </h3>
                        <span className="text-[11px] font-mono text-zinc-500">
                          ({result.codebert_analysis.model})
                        </span>
                      </div>
                      {result.codebert_analysis.status === "ok" && (
                        <span
                          className={`text-[11px] font-mono font-semibold px-2.5 py-1 rounded-md border ${
                            result.codebert_analysis.signal === "LLM_LIKE_STYLE"
                              ? "bg-rose-500/10 border-rose-500/30 text-rose-400"
                              : result.codebert_analysis.signal === "MIXED_STYLE"
                              ? "bg-amber-500/10 border-amber-500/30 text-amber-400"
                              : "bg-emerald-500/10 border-emerald-500/30 text-emerald-400"
                          }`}
                        >
                          {result.codebert_analysis.signal.replaceAll("_", " ")}
                        </span>
                      )}
                    </div>

                    {result.codebert_analysis.status === "no_code" ? (
                      <p className="text-xs text-zinc-500 font-mono">
                        Paste submitted code on the left to run PyTorch Transformer embedding analysis.
                      </p>
                    ) : (
                      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                        <div className="rounded-lg bg-zinc-950 border border-zinc-800/80 p-4">
                          <div className="text-xs text-zinc-400">LLM-Style Probability</div>
                          <div className="text-2xl font-bold font-mono text-rose-400 mt-1">
                            {result.codebert_analysis.ai_style_probability}%
                          </div>
                          <div className="w-full bg-zinc-800 h-1.5 rounded-full mt-2 overflow-hidden">
                            <div
                              className="bg-rose-400 h-full rounded-full"
                              style={{ width: `${result.codebert_analysis.ai_style_probability}%` }}
                            />
                          </div>
                        </div>

                        <div className="rounded-lg bg-zinc-950 border border-zinc-800/80 p-4">
                          <div className="text-xs text-zinc-400">Human CP Probability</div>
                          <div className="text-2xl font-bold font-mono text-emerald-400 mt-1">
                            {(100 - result.codebert_analysis.ai_style_probability).toFixed(1)}%
                          </div>
                          <div className="w-full bg-zinc-800 h-1.5 rounded-full mt-2 overflow-hidden">
                            <div
                              className="bg-emerald-400 h-full rounded-full"
                              style={{ width: `${100 - result.codebert_analysis.ai_style_probability}%` }}
                            />
                          </div>
                        </div>

                        <div className="rounded-lg bg-zinc-950 border border-zinc-800/80 p-4">
                          <div className="text-xs text-zinc-400">Cosine Margin (LLM - Human)</div>
                          <div className="text-2xl font-bold font-mono text-zinc-100 mt-1">
                            {(result.codebert_analysis.llm_style_similarity - result.codebert_analysis.human_cp_similarity) >= 0 ? "+" : ""}
                            {(result.codebert_analysis.llm_style_similarity - result.codebert_analysis.human_cp_similarity).toFixed(3)}
                          </div>
                          <div className="text-[11px] font-mono text-zinc-500 mt-1">
                            cos: {result.codebert_analysis.llm_style_similarity.toFixed(3)} vs {result.codebert_analysis.human_cp_similarity.toFixed(3)}
                          </div>
                        </div>
                      </div>
                    )}
                  </div>
                )}

                {/* AI Recruiter Dossier */}
                {result.ai_dossier && (
                  <div className="bg-zinc-900/70 border border-zinc-800/90 rounded-xl p-6 space-y-5">
                    <div className="flex items-center gap-2">
                      <Sparkles className="w-4 h-4 text-zinc-300" />
                      <h3 className="text-sm font-semibold uppercase tracking-wider text-zinc-200">
                        AI Recruiter Dossier & Live-Interview Probes
                      </h3>
                    </div>

                    <p className="text-sm text-zinc-300 leading-relaxed bg-zinc-950 border border-zinc-800/80 rounded-lg p-4">
                      {result.ai_dossier.executive_summary}
                    </p>

                    {result.ai_dossier.code_observations?.length > 0 && (
                      <div>
                        <h4 className="text-xs font-semibold uppercase tracking-widest text-zinc-400 mb-2 flex items-center gap-1.5">
                          <Code2 className="w-3.5 h-3.5" /> Code Observations
                        </h4>
                        <ul className="space-y-1.5">
                          {result.ai_dossier.code_observations.map((obs, i) => (
                            <li key={i} className="text-sm text-zinc-300 flex gap-2">
                              <span className="text-zinc-500">•</span>
                              <span>{obs}</span>
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {result.ai_dossier.interview_questions?.length > 0 && (
                      <div className="space-y-3">
                        <h4 className="text-xs font-semibold uppercase tracking-widest text-zinc-400">
                          Recommended Verification Questions
                        </h4>
                        {result.ai_dossier.interview_questions.map((q, idx) => (
                          <div
                            key={idx}
                            className="rounded-lg bg-zinc-950 border border-zinc-800/80 p-5 space-y-3"
                          >
                            <div className="flex flex-wrap items-center gap-2">
                              <span className="text-[11px] font-mono font-semibold px-2 py-0.5 rounded bg-zinc-800 text-zinc-200">
                                Q{idx + 1}
                              </span>
                              <span className="text-[11px] font-mono px-2.5 py-0.5 rounded-md bg-zinc-900 text-zinc-400 border border-zinc-800">
                                {q.target_concept}
                              </span>
                            </div>
                            <p className="text-sm font-medium text-zinc-100 leading-relaxed">
                              {q.question}
                            </p>
                            <p className="text-xs text-zinc-400 leading-relaxed pt-3 border-t border-zinc-800/70">
                              <span className="text-emerald-400 font-semibold">
                                What to listen for:{" "}
                              </span>
                              {q.what_to_listen_for}
                            </p>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </>
            )}
          </section>
        </div>
      </main>
    </div>
  );
}
