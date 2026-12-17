import { useState, useCallback, useRef } from "react";
import "./index.css";
import "./App.css";

import Header from "./components/Header";
import QueryPanel from "./components/QueryPanel";
import UploadPanel from "./components/UploadPanel";
import AgentTimeline from "./components/AgentTimeline";
import RiskCard from "./components/RiskCard";
import ReportCard from "./components/ReportCard";

import { startAnalysis, submitApproval } from "./api";

// ── Toast helper ──────────────────────────────────────────────
// FIX O5: toastTimer was a module-level mutable variable — stale closure risk
// in React Strict Mode. Using useRef keeps it inside the component lifecycle.
function useToast() {
  const [toast, setToast] = useState({ msg: "", type: "", show: false });
  const timerRef = useRef(null);

  const showToast = useCallback((msg, type = "info") => {
    clearTimeout(timerRef.current);
    setToast({ msg, type, show: true });
    timerRef.current = setTimeout(() => setToast((t) => ({ ...t, show: false })), 3500);
  }, []);

  return { toast, showToast };
}

// ── Welcome state (shown before any analysis) ──────────────────
function WelcomeState() {
  return (
    <div className="welcome-state">
      <div className="welcome-glow">⚡</div>
      <h2 className="welcome-title">Agentic Financial Intelligence</h2>
      <p className="welcome-sub">
        {/* FIX F3: was "Five specialized AI agents" — there are 4 AI agents + orchestration nodes */}
        Four specialized AI agents collaborate in real-time to deliver
        institutional-grade investment analysis — with live market data,
        document RAG, and mandatory human oversight.
      </p>
      <div className="agent-pills">
        <div className="agent-pill">📊 Market Data Agent</div>
        <div className="agent-pill">🔍 Research Agent (RAG)</div>
        <div className="agent-pill">⚠️ Risk Analyst Agent</div>
        <div className="agent-pill">🧠 Evaluator (Critic)</div>
        <div className="agent-pill">🔐 Human-in-the-Loop</div>
      </div>
    </div>
  );
}

// ── Main App ───────────────────────────────────────────────────
export default function App() {
  const [query, setQuery] = useState("");
  const [sessionId, setSessionId] = useState(null);
  const [loading, setLoading] = useState(false);
  const [approving, setApproving] = useState(false);
  const [riskData, setRiskData] = useState(null);
  const [agentSteps, setAgentSteps] = useState([]);
  const [report, setReport] = useState(null);
  const [reportTs, setReportTs] = useState(null);
  const [view, setView] = useState("welcome"); // "welcome" | "risk" | "report"

  const { toast, showToast } = useToast();

  // ── Start Analysis ──────────────────────────────────────────
  const handleAnalyze = async () => {
    if (!query.trim()) return;
    setLoading(true);
    setRiskData(null);
    setReport(null);
    setAgentSteps([]);
    setView("welcome");

    try {
      showToast("🚀 Multi-agent pipeline started...", "info");
      const result = await startAnalysis(query);

      setSessionId(result.session_id);
      setAgentSteps(result.agent_steps || []);
      setRiskData(result.risk_assessment || null);

      if (result.risk_assessment) {
        setView("risk");
        showToast("⚠️ Risk assessment ready — review and approve", "info");
      } else if (result.final_report) {
        setReport(result.final_report);
        setReportTs(new Date().toLocaleString());
        setView("report");
        showToast("Q&A complete", "success");
      } else {
        showToast("Analysis complete", "success");
      }
    } catch (err) {
      showToast(`❌ Analysis failed: ${err.response?.data?.detail || err.message}`, "error");
    } finally {
      setLoading(false);
    }
  };

  // ── Human Approval (HITL) ────────────────────────────────────
  const handleApprove = async (approved, feedback) => {
    if (!sessionId) return;
    setApproving(true);
    showToast(approved ? "✅ Approved — generating final report..." : "❌ Rejected", approved ? "info" : "error");

    try {
      const result = await submitApproval(sessionId, approved, feedback);

      const newSteps = result.agent_steps || [];
      setAgentSteps((prev) => [...prev, ...newSteps]);

      if (result.final_report) {
        setReport(result.final_report);
        setReportTs(new Date().toLocaleString());
        setView("report");
        showToast("📊 Final investment report ready!", "success");
      } else {
        setView("welcome");
        showToast("Analysis rejected and closed.", "error");
      }
    } catch (err) {
      showToast(`❌ Approval failed: ${err.response?.data?.detail || err.message}`, "error");
    } finally {
      setApproving(false);
    }
  };

  // ── Reset ────────────────────────────────────────────────────
  const handleReset = () => {
    setQuery("");
    setSessionId(null);
    setRiskData(null);
    setReport(null);
    setAgentSteps([]);
    setView("welcome");
  };

  // ── Render ───────────────────────────────────────────────────
  return (
    <>
      <Header />

      <div className="app-layout">
        {/* LEFT COLUMN */}
        <div className="left-col">
          <QueryPanel
            query={query}
            setQuery={setQuery}
            onSubmit={handleAnalyze}
            loading={loading}
          />
          <UploadPanel onToast={showToast} />
          <AgentTimeline steps={agentSteps} loading={loading} />
        </div>

        {/* RIGHT COLUMN */}
        <div className="right-col">
          {view === "welcome" && !loading && <WelcomeState />}

          {loading && (
            <div className="welcome-state">
              <div className="welcome-glow" style={{ animation: "none" }}>
                <span className="spinner" style={{ width: 40, height: 40, borderWidth: 3 }} />
              </div>
              <h2 className="welcome-title">Agents Working...</h2>
              <p className="welcome-sub">
                Market Data → Research → Risk Analyst → Evaluator<br />
                <strong>Hybrid mode:</strong> ~30–90s with OpenAI + Ollama.<br />
                Watch the timeline on the left for live progress.
              </p>
            </div>
          )}

          {view === "risk" && riskData && !loading && (
            <RiskCard
              risk={riskData}
              onApprove={handleApprove}
              approving={approving}
            />
          )}

          {view === "report" && report && (
            <>
              <div style={{ display: "flex", justifyContent: "flex-end", marginBottom: 12 }}>
                <button className="chip" onClick={handleReset}>← New Analysis</button>
              </div>
              <ReportCard report={report} timestamp={reportTs} />
            </>
          )}
        </div>
      </div>

      {/* Toast Notification */}
      <div className={`toast ${toast.show ? "show" : ""} ${toast.type}`}>
        {toast.msg}
      </div>
    </>
  );
}
