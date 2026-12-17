/**
 * AgentTimeline.jsx
 * ------------------
 * Live activity log showing which agent is running/done.
 * Receives `steps` array from App state and renders a timeline.
 *
 * REACT CONCEPT: Pure presentational (dumb) component.
 * It just renders what it receives via props — no logic.
 */

const AGENT_ICONS = {
  "Market Data Agent":  "📊",
  "Research Agent":     "🔍",
  "Risk Analyst Agent": "⚠️",
  "Human Reviewer":     "🔐",
  "Report Generator":   "📄",
  "System":             "🤖",
};

function getStatus(step) {
  const s = step.status;
  if (s === "completed" || s === "success") return "done";
  if (s === "running") return "running";
  if (s === "approved") return "done";
  if (s === "rejected") return "rejected";
  return "done";
}

function getDotChar(status) {
  if (status === "done") return "✓";
  if (status === "running") return "●";
  if (status === "rejected") return "✕";
  if (status === "waiting") return "…";
  return "●";
}

export default function AgentTimeline({ steps, loading }) {
  if (!steps || steps.length === 0) {
    return (
      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">🤖 Agent Activity</h2>
        </div>
        <div className="timeline-empty">
          <div className="t-icon">⏳</div>
          <p>Agent activity will appear here when analysis starts</p>
        </div>
      </section>
    );
  }

  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">🤖 Agent Activity</h2>
        <p className="panel-sub">{steps.length} agent{steps.length > 1 ? "s" : ""} completed</p>
      </div>

      <div className="timeline">
        {steps.map((step, i) => {
          const status = getStatus(step);
          return (
            <div className="tl-item" key={i}>
              <div className={`tl-dot ${status}`}>
                {getDotChar(status)}
              </div>
              <div className="tl-content">
                <div className="tl-agent">
                  {AGENT_ICONS[step.agent] || "🤖"} {step.agent}
                </div>
                {step.summary && (
                  <div className="tl-summary">{step.summary}</div>
                )}
                {step.tool_calls && step.tool_calls.length > 0 && (
                  <div className="tl-summary" style={{ marginTop: 8, fontSize: "0.85em", color: "#666" }}>
                    <strong>Tools Executed:</strong>
                    <ul style={{ paddingLeft: 15, margin: "4px 0" }}>
                      {step.tool_calls.map((t, idx) => (
                        <li key={idx}><code>{t.tool}</code></li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            </div>
          );
        })}

        {/* Show running indicator for current in-progress step */}
        {loading && (
          <div className="tl-item">
            <div className="tl-dot running">●</div>
            <div className="tl-content">
              <div className="tl-agent">Running next agent...</div>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
