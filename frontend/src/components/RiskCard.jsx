/**
 * RiskCard.jsx
 * -------------
 * Displays the structured risk assessment from the Risk Analyst Agent.
 * Includes animated score bar, risk factors list, bull/bear cases,
 * and the Human-in-the-Loop approval section.
 *
 * REACT CONCEPT: Component receives `risk` object (from API response)
 * and `onApprove` callback. It renders purely based on props.
 */
import { useState } from "react";

function scoreClass(score) {
  if (score <= 4) return "low";
  if (score <= 7) return "mid";
  return "high";
}

function RiskScoreBar({ score }) {
  const cls = scoreClass(score);
  return (
    <div className="score-section">
      <div className="score-label-row">
        <span className="score-label">Risk Score</span>
        <span className={`score-number ${cls}`}>{score}<span style={{ fontSize: "1rem", fontWeight: 400 }}>/10</span></span>
      </div>
      <div className="score-bar-track">
        <div
          className={`score-bar-fill ${cls}`}
          style={{ width: `${score * 10}%` }}
        />
      </div>
    </div>
  );
}

function RecBadge({ rec }) {
  return <span className={`rec-badge ${rec}`}>{rec}</span>;
}

function RiskFactorItem({ factor }) {
  return (
    <div className={`rf-item ${factor.severity}`}>
      <span className={`rf-severity ${factor.severity}`}>{factor.severity}</span>
      <div className="rf-text">
        <span className="rf-category">[{factor.category}] </span>
        {factor.description}
        {factor.evidence && (
          <div style={{ marginTop: '6px', fontSize: '0.85em', color: 'var(--purple)', fontStyle: 'italic' }}>
            <strong>Evidence:</strong> {factor.evidence}
          </div>
        )}
        {factor.mitigation && (
          <div style={{ marginTop: '4px', fontSize: '0.85em', color: 'var(--text-muted)' }}>
            <strong>Mitigation:</strong> {factor.mitigation}
          </div>
        )}
      </div>
    </div>
  );
}

export default function RiskCard({ risk, onApprove, approving }) {
  const [feedback, setFeedback] = useState("");

  if (!risk) return null;

  return (
    <div className="risk-card">
      {/* Header */}
      <div className="risk-header">
        <div>
          <h3 className="risk-title">Risk Assessment</h3>
          <p className="risk-company">
            {risk.company_name} ({risk.ticker})
          </p>
        </div>
        <RecBadge rec={risk.recommendation} />
      </div>

      {/* Score Bar */}
      <RiskScoreBar score={risk.overall_risk_score} />

      {/* Quantitative Context */}
      {risk.quantitative_context && (
        <div className="meta-row" style={{ marginTop: '10px' }}>
          <div className="meta-item">
            <div className="meta-label">Sharpe Ratio</div>
            <div className="meta-val">{risk.quantitative_context.sharpe_ratio?.toFixed(2) || "—"}</div>
          </div>
          <div className="meta-item">
            <div className="meta-label">Beta</div>
            <div className="meta-val">{risk.quantitative_context.beta_vs_spy?.toFixed(2) || "—"}</div>
          </div>
          <div className="meta-item">
            <div className="meta-label">Max Drawdown</div>
            <div className="meta-val" style={{ color: "var(--red)" }}>
              {risk.quantitative_context.max_drawdown_pct ? `${(risk.quantitative_context.max_drawdown_pct).toFixed(1)}%` : "—"}
            </div>
          </div>
          <div className="meta-item">
            <div className="meta-label">VaR-95</div>
            <div className="meta-val" style={{ color: "var(--red)" }}>
              {risk.quantitative_context.var_95_daily || "—"}
            </div>
          </div>
        </div>
      )}

      {/* Meta row */}
      <div className="meta-row">
        <div className="meta-item">
          <div className="meta-label">Rating</div>
          <div className="meta-val">{risk.risk_rating}</div>
        </div>
        <div className="meta-item">
          <div className="meta-label">Horizon</div>
          <div className="meta-val">{risk.investment_horizon?.replace("_", " ") || "—"}</div>
        </div>
        <div className="meta-item">
          <div className="meta-label">Watch</div>
          <div className="meta-val" style={{ fontSize: "0.75rem" }}>
            {risk.key_metrics_to_watch?.[0] || "—"}
          </div>
        </div>
      </div>

      {/* Risk Factors */}
      {risk.risk_factors && risk.risk_factors.length > 0 && (
        <div className="risk-factors-section">
          <p className="rf-title">⚠ Identified Risk Factors</p>
          <div className="rf-list">
            {risk.risk_factors.map((f, i) => (
              <RiskFactorItem key={i} factor={f} />
            ))}
          </div>
        </div>
      )}

      {/* Bull / Bear */}
      <div className="bull-bear">
        <div className="bb-card bull">
          <div className="bb-label">🐂 Bull Case</div>
          <p className="bb-text">{risk.bull_case}</p>
        </div>
        <div className="bb-card bear">
          <div className="bb-label">🐻 Bear Case</div>
          <p className="bb-text">{risk.bear_case}</p>
        </div>
      </div>

      {/* Analyst Summary */}
      <div className="analyst-box">
        <div className="analyst-label">📋 Analyst Summary</div>
        <p className="analyst-text">{risk.analyst_summary}</p>
      </div>

      {/* HITL Section */}
      <div className="hitl-section">
        <div className="hitl-header">
          <span className="hitl-icon">🔐</span>
          <div>
            <h4 className="hitl-title">Human Review Required</h4>
            <p className="hitl-sub">
              Review the assessment above and approve before the final report is generated.
              This is the compliance checkpoint.
            </p>
          </div>
        </div>
        <textarea
          className="feedback-input"
          placeholder="Optional: Add notes, concerns, or additional context for the report..."
          value={feedback}
          onChange={(e) => setFeedback(e.target.value)}
          rows={2}
          disabled={approving}
        />
        <div className="hitl-actions">
          <button
            className="btn-approve"
            onClick={() => onApprove(true, feedback)}
            disabled={approving}
          >
            {approving ? (
              <><span className="spinner" /> Generating Report...</>
            ) : (
              "✅ Approve & Generate Report"
            )}
          </button>
          <button
            className="btn-reject"
            onClick={() => onApprove(false, feedback)}
            disabled={approving}
          >
            ❌ Reject
          </button>
        </div>
      </div>
    </div>
  );
}
