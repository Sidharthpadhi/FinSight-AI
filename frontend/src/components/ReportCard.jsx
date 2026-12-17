/**
 * ReportCard.jsx
 * ---------------
 * Displays the final AI-generated investment report as rendered markdown.
 * Uses react-markdown to convert the LLM's markdown output to HTML.
 *
 * REACT CONCEPT: react-markdown renders markdown strings as React components.
 * This is better than dangerouslySetInnerHTML — it's safe and customizable.
 */
import ReactMarkdown from "react-markdown";

export default function ReportCard({ report, timestamp }) {
  const copyReport = () => {
    navigator.clipboard.writeText(report);
  };

  return (
    <div className="report-card">
      <div className="report-header">
        <div className="report-title-group">
          <div className="report-icon">📊</div>
          <div>
            <h3 className="report-title">Final Investment Report</h3>
            <p className="report-ts">{timestamp || "Just now"}</p>
          </div>
        </div>
        <button className="btn-copy" onClick={copyReport}>
          📋 Copy Report
        </button>
      </div>

      <div className="markdown-body">
        <ReactMarkdown>{report}</ReactMarkdown>
      </div>
    </div>
  );
}
