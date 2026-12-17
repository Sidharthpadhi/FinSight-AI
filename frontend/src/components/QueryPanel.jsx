/**
 * QueryPanel.jsx
 * ---------------
 * Left panel — user enters their investment query here.
 * Has example chips that auto-fill the textarea.
 *
 * REACT CONCEPT explained at demo:
 * - Controlled component: query state lives in parent (App.jsx)
 * - Props down (query, setQuery, onSubmit, loading)
 * - Events up (onChange → setQuery, onClick → onSubmit)
 */
const EXAMPLES = [
  { label: "NVIDIA Analysis", q: "Should I invest in NVIDIA (NVDA) given the current AI boom and market conditions?" },
  { label: "Apple Valuation", q: "Is Apple (AAPL) overvalued at current prices? Analyze fundamentals." },
  { label: "Tesla vs BYD", q: "Compare Tesla (TSLA) vs BYD as an EV investment opportunity." },
];

export default function QueryPanel({ query, setQuery, onSubmit, loading }) {
  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">⚡ Investment Query</h2>
        <p className="panel-sub">Ask about any stock, market, or investment decision</p>
      </div>

      <textarea
        className="query-textarea"
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        placeholder="e.g. Should I invest in NVIDIA given the current market conditions and AI boom?"
        rows={4}
        disabled={loading}
      />

      <button
        className="btn-analyze"
        onClick={onSubmit}
        disabled={loading || !query.trim()}
      >
        {loading ? (
          <>
            <span className="spinner" />
            <span>Agents Running...</span>
          </>
        ) : (
          <>
            <span>⚡</span>
            <span>Run Multi-Agent Analysis</span>
          </>
        )}
      </button>

      <div className="example-chips">
        <span className="chip-label">Try:</span>
        {EXAMPLES.map((ex) => (
          <button
            key={ex.label}
            className="chip"
            onClick={() => setQuery(ex.q)}
            disabled={loading}
          >
            {ex.label}
          </button>
        ))}
      </div>
    </section>
  );
}
