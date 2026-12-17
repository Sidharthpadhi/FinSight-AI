/**
 * Header.jsx
 * -----------
 */
export default function Header() {

  return (
    <header className="header">
      <div className="header-inner">
        <div className="logo">
          <div className="logo-icon">
            <svg width="20" height="20" viewBox="0 0 28 28" fill="none">
              <path d="M14 2L26 8V20L14 26L2 20V8L14 2Z" fill="white" opacity="0.9" />
              <path d="M9 14l3 3 7-7" stroke="#6366f1" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </div>
          <span className="logo-text">
            FinSight <span className="logo-ai">AI</span>
          </span>
        </div>

      </div>
    </header>
  );
}
