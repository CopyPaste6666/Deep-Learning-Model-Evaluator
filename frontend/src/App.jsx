import React, { useState } from 'react';
import UploadView from './components/UploadView';
import ReportView from './components/ReportView';

function App() {
  const [results, setResults] = useState(null);

  return (
    <div className="min-h-screen">
      <nav className="nav fade-in">
        <div className="logo">
          <span className="logo-dot"></span>
          DlModEva
        </div>
        <div className="nav-links">
          <span className="nav-link">Documentation</span>
          <span className="nav-link">API Access</span>
          <button style={{ padding: '0.4rem 1rem', fontSize: '0.85rem' }}>
            Dashboard
          </button>
        </div>
      </nav>

      <main className="fade-in delay-1">
        {!results ? (
          <>
            <div style={{ marginBottom: '5rem', display: 'flex', flexDirection: 'column', alignItems: 'flex-start', maxWidth: '800px' }}>
              <div className="badge" style={{ background: 'rgba(5, 150, 105, 0.1)', color: 'var(--primary)', marginBottom: '1.5rem', border: '1px solid rgba(5, 150, 105, 0.2)' }}>
                Medical AI Evaluation Platform
              </div>
              <h1 style={{ fontSize: '4rem', marginBottom: '1.5rem', letterSpacing: '-0.03em', color: '#fff', maxWidth: '700px' }}>
                Validate models <span className="text-gradient">before</span> production.
              </h1>
              <p style={{ color: 'var(--text-muted)', fontSize: '1.25rem', maxWidth: '600px', margin: '0', lineHeight: '1.7', fontWeight: '400' }}>
                Enterprise-grade evaluation for healthcare deep learning. Test for anatomical bias, adversarial robustness, and clinical interpretability.
              </p>
            </div>
            
            <div style={{ padding: '1px', background: 'linear-gradient(180deg, rgba(255,255,255,0.08) 0%, rgba(255,255,255,0) 100%)', borderRadius: '13px', display: 'inline-block', width: '100%', maxWidth: '900px' }}>
              <UploadView onUploadSuccess={setResults} />
            </div>
            
            <div style={{ marginTop: '4rem', display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: '2rem', borderTop: '1px solid var(--border-color)', paddingTop: '3rem' }}>
              <div>
                <h4 style={{ color: '#fff', fontSize: '1.1rem', marginBottom: '0.5rem' }}>HIPAA Compliant</h4>
                <p style={{ color: 'var(--text-dim)', fontSize: '0.9rem', lineHeight: '1.6' }}>All validation is processed in memory. No PHI or proprietary model weights are stored persistently.</p>
              </div>
              <div>
                <h4 style={{ color: '#fff', fontSize: '1.1rem', marginBottom: '0.5rem' }}>Clinical Interpretability</h4>
                <p style={{ color: 'var(--text-dim)', fontSize: '0.9rem', lineHeight: '1.6' }}>Go beyond standard accuracy with our proprietary saliency mapping optimized for medical imaging.</p>
              </div>
              <div>
                <h4 style={{ color: '#fff', fontSize: '1.1rem', marginBottom: '0.5rem' }}>FDA Readiness</h4>
                <p style={{ color: 'var(--text-dim)', fontSize: '0.9rem', lineHeight: '1.6' }}>Generate comprehensive audit reports designed to satisfy regulatory body requirements for AI as a Medical Device.</p>
              </div>
            </div>
          </>
        ) : (
          <ReportView results={results} onReset={() => setResults(null)} />
        )}
      </main>
    </div>
  );
}

export default App;
