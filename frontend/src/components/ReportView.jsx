import React from 'react';
import GradCAMViewer from './GradCAMViewer';
import TrustSafetyScore from './TrustSafetyScore';
import MetricsDashboard from './MetricsDashboard';
import SHAPViewer from './SHAPViewer';

const ReportView = ({ results, onReset }) => {
    if (!results) return null;

    const bias = results.bias_metrics || {};
    const trustSafety = results.trust_safety || {};
    const performanceMetrics = results.performance_metrics || {};
    const visualizations = results.visualizations || {};

    return (
        <div className="fade-in">
            <div className="nav fade-in" style={{ marginBottom: '2rem', padding: '0', borderBottom: 'none' }}>
                <span className="logo" style={{ fontSize: '1.2rem' }}>
                    <span className="logo-dot"></span>
                    Evaluation Report
                </span>
                <button onClick={onReset} style={{ 
                    background: 'var(--bg-tertiary)', 
                    border: '1px solid var(--border-color)',
                    padding: '0.5rem 1rem',
                    fontSize: '0.85rem'
                }}>
                    <span style={{ marginRight: '6px' }}>←</span> Return to Upload
                </button>
            </div>

            {/* Deployment Readiness Score - Hero Section */}
            <div className="card fade-in" style={{
                background: 'linear-gradient(135deg, rgba(5, 150, 105, 0.08) 0%, rgba(13, 148, 136, 0.02) 100%)',
                border: '1px solid rgba(5, 150, 105, 0.2)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                padding: '2.5rem 3rem',
                position: 'relative',
                overflow: 'hidden',
                animationDelay: '0.1s',
                marginBottom: '1.5rem'
            }}>
                <div style={{ position: 'relative', zIndex: 1 }}>
                    <div className="badge" style={{ background: 'rgba(5, 150, 105, 0.15)', color: 'var(--primary)', marginBottom: '1rem' }}>
                        Final Assessment
                    </div>
                    <h2 style={{ fontSize: '2.25rem', marginBottom: '0.25rem', color: '#fff', fontWeight: '800' }}>
                        Deployment Readiness
                    </h2>
                    <p style={{ color: 'var(--text-muted)', fontSize: '1rem', margin: 0, maxWidth: '400px' }}>
                        Aggregated from all fairness, robustness, and accuracy evaluations.
                    </p>
                </div>
                <div style={{ position: 'relative', zIndex: 1, textAlign: 'right' }}>
                    <div style={{
                        fontSize: '4.5rem',
                        fontWeight: '800',
                        lineHeight: '1',
                        color: 'var(--primary)',
                        textShadow: '0 4px 24px rgba(5, 150, 105, 0.2)'
                    }}>
                        {results.deployment_readiness_score}
                    </div>
                    <div style={{ fontSize: '0.9rem', color: 'var(--text-dim)', fontWeight: '600', marginTop: '0.25rem', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                        out of 100
                    </div>
                </div>
            </div>

            {/* Two Column Layout for Trust & Metrics */}
            <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr) minmax(0, 1.2fr)', gap: '1.5rem', marginBottom: '1.5rem' }}>
                <div className="fade-in delay-2" style={{ display: 'flex', flexDirection: 'column' }}>
                    <TrustSafetyScore trustSafety={trustSafety} />
                </div>

                <div className="card fade-in delay-3" style={{ margin: 0, display: 'flex', flexDirection: 'column' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '12px', marginBottom: '1rem' }}>
                        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" style={{ color: 'var(--info)' }}><line x1="18" y1="20" x2="18" y2="10"></line><line x1="12" y1="20" x2="12" y2="4"></line><line x1="6" y1="20" x2="6" y2="14"></line></svg>
                        <h3 style={{ margin: 0, fontSize: '1.25rem', fontWeight: '600' }}>Performance Metrics</h3>
                    </div>
                    <div style={{ background: 'var(--bg-secondary)', borderRadius: '8px', padding: '1.5rem', border: '1px solid var(--border-color)', flexGrow: 1 }}>
                        <MetricsDashboard
                            performanceMetrics={performanceMetrics}
                            visualizations={visualizations}
                        />
                    </div>
                </div>
            </div>

            {/* Bias & Fairness Section */}
            <div className="card fade-in delay-2" style={{ marginBottom: '1.5rem' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '12px', marginBottom: '1.5rem' }}>
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" style={{ color: 'var(--secondary)' }}><path d="M12 2v20"></path><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"></path></svg>
                    <h3 style={{ margin: 0, fontSize: '1.25rem', fontWeight: '600' }}>Cohort Fairness Analysis</h3>
                </div>
                
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '1rem' }}>
                    {Object.entries(bias).map(([key, value]) => (
                        <div key={key} style={{
                            padding: '1.25rem',
                            background: 'var(--bg-secondary)',
                            borderRadius: '8px',
                            border: '1px solid var(--border-color)',
                            display: 'flex',
                            flexDirection: 'column',
                            justifyContent: 'center',
                        }}>
                            <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginBottom: '0.5rem', fontWeight: '600', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                                {key.replace(/_/g, ' ')}
                            </div>
                            <div style={{ fontSize: '1.75rem', fontWeight: '700', color: 'var(--text-main)' }}>
                                {typeof value === 'number' ? value.toFixed(3) : value}
                            </div>
                        </div>
                    ))}
                    
                    {/* Compact Robustness & Explainability */}
                    <div style={{ padding: '1.25rem', background: 'var(--bg-secondary)', borderRadius: '8px', border: '1px solid var(--border-color)', display: 'flex', flexDirection: 'column', justifyContent: 'center' }}>
                        <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginBottom: '0.5rem', fontWeight: '600', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                            Robustness
                        </div>
                        <div style={{ fontSize: '1.75rem', fontWeight: '700', color: 'var(--primary)' }}>
                            {typeof results.robustness_score === 'number' ? results.robustness_score.toFixed(3) : results.robustness_score}
                        </div>
                    </div>
                </div>
            </div>

            {/* Grad-CAM Visualizations */}
            {visualizations.gradcam_samples && visualizations.gradcam_samples.length > 0 && (
                <div className="fade-in delay-3" style={{ marginBottom: '1.5rem' }}>
                    <GradCAMViewer 
                        gradcamFiles={visualizations.gradcam_samples} 
                        predictions={visualizations.gradcam_predictions}
                    />
                </div>
            )}

            {/* SHAP Visualizations */}
            {visualizations.shap_samples && visualizations.shap_samples.length > 0 && (
                <div className="fade-in delay-4" style={{ marginBottom: '1.5rem' }}>
                    <SHAPViewer 
                        shapFiles={visualizations.shap_samples} 
                        predictions={visualizations.shap_predictions}
                    />
                </div>
            )}

            {/* Download Report */}
            <div className="card fade-in delay-5" style={{ 
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                padding: '2rem 2.5rem',
                border: '1px solid var(--border-color)'
            }}>
                <div>
                    <h3 style={{ fontSize: '1.25rem', marginBottom: '0.25rem', fontWeight: '600' }}>Generate Evidence Report</h3>
                    <p style={{ color: 'var(--text-dim)', margin: 0, fontSize: '0.95rem' }}>
                        Download the comprehensive PDF report with full clinical evidence and metrics.
                    </p>
                </div>
                <a href={results.report_url} target="_blank" rel="noreferrer" style={{ textDecoration: 'none' }}>
                    <button className="primary" style={{ padding: '0.75rem 1.5rem' }}>
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
                        Download PDF
                    </button>
                </a>
            </div>
        </div>
    );
};

export default ReportView;
