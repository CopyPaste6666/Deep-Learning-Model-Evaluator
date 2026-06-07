import React from 'react';

const TrustSafetyScore = ({ trustSafety }) => {
    if (!trustSafety) return null;

    const { overall_score, component_scores, safety_level, safety_color, recommendations } = trustSafety;

    const getColorForScore = (score) => {
        if (score >= 0.85) return 'var(--primary)'; // Emerald
        if (score >= 0.70) return '#fbbf24'; // Amber
        return '#fb7185'; // Rose
    };

    const getSafetyBadgeStyle = () => {
        const colors = {
            green: { bg: 'rgba(5, 150, 105, 0.1)', border: 'rgba(5, 150, 105, 0.2)', text: 'var(--primary)' },
            yellow: { bg: 'rgba(245, 158, 11, 0.1)', border: 'rgba(245, 158, 11, 0.2)', text: '#f59e0b' },
            red: { bg: 'rgba(225, 29, 72, 0.1)', border: 'rgba(225, 29, 72, 0.2)', text: '#e11d48' }
        };
        const style = colors[safety_color] || colors.yellow;
        return {
            backgroundColor: style.bg,
            border: `1px solid ${style.border}`,
            color: style.text,
            padding: '0.4rem 1rem',
            borderRadius: '6px',
            fontWeight: '600',
            fontSize: '0.85rem',
            letterSpacing: '0.02em',
            textTransform: 'uppercase'
        };
    };

    return (
        <div className="card" style={{ height: '100%', margin: 0, display: 'flex', flexDirection: 'column' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '12px', marginBottom: '0.5rem' }}>
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" style={{ color: 'var(--primary)' }}><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path></svg>
                <h3 style={{ margin: 0, fontSize: '1.25rem', fontWeight: '600' }}>Clinical Trust & Safety</h3>
            </div>
            
            <p style={{ color: 'var(--text-muted)', marginBottom: '2rem', fontSize: '0.9rem', lineHeight: '1.5' }}>
                Holistic evaluation of ethical, robustness, and interpretability dimensions.
            </p>

            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '2.5rem', paddingBottom: '1.5rem', borderBottom: '1px solid var(--border-color)' }}>
                <div>
                    <div style={{ fontSize: '3.5rem', fontWeight: '800', lineHeight: 1, color: getColorForScore(overall_score), marginBottom: '4px' }}>
                        {(overall_score * 100).toFixed(1)}<span style={{ fontSize: '1.5rem', marginLeft: '2px' }}>%</span>
                    </div>
                    <div style={{ fontSize: '0.8rem', color: 'var(--text-dim)', fontWeight: '600', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Trust Score Index</div>
                </div>
                <div style={getSafetyBadgeStyle()}>
                    {safety_level}
                </div>
            </div>

            <div style={{ marginBottom: 'auto' }}>
                {component_scores && Object.entries(component_scores).map(([key, value]) => (
                    <div key={key} style={{ marginBottom: '1.25rem' }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.4rem' }}>
                            <span style={{ textTransform: 'capitalize', fontSize: '0.9rem', color: 'var(--text-main)', fontWeight: '500' }}>
                                {key.replace(/_/g, ' ')}
                            </span>
                            <span style={{ fontWeight: '600', fontSize: '0.9rem', color: getColorForScore(value) }}>
                                {(value * 100).toFixed(0)}%
                            </span>
                        </div>
                        <div style={{
                            width: '100%',
                            height: '6px',
                            backgroundColor: 'rgba(255,255,255,0.05)',
                            borderRadius: '3px',
                            overflow: 'hidden'
                        }}>
                            <div style={{
                                width: `${value * 100}%`,
                                height: '100%',
                                backgroundColor: getColorForScore(value),
                                transition: 'width 0.8s cubic-bezier(0.2, 0.8, 0.2, 1)'
                            }} />
                        </div>
                    </div>
                ))}
            </div>

            {recommendations && recommendations.length > 0 && (
                <div style={{
                    marginTop: '2rem',
                    backgroundColor: 'rgba(5, 150, 105, 0.05)',
                    padding: '1.25rem',
                    borderRadius: '8px',
                    border: '1px solid rgba(5, 150, 105, 0.15)',
                }}>
                    <h4 style={{ marginBottom: '0.75rem', fontSize: '0.9rem', color: 'var(--primary)', display: 'flex', alignItems: 'center', gap: '6px' }}>
                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M21 11.5a8.38 8.38 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.38 8.38 0 0 1-3.8-.9L3 21l1.9-5.7a8.38 8.38 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.38 8.38 0 0 1 3.8-.9h.5a8.48 8.48 0 0 1 8 8v.5z"></path></svg>
                        Clinical Recommendations
                    </h4>
                    <ul style={{ margin: 0, paddingLeft: '1.2rem', color: 'var(--text-muted)' }}>
                        {recommendations.map((rec, idx) => (
                            <li key={idx} style={{ marginBottom: '0.4rem', fontSize: '0.85rem', lineHeight: '1.5' }}>
                                {rec}
                            </li>
                        ))}
                    </ul>
                </div>
            )}
        </div>
    );
};

export default TrustSafetyScore;
