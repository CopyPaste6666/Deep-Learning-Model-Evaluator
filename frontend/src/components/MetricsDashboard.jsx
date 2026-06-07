import React from 'react';

const MetricsDashboard = ({ performanceMetrics, visualizations }) => {
    if (!performanceMetrics) return null;

    const formatMetricName = (name) => {
        return name.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
    };

    const formatMetricValue = (value) => {
        if (value === null || value === undefined) return 'N/A';
        if (typeof value === 'number') {
            return value.toFixed(4);
        }
        return value;
    };

    const getMetricColor = (value) => {
        if (value === null || value === undefined) return 'var(--text-muted)';
        if (value >= 0.9) return 'var(--primary)'; // Emerald
        if (value >= 0.75) return '#0ea5e9'; // Cool blue
        if (value >= 0.6) return '#fbbf24'; // Amber
        return '#fb7185'; // Rose
    };

    return (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '2rem' }}>
            {/* Performance Metrics Quick Stats */}
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))', gap: '1rem' }}>
                {Object.entries(performanceMetrics).map(([key, value]) => (
                    <div key={key} style={{ 
                        background: 'rgba(255,255,255,0.02)', 
                        border: '1px solid var(--border-hover)', 
                        borderRadius: '6px', 
                        padding: '1rem', 
                        textAlign: 'center' 
                    }}>
                        <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: '0.25rem', fontWeight: '500' }}>
                            {formatMetricName(key)}
                        </div>
                        <div style={{
                            fontSize: '1.5rem',
                            fontWeight: '700',
                            color: getMetricColor(value),
                            letterSpacing: '0.02em'
                        }}>
                            {formatMetricValue(value)}
                        </div>
                    </div>
                ))}
            </div>

            {/* Visualization Images */}
            {visualizations && (
                <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr) minmax(0, 1fr)', gap: '1.5rem' }}>
                    {/* ROC Curve */}
                    {visualizations.roc_curve && (
                        <div>
                            <h4 style={{ fontSize: '0.9rem', color: 'var(--text-main)', marginBottom: '0.5rem', fontWeight: '500' }}>ROC / AUC Curve</h4>
                            <div style={{ border: '1px solid var(--border-color)', borderRadius: '8px', overflow: 'hidden' }}>
                                <img
                                    src={`http://localhost:8000/reports/${visualizations.roc_curve}`}
                                    alt="ROC Curve"
                                    style={{ width: '100%', display: 'block', background: '#fff' }}
                                />
                            </div>
                        </div>
                    )}

                    {/* Calibration Curve */}
                    {visualizations.calibration_curve && (
                        <div>
                            <h4 style={{ fontSize: '0.9rem', color: 'var(--text-main)', marginBottom: '0.5rem', fontWeight: '500' }}>Calibration Plot</h4>
                            <div style={{ border: '1px solid var(--border-color)', borderRadius: '8px', overflow: 'hidden' }}>
                                <img
                                    src={`http://localhost:8000/reports/${visualizations.calibration_curve}`}
                                    alt="Calibration Curve"
                                    style={{ width: '100%', display: 'block', background: '#fff' }}
                                />
                            </div>
                        </div>
                    )}
                    
                    {/* Confusion Matrix */}
                    {visualizations.confusion_matrix && (
                        <div style={{ gridColumn: '1 / -1' }}>
                            <h4 style={{ fontSize: '0.9rem', color: 'var(--text-main)', marginBottom: '0.5rem', fontWeight: '500' }}>Confusion Matrix</h4>
                            <div style={{ border: '1px solid var(--border-color)', borderRadius: '8px', overflow: 'hidden' }}>
                                <img
                                    src={`http://localhost:8000/reports/${visualizations.confusion_matrix}`}
                                    alt="Confusion Matrix"
                                    style={{ width: '100%', maxWidth: '500px', margin: '0 auto', display: 'block', background: '#fff' }}
                                />
                            </div>
                        </div>
                    )}
                </div>
            )}
        </div>
    );
};

export default MetricsDashboard;
