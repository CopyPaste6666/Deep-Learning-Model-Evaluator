import React, { useState } from 'react';

const SHAPViewer = ({ shapFiles, predictions }) => {
    const [currentIndex, setCurrentIndex] = useState(0);

    if (!shapFiles || shapFiles.length === 0) {
        return null;
    }

    const handlePrevious = () => {
        setCurrentIndex((prev) => (prev > 0 ? prev - 1 : shapFiles.length - 1));
    };

    const handleNext = () => {
        setCurrentIndex((prev) => (prev < shapFiles.length - 1 ? prev + 1 : 0));
    };

    // Get prediction for current sample
    const currentPrediction = predictions && predictions[currentIndex];
    const isPositive = currentPrediction?.prediction?.toLowerCase().includes('positive');

    // Clean Rose/Emerald Medical palette
    const riskColor = isPositive ? '#fb7185' : 'var(--primary)'; // Rose or Emerald
    const bgGlow = isPositive ? 'rgba(251, 113, 133, 0.05)' : 'rgba(5, 150, 105, 0.05)';
    const borderColor = isPositive ? 'rgba(251, 113, 133, 0.2)' : 'rgba(5, 150, 105, 0.2)';

    return (
        <div className="card" style={{ margin: 0 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '12px', marginBottom: '0.5rem' }}>
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" style={{ color: 'var(--text-muted)' }}><polygon points="12 2 2 7 12 12 22 7 12 2"></polygon><polyline points="2 17 12 22 22 17"></polyline><polyline points="2 12 12 17 22 12"></polyline></svg>
                <h3 style={{ margin: 0, fontSize: '1.25rem', fontWeight: '600' }}>Model Fairness (SHAP Values)</h3>
            </div>
            
            <p style={{ color: 'var(--text-muted)', marginBottom: '1.5rem', fontSize: '0.9rem' }}>
                Pixel-level feature attribution showing exactly which pixels increased or decreased the model's confidence.
            </p>

            <div style={{ position: 'relative', marginBottom: '1.5rem', border: '1px solid var(--border-color)', borderRadius: '8px', overflow: 'hidden', background: '#000' }}>
                <img
                    src={`http://localhost:8000/reports/${shapFiles[currentIndex]}`}
                    alt={`SHAP visualization ${currentIndex + 1}`}
                    style={{ width: '100%', display: 'block' }}
                />

                {shapFiles.length > 1 && (
                    <>
                        <button
                            onClick={handlePrevious}
                            style={{
                                position: 'absolute', left: '16px', top: '50%', transform: 'translateY(-50%)',
                                backgroundColor: 'rgba(0, 0, 0, 0.7)', backdropFilter: 'blur(4px)',
                                color: 'white', border: '1px solid rgba(255,255,255,0.1)', borderRadius: '50%',
                                width: '36px', height: '36px', display: 'flex', alignItems: 'center', justifyContent: 'center',
                                cursor: 'pointer', padding: 0
                            }}
                        >
                            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><polyline points="15 18 9 12 15 6"></polyline></svg>
                        </button>
                        <button
                            onClick={handleNext}
                            style={{
                                position: 'absolute', right: '16px', top: '50%', transform: 'translateY(-50%)',
                                backgroundColor: 'rgba(0, 0, 0, 0.7)', backdropFilter: 'blur(4px)',
                                color: 'white', border: '1px solid rgba(255,255,255,0.1)', borderRadius: '50%',
                                width: '36px', height: '36px', display: 'flex', alignItems: 'center', justifyContent: 'center',
                                cursor: 'pointer', padding: 0
                            }}
                        >
                            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><polyline points="9 18 15 12 9 6"></polyline></svg>
                        </button>
                    </>
                )}
            </div>

            {/* Prediction Result Banner */}
            {currentPrediction && (
                <div style={{
                    display: 'flex', alignItems: 'center', justifyContent: 'space-between',
                    padding: '1rem 1.5rem', borderRadius: '8px', marginBottom: '1.5rem',
                    background: bgGlow, border: `1px solid ${borderColor}`,
                }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
                        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', color: riskColor }}>
                            {isPositive ? (
                                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>
                            ) : (
                                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path><polyline points="22 4 12 14.01 9 11.01"></polyline></svg>
                            )}
                        </div>
                        <div>
                            <div style={{ fontWeight: '600', fontSize: '1.05rem', color: riskColor, letterSpacing: '0.02em', textTransform: 'uppercase' }}>
                                {currentPrediction.prediction}
                            </div>
                            <div style={{ color: 'var(--text-muted)', fontSize: '0.85rem', marginTop: '2px' }}>
                                Classifier Prediction | Cohort Sample {currentIndex + 1}
                            </div>
                        </div>
                    </div>
                    <div style={{ textAlign: 'right' }}>
                        <div style={{ fontSize: '1.5rem', fontWeight: '800', color: riskColor, letterSpacing: '0.02em' }}>
                            {(currentPrediction.confidence * 100).toFixed(0)}%
                        </div>
                        <div style={{ color: 'var(--text-dim)', fontSize: '0.75rem', textTransform: 'uppercase', letterSpacing: '0.05em', fontWeight: '600' }}>
                            Confidence
                        </div>
                    </div>
                </div>
            )}

            <div style={{ textAlign: 'center', color: 'var(--text-dim)', fontSize: '0.85rem', fontWeight: '500' }}>
                Sample {currentIndex + 1} of {shapFiles.length}
            </div>
        </div>
    );
};

export default SHAPViewer;
