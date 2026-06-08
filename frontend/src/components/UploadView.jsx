import React, { useState } from 'react';

const UploadView = ({ onUploadSuccess }) => {
    const [modelFile, setModelFile] = useState(null);
    const [datasetFile, setDatasetFile] = useState(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState('');

    const handleUpload = async () => {
        if (!modelFile || !datasetFile) {
            setError('Please select both a model and a dataset.');
            return;
        }

        setLoading(true);
        setError('');

        const formData = new FormData();
        formData.append('model', modelFile);
        formData.append('dataset', datasetFile);

        try {
            const response = await fetch('http://localhost:8000/upload', {
                method: 'POST',
                body: formData,
            });

            if (!response.ok) {
                const errData = await response.json().catch(() => ({}));
                throw new Error(errData.detail || 'Upload failed');
            }

            const data = await response.json();
            onUploadSuccess(data.results);
        } catch (err) {
            setError(err.message || 'Failed to securely connect to validation engine. Ensure local instance is running.');
            console.error(err);
        } finally {
            setLoading(false);
        }
    };

    return (
        <div className="fade-in">
            <div className="card">
                <div>
                    <h2 style={{ fontSize: '1.5rem', marginBottom: '0.25rem', fontWeight: '600' }}>Upload Assets for Validation</h2>
                    <p style={{ color: 'var(--text-muted)', marginBottom: '2rem', fontSize: '0.95rem' }}>
                        All analysis is strictly local. No data leaves your machine.
                    </p>

                    <div className="grid" style={{ gap: '1rem' }}>
                        <div className="upload-zone" onClick={() => document.getElementById('modelInput').click()}>
                            <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" style={{ marginBottom: '1rem', color: 'var(--text-muted)' }}><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"></path><polyline points="3.27 6.96 12 12.01 20.73 6.96"></polyline><line x1="12" y1="22.08" x2="12" y2="12"></line></svg>
                            <h3 style={{ margin: '0 0 0.25rem 0', fontSize: '1.05rem', fontWeight: '600' }}>Neural Network Weights</h3>
                            <p style={{ color: 'var(--text-dim)', fontSize: '0.85rem', margin: 0, textAlign: 'center' }}>
                                {modelFile ? <span style={{ color: 'var(--primary)', fontWeight: '500' }}>{modelFile.name}</span> : '.h5, .pt, .onnx (Max 50MB)'}
                            </p>
                            <input
                                id="modelInput"
                                type="file"
                                onChange={(e) => setModelFile(e.target.files[0])}
                            />
                        </div>

                        <div className="upload-zone" onClick={() => document.getElementById('datasetInput').click()}>
                            <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" style={{ marginBottom: '1rem', color: 'var(--text-muted)' }}><line x1="18" y1="20" x2="18" y2="10"></line><line x1="12" y1="20" x2="12" y2="4"></line><line x1="6" y1="20" x2="6" y2="14"></line></svg>
                            <h3 style={{ margin: '0 0 0.25rem 0', fontSize: '1.05rem', fontWeight: '600' }}>Clinical Test Cohort</h3>
                            <p style={{ color: 'var(--text-dim)', fontSize: '0.85rem', margin: 0, textAlign: 'center' }}>
                                {datasetFile ? <span style={{ color: 'var(--primary)', fontWeight: '500' }}>{datasetFile.name}</span> : 'Images zip or .csv (Max 100MB)'}
                            </p>
                            <input
                                id="datasetInput"
                                type="file"
                                onChange={(e) => setDatasetFile(e.target.files[0])}
                            />
                        </div>
                    </div>

                    {error && (
                        <div className="fade-in" style={{ 
                            background: 'rgba(239, 68, 68, 0.05)', 
                            border: '1px solid rgba(239, 68, 68, 0.15)',
                            color: 'var(--danger)', 
                            padding: '0.75rem 1rem', 
                            borderRadius: '8px',
                            marginTop: '1.5rem',
                            fontSize: '0.9rem',
                            display: 'flex', alignItems: 'center', gap: '8px'
                        }}>
                            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="8" x2="12" y2="12"></line><line x1="12" y1="16" x2="12.01" y2="16"></line></svg> {error}
                        </div>
                    )}

                    <div style={{ marginTop: '2rem', display: 'flex', justifyContent: 'flex-end' }}>
                        <button
                            className="primary"
                            onClick={handleUpload}
                            disabled={loading || !modelFile || !datasetFile}
                            style={{ 
                                padding: '0.8rem 1.5rem',
                                minWidth: '180px'
                            }}
                        >
                            {loading ? (
                                <>
                                    <span style={{ 
                                        display: 'inline-block', 
                                        width: '14px', height: '14px', 
                                        border: '2px solid rgba(255,255,255,0.3)', 
                                        borderTopColor: '#fff', 
                                        borderRadius: '50%',
                                        animation: 'spin 1s linear infinite' 
                                    }} />
                                    Analyzing...
                                </>
                            ) : (
                                <>
                                    Run Validation Suite
                                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><line x1="5" y1="12" x2="19" y2="12"></line><polyline points="12 5 19 12 12 19"></polyline></svg>
                                </>
                            )}
                        </button>
                    </div>
                </div>
            </div>
            
            <style>{`
                @keyframes spin {
                    to { transform: rotate(360deg); }
                }
            `}</style>
        </div>
    );
};

export default UploadView;
