import React, { useState } from 'react'
import InputForm from './components/InputForm'
import ResultCard from './components/ResultCard'
import Header from './components/Header'
import './App.css'

const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000'

export default function App() {
    const [loading, setLoading] = useState(false)
    const [result, setResult] = useState(null)
    const [error, setError] = useState('')

    const handleAnalyze = async ({ headline, articleBody }) => {
        setLoading(true)
        setResult(null)
        setError('')

        try {
            const response = await fetch(`${API_BASE}/predict`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ headline, article_body: articleBody }),
            })

            if (!response.ok) {
                const err = await response.json()
                throw new Error(err.detail || `HTTP ${response.status}`)
            }

            const data = await response.json()
            setResult(data)
        } catch (e) {
            const msg = typeof e?.message === 'string'
                ? e.message
                : (e?.detail ? JSON.stringify(e.detail) : 'Something went wrong. Is the backend running?')
            setError(msg)
        } finally {
            setLoading(false)
        }
    }

    const handleReset = () => {
        setResult(null)
        setError('')
    }

    return (
        <div className="app-shell">
            <Header />
            <main className="app-main">
                <div className="app-grid">
                    <section className="panel input-panel glass-card">
                        <InputForm onAnalyze={handleAnalyze} loading={loading} onReset={handleReset} />
                    </section>

                    <section className="panel result-panel">
                        {!result && !loading && !error && (
                            <div className="empty-state glass-card">
                                <div className="empty-icon">🔍</div>
                                <h3>Awaiting Analysis</h3>
                                <p>Enter a news headline (and optionally the full article body),<br />then click <strong>Analyze</strong>.</p>
                            </div>
                        )}

                        {loading && (
                            <div className="loading-state glass-card">
                                <div className="spinner" style={{ width: 48, height: 48, borderWidth: 4 }} />
                                <h3>Analyzing Article…</h3>
                                <p>🌐 Searching the web · Running NLP pipeline · Building explanation</p>
                            </div>
                        )}

                        {error && (
                            <div className="error-state glass-card fade-in-up">
                                <div className="empty-icon">⚠️</div>
                                <h3>Error</h3>
                                <p>{error}</p>
                            </div>
                        )}

                        {result && !loading && (
                            <ResultCard result={result} />
                        )}
                    </section>
                </div>
            </main>
            <footer className="app-footer">
                <p>FakeGuard · Web-Search Powered Fake News Detector</p>
            </footer>
        </div>
    )
}
