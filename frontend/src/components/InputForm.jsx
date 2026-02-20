import React, { useState } from 'react'
import './InputForm.css'

export default function InputForm({ onAnalyze, loading, onReset }) {
    const [headline, setHeadline] = useState('')
    const [articleBody, setArticleBody] = useState('')
    const [charCount, setCharCount] = useState(0)

    const handleBody = (e) => {
        setArticleBody(e.target.value)
        setCharCount(e.target.value.length)
    }

    const handleSubmit = (e) => {
        e.preventDefault()
        if (!headline.trim()) return
        onAnalyze({ headline, articleBody })
    }

    const handleReset = () => {
        setHeadline('')
        setArticleBody('')
        setCharCount(0)
        onReset()
    }

    const canSubmit = headline.trim().length > 0

    return (
        <form onSubmit={handleSubmit} className="input-form">
            <div className="form-header">
                <h2>Analyze Article</h2>
                <p className="form-subtitle">Enter a headline — article body is optional but improves accuracy</p>
            </div>

            <div className="input-group">
                <label className="input-label" htmlFor="headline-input">
                    Headline <span className="required-star">*</span>
                </label>
                <input
                    id="headline-input"
                    className="text-input"
                    type="text"
                    placeholder="Enter the news headline…"
                    value={headline}
                    onChange={(e) => setHeadline(e.target.value)}
                    maxLength={500}
                    autoFocus
                />
            </div>

            <div className="input-group body-group">
                <label className="input-label" htmlFor="body-input">
                    Article Body
                    <span className="optional-tag">optional</span>
                    <span className="char-count">{charCount.toLocaleString()} / 10,000</span>
                </label>
                <textarea
                    id="body-input"
                    className="textarea-input"
                    placeholder="Paste the full article body here for deeper analysis…"
                    value={articleBody}
                    onChange={handleBody}
                    rows={10}
                    maxLength={10000}
                />
                {!articleBody && (
                    <span className="body-hint">
                        💡 Headline-only mode uses web search + NLP signals
                    </span>
                )}
            </div>

            <div className="form-actions">
                <button
                    type="submit"
                    id="analyze-btn"
                    className="btn btn-primary"
                    disabled={loading || !canSubmit}
                    style={{ flex: 1 }}
                >
                    {loading ? <><span className="spinner" /> Analyzing…</> : <><span>🔍</span> Analyze Article</>}
                </button>
                <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={handleReset}
                    disabled={loading}
                >
                    Reset
                </button>
            </div>

            <div className="form-info">
                <span>🔒 Text is processed locally</span>
                <span>⚡ &lt;300ms latency</span>
                <span>🧠 LIME Explainability</span>
            </div>
        </form>
    )
}
