import React, { useState } from 'react'
import './ExplanationView.css'

export default function ExplanationView({ topWords, detail, method, prediction }) {
    const [expanded, setExpanded] = useState(false)

    if (!topWords || topWords.length === 0) {
        return (
            <div className="explanation-empty">
                <span>No explanation available for this prediction</span>
            </div>
        )
    }

    const isFake = prediction === 'FAKE'

    // Get score for word from detail
    const getScore = (word) => {
        const d = detail.find((item) => (item.word || '') === word)
        if (!d) return null
        return d.weight ?? d.shap_value ?? d.attention_weight ?? null
    }

    return (
        <div className="explanation-view">
            <div className="explanation-header">
                <div>
                    <div className="section-label">Top Influencing Words</div>
                    <div className="explanation-method">via {method || 'LIME'}</div>
                </div>
                <button className="toggle-btn" onClick={() => setExpanded(!expanded)}>
                    {expanded ? 'Show less' : 'Show scores'}
                </button>
            </div>

            <div className="word-chips">
                {topWords.map((word, idx) => {
                    const score = getScore(word)
                    const isNegative = score !== null && score < 0
                    return (
                        <span key={idx} className={`word-chip ${isNegative ? 'negative' : ''}`} title={score !== null ? `Score: ${score.toFixed(4)}` : undefined}>
                            {word}
                            {expanded && score !== null && (
                                <span className="chip-score">{score > 0 ? '+' : ''}{score.toFixed(3)}</span>
                            )}
                        </span>
                    )
                })}
            </div>

            {isFake && (
                <div className="fake-warning">
                    <span>🔴</span>
                    <span>
                        These words strongly correlate with misinformation patterns in our training data.
                        Always verify from authoritative sources.
                    </span>
                </div>
            )}

            {!isFake && (
                <div className="real-note">
                    <span>🟢</span>
                    <span>These terms are associated with factual, evidence-based reporting.</span>
                </div>
            )}
        </div>
    )
}
