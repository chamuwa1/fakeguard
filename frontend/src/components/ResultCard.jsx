import React, { useState } from 'react'
import {
    Chart as ChartJS,
    CategoryScale,
    LinearScale,
    BarElement,
    Tooltip,
    Legend,
} from 'chart.js'
import { Bar } from 'react-chartjs-2'
import ExplanationView from './ExplanationView'
import './ResultCard.css'

ChartJS.register(CategoryScale, LinearScale, BarElement, Tooltip, Legend)

const LABEL_CONFIG = {
    FAKE: {
        emoji: '🚨',
        badgeClass: 'badge-fake',
        pulseClass: 'pulse-fake',
        progressClass: 'fake',
        color: '#ff4d6d',
        bg: 'rgba(255,77,109,0.06)',
        border: 'rgba(255,77,109,0.2)',
        message: 'This article shows strong indicators of misinformation.',
    },
    REAL: {
        emoji: '✅',
        badgeClass: 'badge-real',
        pulseClass: 'pulse-real',
        progressClass: 'real',
        color: '#06d6a0',
        bg: 'rgba(6,214,160,0.06)',
        border: 'rgba(6,214,160,0.2)',
        message: 'This article appears to be credible and factual.',
    },
    UNVERIFIED: {
        emoji: '❓',
        badgeClass: 'badge-unverified',
        pulseClass: 'pulse-unverified',
        progressClass: 'unverified',
        color: '#f8b400',
        bg: 'rgba(248,180,0,0.06)',
        border: 'rgba(248,180,0,0.2)',
        message: 'Could not verify this claim — no credible sources found online. Treat with caution.',
    },
}

const WEB_VERDICT_CONFIG = {
    LIKELY_REAL: { icon: '🌐✅', label: 'Corroborated Online', color: '#06d6a0', bg: 'rgba(6,214,160,0.08)' },
    LIKELY_FAKE: { icon: '🌐🚨', label: 'Disputed / No Coverage', color: '#ff4d6d', bg: 'rgba(255,77,109,0.08)' },
    UNCERTAIN: { icon: '🌐❓', label: 'Inconclusive Search', color: '#f8b400', bg: 'rgba(248,180,0,0.08)' },
}

function WebEvidencePanel({ web }) {
    const [expanded, setExpanded] = useState(true)
    if (!web) return null

    const cfg = WEB_VERDICT_CONFIG[web.web_verdict] || WEB_VERDICT_CONFIG.UNCERTAIN
    const credibleSources = web.sources?.filter(s => s.credible) || []
    const fakeSources = web.sources?.filter(s => s.known_fake_site) || []
    const factCheckSrcs = web.sources?.filter(s => s.fact_check_site) || []

    return (
        <div className="web-evidence-panel" style={{ background: cfg.bg, borderColor: cfg.color + '44' }}>
            <div className="web-evidence-header">
                <span className="web-verdict-icon">{cfg.icon}</span>
                <div className="web-verdict-text">
                    <div className="web-verdict-label" style={{ color: cfg.color }}>{cfg.label}</div>
                    <div className="web-verdict-summary">{web.summary}</div>
                </div>
                <div className="web-confidence-badge" style={{ background: cfg.color + '22', color: cfg.color }}>
                    {web.web_confidence?.toFixed ? web.web_confidence.toFixed(1) : web.web_confidence}%
                </div>
            </div>

            {web.sources?.length > 0 && (
                <div className="web-sources-section">
                    <div className="web-sources-stats">
                        {credibleSources.length > 0 && (
                            <span className="stat-chip stat-credible">✅ {credibleSources.length} credible</span>
                        )}
                        {factCheckSrcs.length > 0 && (
                            <span className="stat-chip stat-factcheck">🔍 {factCheckSrcs.length} fact-check</span>
                        )}
                        {fakeSources.length > 0 && (
                            <span className="stat-chip stat-fake">⚠️ {fakeSources.length} dubious</span>
                        )}
                        <button
                            className="toggle-sources-btn"
                            onClick={() => setExpanded(e => !e)}
                        >
                            {expanded ? 'Hide' : 'Show'} {web.sources.length} sources {expanded ? '▲' : '▼'}
                        </button>
                    </div>

                    {expanded && (
                        <div className="sources-list">
                            {web.sources.map((s, i) => (
                                <a
                                    key={i}
                                    href={s.url}
                                    target="_blank"
                                    rel="noopener noreferrer"
                                    className={`source-item ${s.credible ? 'source-credible' : ''} ${s.known_fake_site ? 'source-fake' : ''} ${s.fact_check_site ? 'source-factcheck' : ''}`}
                                >
                                    <div className="source-domain">
                                        {s.credible && <span className="source-badge badge-credible">✅</span>}
                                        {s.fact_check_site && <span className="source-badge badge-fc">🔍</span>}
                                        {s.known_fake_site && <span className="source-badge badge-dubious">⚠️</span>}
                                        {s.domain}
                                    </div>
                                    <div className="source-title">{s.title}</div>
                                    {s.snippet && <div className="source-snippet">{s.snippet}</div>}
                                </a>
                            ))}
                        </div>
                    )}
                </div>
            )}
        </div>
    )
}

export default function ResultCard({ result }) {
    const cfg = LABEL_CONFIG[result.prediction] || LABEL_CONFIG.REAL
    const prob = result.probabilities || {}

    const chartData = {
        labels: ['REAL', 'FAKE'],
        datasets: [
            {
                label: 'Probability (%)',
                data: [prob.REAL ?? 0, prob.FAKE ?? 0],
                backgroundColor: ['rgba(6,214,160,0.6)', 'rgba(255,77,109,0.6)'],
                borderColor: ['#06d6a0', '#ff4d6d'],
                borderWidth: 2,
                borderRadius: 8,
            },
        ],
    }

    const chartOptions = {
        responsive: true,
        plugins: {
            legend: { display: false },
            tooltip: {
                callbacks: {
                    label: (ctx) => ` ${ctx.raw.toFixed(1)}%`,
                },
            },
        },
        scales: {
            y: {
                min: 0,
                max: 100,
                ticks: { color: '#8b96b8', callback: (v) => `${v}%` },
                grid: { color: 'rgba(255,255,255,0.04)' },
            },
            x: {
                ticks: { color: '#8b96b8' },
                grid: { display: false },
            },
        },
    }

    return (
        <div className="result-card glass-card fade-in-up" style={{ '--result-bg': cfg.bg, '--result-border': cfg.border }}>
            {/* Header */}
            <div className={`result-header ${cfg.pulseClass}`}>
                <div className="result-verdict">
                    <span className="verdict-emoji">{cfg.emoji}</span>
                    <div>
                        <div className="verdict-label">Verdict</div>
                        <div className={`badge ${cfg.badgeClass}`} style={{ fontSize: '1rem', padding: '6px 18px' }}>
                            {result.prediction}
                        </div>
                    </div>
                </div>
                <div className="result-confidence">
                    <div className="confidence-label">Confidence</div>
                    <div className="confidence-value" style={{ color: cfg.color }}>
                        {result.confidence?.toFixed(1)}%
                    </div>
                </div>
            </div>

            <p className="result-message">{cfg.message}</p>

            {/* Web Evidence — PRIMARY signal */}
            {result.web_evidence && (
                <>
                    <div className="section-label">🌐 Web Fact-Check (Primary Signal)</div>
                    <WebEvidencePanel web={result.web_evidence} />
                    <div className="divider" />
                </>
            )}

            {/* Confidence bar */}
            <div className="section-label">Overall Confidence</div>
            <div className="progress-bar-track">
                <div
                    className={`progress-bar-fill ${cfg.progressClass}`}
                    style={{ width: `${result.confidence || 0}%` }}
                />
            </div>
            <div className="progress-labels">
                <span>0%</span>
                <span style={{ color: cfg.color, fontWeight: 700 }}>{result.confidence?.toFixed(1)}%</span>
                <span>100%</span>
            </div>

            <div className="divider" />

            {/* Probability chart */}
            <div className="section-label">Probability Distribution</div>
            <div className="chart-wrapper">
                <Bar data={chartData} options={chartOptions} />
            </div>

            <div className="divider" />

            {/* Explanation */}
            <ExplanationView
                topWords={result.top_influencing_words || []}
                detail={result.explanation_detail || []}
                method={result.explanation_method}
                prediction={result.prediction}
            />

            {/* Model info */}
            <div className="result-meta">
                <span>Model: v{result.model_version}</span>
                <span>Method: Web + {result.explanation_method}</span>
            </div>
        </div>
    )
}
