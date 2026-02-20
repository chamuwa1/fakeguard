import React from 'react'

export default function Header() {
    return (
        <header className="app-header">
            <div className="header-brand">
                <div className="header-logo">🛡️</div>
                <div>
                    <div className="header-title gradient-text">FakeGuard</div>
                    <div className="header-subtitle">AI-Powered Fake News Detection</div>
                </div>
            </div>
            <div className="header-status">
                <span className="status-dot" />
                <span>Model Online</span>
                <span style={{ marginLeft: 16, color: 'var(--text-muted)' }}>v1.0.0</span>
            </div>
        </header>
    )
}
