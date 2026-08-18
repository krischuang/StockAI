'use client'

import { useEffect, useState } from 'react'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

interface Status {
  status: string
  trading_halted: boolean
  halt_reason: string | null
  last_backtest: string | null
  last_factor_update: string | null
}

function Card({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="bg-gray-900 border border-gray-800 rounded-xl p-5">
      <h2 className="text-sm font-semibold text-gray-300 mb-3">{title}</h2>
      {children}
    </div>
  )
}

function Row({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex items-center justify-between py-1.5 border-b border-gray-800/60 last:border-0">
      <span className="text-gray-500 text-xs">{label}</span>
      <span className="text-gray-200 text-xs font-mono">{value}</span>
    </div>
  )
}

export default function SettingsPage() {
  const [status, setStatus] = useState<Status | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    fetch(`${API}/api/status`)
      .then(r => r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`)))
      .then(setStatus)
      .catch(e => setError(e.message))
  }, [])

  return (
    <div className="p-6 space-y-6 max-w-4xl">
      <div>
        <h1 className="text-2xl font-bold text-white">Settings</h1>
        <p className="text-gray-500 text-sm mt-0.5">Platform status, environment, and configuration reference</p>
      </div>

      <Card title="System Status">
        {error && (
          <div className="text-red-400 text-xs mb-2">API error: {error} — is the backend running at {API}?</div>
        )}
        {!status && !error && <div className="text-gray-600 text-xs">Loading…</div>}
        {status && (
          <div>
            <Row label="Platform" value={status.status} />
            <Row
              label="Trading halted"
              value={status.trading_halted ? `Yes — ${status.halt_reason ?? 'unspecified'}` : 'No'}
            />
            <Row label="Last backtest run" value={status.last_backtest ?? '—'} />
            <Row label="Last factor update" value={status.last_factor_update ?? '—'} />
          </div>
        )}
      </Card>

      <Card title="Dashboard Environment">
        <Row label="NEXT_PUBLIC_API_URL" value={API} />
        <p className="text-gray-600 text-xs mt-2">
          Set at build time — the dashboard must be rebuilt after changing this value.
        </p>
      </Card>

      <Card title="Provider & Broker Configuration">
        <p className="text-gray-500 text-xs mb-3">
          IBKR and other broker credentials are never exposed to the browser. They&apos;re configured
          server-side via <code className="text-gray-400">deploy/.env</code> and read by the API process.
        </p>
        <Row label="IBKR_GATEWAY_URL" value="server-side only" />
        <Row label="IBKR_ACCOUNT_ID" value="server-side only" />
        <Row label="IBKR_SYNC_INTERVAL_SECONDS" value="server-side only" />
      </Card>

      <Card title="Risk & Governance Thresholds">
        <p className="text-gray-500 text-xs">
          Position limits, drawdown thresholds, and governance rules are defined in{' '}
          <code className="text-gray-400">backend/quant_platform/config.yaml</code> (risk and governance
          sections). Live values for the current portfolio are visible on the{' '}
          <a href="/portfolio-risk" className="text-blue-400 hover:underline">Portfolio → Risk</a> tab.
        </p>
      </Card>
    </div>
  )
}
