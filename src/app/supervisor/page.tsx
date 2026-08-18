'use client'

import { useEffect, useState, useCallback } from 'react'
import { formatSydneyDateTime, formatSydneyTime } from '@/lib/datetime'
import { GroupTabs } from '@/components/GroupTabs'
import { TRADING_TABS } from '@/lib/navGroups'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

interface IBKRStatus {
  live_trading_enabled: boolean
  connection: {
    reachable: boolean
    authenticated: boolean
    paper_only: boolean
    account_id: string | null
    error: string | null
  }
  account: {
    equity: number | null
    daily_pnl: number | null
    num_positions: number | null
    currency: string | null
  } | null
  execution: {
    total_submitted: number
    total_approved: number
    total_rejected: number
    recent_executions: Array<{
      id: string
      symbol: string
      side: string
      quantity: number
      trading_mode: string
      safety_approved: boolean
      submitted_at: string
      latency_ms: number | null
      error_type: string | null
    }>
    safety_rejections: Array<{
      id: string
      symbol: string
      side: string
      quantity: number
      submitted_at: string
      violation_reason: string | null
    }>
  }
  reconciliation: {
    last_run_at: string | null
    last_run_status: string | null
    critical_mismatch_count: number
    warning_count: number
  }
  runner: {
    last_heartbeat_at: string | null
    status: string | null
    pnl_snapshot: number | null
    signals_last_tick: number
    days_active: number
  }
  kill_switch: {
    active: boolean
    activated_at: string | null
    reason: string | null
  }
}

function fmtM(n: number | undefined | null): string {
  if (n === undefined || n === null) return '—'
  if (Math.abs(n) >= 1_000_000) return `$${(n / 1_000_000).toFixed(3)}M`
  if (Math.abs(n) >= 1_000) return `$${(n / 1_000).toFixed(2)}K`
  return `$${n.toFixed(2)}`
}

function pnlColor(n: number | undefined | null): string {
  if (n == null) return 'text-gray-300'
  return n >= 0 ? 'text-emerald-400' : 'text-red-400'
}

function StatusDot({ ok, warn }: { ok: boolean; warn?: boolean }) {
  const color = warn ? 'bg-yellow-400' : ok ? 'bg-emerald-400' : 'bg-red-500'
  return <span className={`inline-block w-2 h-2 rounded-full mr-2 shrink-0 ${color}`} />
}

function Card({ title, children, className = '' }: { title: string; children: React.ReactNode; className?: string }) {
  return (
    <div className={`bg-gray-800 rounded-xl border border-gray-700 overflow-hidden ${className}`}>
      <div className="px-5 py-3 border-b border-gray-700">
        <h2 className="text-sm font-semibold text-gray-300">{title}</h2>
      </div>
      <div className="p-5">{children}</div>
    </div>
  )
}

function Row({ label, value, valueClass = 'text-gray-200' }: { label: string; value: React.ReactNode; valueClass?: string }) {
  return (
    <div className="flex items-center justify-between py-1.5 border-b border-gray-700/40 last:border-0 text-sm">
      <span className="text-gray-500">{label}</span>
      <span className={`font-medium ${valueClass}`}>{value}</span>
    </div>
  )
}

export default function SupervisorPage() {
  const [status, setStatus] = useState<IBKRStatus | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [lastRefresh, setLastRefresh] = useState('')

  const load = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const res = await fetch(`${API}/api/ibkr/status`)
      if (!res.ok) throw new Error(`HTTP ${res.status}`)
      setStatus(await res.json())
      setLastRefresh(formatSydneyTime(new Date()))
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    load()
    const t = setInterval(load, 30_000)
    return () => clearInterval(t)
  }, [load])

  const s = status

  return (
    <div className="p-6 space-y-6 max-w-7xl">
      <GroupTabs tabs={TRADING_TABS} />

      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-white">Supervisor Dashboard</h1>
          <p className="text-gray-400 text-sm mt-0.5">IBKR Paper Trading · Operational Status</p>
        </div>
        <div className="flex items-center gap-3">
          {lastRefresh && <span className="text-gray-600 text-xs">Updated {lastRefresh}</span>}
          <button
            onClick={load}
            disabled={loading}
            className="text-xs px-3 py-1.5 bg-gray-700 hover:bg-gray-600 disabled:opacity-50 text-gray-200 rounded-lg"
          >
            {loading ? 'Loading…' : 'Refresh'}
          </button>
        </div>
      </div>

      {/* Safety banner: live trading always disabled */}
      <div className="bg-gray-800 border border-gray-700 rounded-xl px-5 py-3 flex items-center gap-3">
        <span className="inline-block w-2 h-2 rounded-full bg-emerald-400 shrink-0" />
        <span className="text-emerald-300 font-medium text-sm">Live Trading Disabled</span>
        <span className="text-gray-500 text-sm ml-1">— system operates in PAPER mode only</span>
      </div>

      {error && (
        <div className="bg-red-950 border border-red-800 rounded-xl px-5 py-3 text-red-300 text-sm">
          API error: {error} — is the backend running at {API}?
        </div>
      )}

      {/* Kill switch */}
      {s?.kill_switch.active && (
        <div className="bg-red-950 border border-red-700 rounded-xl px-5 py-4 flex items-start gap-3">
          <span className="text-red-400 text-xl mt-0.5">⚠</span>
          <div>
            <p className="text-red-300 font-semibold">Kill Switch Active</p>
            {s.kill_switch.reason && <p className="text-red-400 text-sm mt-0.5">{s.kill_switch.reason}</p>}
            {s.kill_switch.activated_at && (
              <p className="text-gray-500 text-xs mt-1">
                Since {formatSydneyDateTime(s.kill_switch.activated_at)}
              </p>
            )}
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-5">

        {/* Connection */}
        <Card title="IBKR Connection">
          <Row
            label="Gateway"
            value={
              <span className="flex items-center">
                <StatusDot ok={s?.connection.reachable ?? false} />
                {s?.connection.reachable ? 'Reachable' : 'Unreachable'}
              </span>
            }
          />
          <Row
            label="Authenticated"
            value={
              <span className="flex items-center">
                <StatusDot ok={s?.connection.authenticated ?? false} />
                {s?.connection.authenticated ? 'Yes' : 'No'}
              </span>
            }
          />
          <Row
            label="Paper Only"
            value={
              <span className="flex items-center">
                <StatusDot ok={s?.connection.paper_only ?? true} />
                Always
              </span>
            }
          />
          <Row
            label="Account ID"
            value={
              <span className="font-mono text-xs">
                {s?.connection.account_id ?? '—'}
              </span>
            }
          />
          {s?.connection.error && (
            <p className="mt-2 text-red-400 text-xs">{s.connection.error}</p>
          )}
        </Card>

        {/* Account snapshot */}
        <Card title="Account Snapshot">
          <Row label="Net Liquidation" value={fmtM(s?.account?.equity)} />
          <Row
            label="Daily P&L"
            value={fmtM(s?.account?.daily_pnl)}
            valueClass={pnlColor(s?.account?.daily_pnl)}
          />
          <Row label="Open Positions" value={String(s?.account?.num_positions ?? '—')} />
          <Row label="Currency" value={s?.account?.currency ?? 'USD'} />
        </Card>

        {/* Runner heartbeat */}
        <Card title="Paper Runner">
          <Row
            label="Status"
            value={
              <span className="flex items-center">
                <StatusDot
                  ok={s?.runner.status === 'running'}
                  warn={s?.runner.status === 'kill_switch_active'}
                />
                {s?.runner.status ?? 'unknown'}
              </span>
            }
          />
          <Row
            label="Last Heartbeat"
            value={
              s?.runner.last_heartbeat_at
                ? formatSydneyTime(s.runner.last_heartbeat_at)
                : '—'
            }
          />
          <Row label="Days Active" value={String(s?.runner.days_active ?? 0)} />
          <Row label="PnL Snapshot" value={fmtM(s?.runner.pnl_snapshot)} />
          <Row label="Signals (last tick)" value={String(s?.runner.signals_last_tick ?? 0)} />
        </Card>

        {/* Execution stats */}
        <Card title="Execution Summary">
          <Row label="Total Submitted" value={String(s?.execution.total_submitted ?? 0)} />
          <Row label="Approved" value={String(s?.execution.total_approved ?? 0)} valueClass="text-emerald-400" />
          <Row label="Rejected (safety)" value={String(s?.execution.total_rejected ?? 0)} valueClass={s?.execution.total_rejected ? 'text-yellow-400' : 'text-gray-200'} />
        </Card>

        {/* Reconciliation */}
        <Card title="Reconciliation">
          <Row
            label="Last Run"
            value={
              s?.reconciliation.last_run_at
                ? formatSydneyDateTime(s.reconciliation.last_run_at)
                : 'Never'
            }
          />
          <Row
            label="Status"
            value={
              <span className="flex items-center">
                <StatusDot
                  ok={s?.reconciliation.last_run_status === 'ok'}
                  warn={s?.reconciliation.last_run_status === 'warnings'}
                />
                {s?.reconciliation.last_run_status ?? '—'}
              </span>
            }
          />
          <Row
            label="Critical Mismatches"
            value={String(s?.reconciliation.critical_mismatch_count ?? 0)}
            valueClass={s?.reconciliation.critical_mismatch_count ? 'text-red-400' : 'text-emerald-400'}
          />
          <Row
            label="Warnings"
            value={String(s?.reconciliation.warning_count ?? 0)}
            valueClass={s?.reconciliation.warning_count ? 'text-yellow-400' : 'text-gray-200'}
          />
        </Card>

        {/* Kill switch state */}
        <Card title="Kill Switch">
          <Row
            label="State"
            value={
              <span className="flex items-center">
                <StatusDot ok={!(s?.kill_switch.active ?? false)} />
                {s?.kill_switch.active ? 'ACTIVE' : 'Inactive'}
              </span>
            }
            valueClass={s?.kill_switch.active ? 'text-red-400' : 'text-emerald-400'}
          />
          <Row
            label="Activated At"
            value={
              s?.kill_switch.activated_at
                ? formatSydneyDateTime(s.kill_switch.activated_at)
                : '—'
            }
          />
          <Row label="Reason" value={s?.kill_switch.reason ?? '—'} />
        </Card>
      </div>

      {/* Recent executions */}
      <div className="bg-gray-800 rounded-xl border border-gray-700 overflow-hidden">
        <div className="px-5 py-3 border-b border-gray-700">
          <h2 className="text-sm font-semibold text-gray-300">
            Recent Executions
            <span className="ml-2 text-gray-500 font-normal">
              ({s?.execution.recent_executions?.length ?? 0})
            </span>
          </h2>
        </div>
        {!s?.execution.recent_executions?.length ? (
          <div className="p-8 text-center text-gray-500 text-sm">No executions recorded yet</div>
        ) : (
          <table className="w-full text-xs">
            <thead className="border-b border-gray-700">
              <tr className="text-gray-500">
                <th className="text-left p-3 font-medium">Time</th>
                <th className="text-left p-3 font-medium">Symbol</th>
                <th className="text-left p-3 font-medium">Side</th>
                <th className="text-right p-3 font-medium">Qty</th>
                <th className="text-left p-3 font-medium">Mode</th>
                <th className="text-left p-3 font-medium">Safety</th>
                <th className="text-right p-3 font-medium">Latency</th>
                <th className="text-left p-3 font-medium">Error</th>
              </tr>
            </thead>
            <tbody>
              {s.execution.recent_executions.map(e => (
                <tr key={e.id} className="border-b border-gray-700/50 hover:bg-gray-700/30">
                  <td className="p-3 text-gray-500">
                    {formatSydneyTime(e.submitted_at)}
                  </td>
                  <td className="p-3 font-mono font-bold text-white">{e.symbol}</td>
                  <td className="p-3">
                    <span className={`px-2 py-0.5 rounded font-medium ${
                      e.side === 'buy' ? 'bg-emerald-800 text-emerald-200' : 'bg-red-900 text-red-200'
                    }`}>
                      {e.side.toUpperCase()}
                    </span>
                  </td>
                  <td className="p-3 text-right text-gray-300">{e.quantity}</td>
                  <td className="p-3 text-gray-400">{e.trading_mode}</td>
                  <td className="p-3">
                    <span className={`px-2 py-0.5 rounded font-medium ${
                      e.safety_approved
                        ? 'bg-emerald-900 text-emerald-300'
                        : 'bg-red-900 text-red-300'
                    }`}>
                      {e.safety_approved ? 'Approved' : 'Rejected'}
                    </span>
                  </td>
                  <td className="p-3 text-right text-gray-400">
                    {e.latency_ms != null ? `${e.latency_ms}ms` : '—'}
                  </td>
                  <td className="p-3 text-gray-500">{e.error_type ?? '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      {/* Safety rejections */}
      {!!s?.execution.safety_rejections?.length && (
        <div className="bg-gray-800 rounded-xl border border-yellow-800/50 overflow-hidden">
          <div className="px-5 py-3 border-b border-yellow-800/40">
            <h2 className="text-sm font-semibold text-yellow-300">
              Safety Rejections
              <span className="ml-2 text-gray-500 font-normal">
                ({s.execution.safety_rejections.length})
              </span>
            </h2>
          </div>
          <table className="w-full text-xs">
            <thead className="border-b border-gray-700">
              <tr className="text-gray-500">
                <th className="text-left p-3 font-medium">Time</th>
                <th className="text-left p-3 font-medium">Symbol</th>
                <th className="text-left p-3 font-medium">Side</th>
                <th className="text-right p-3 font-medium">Qty</th>
                <th className="text-left p-3 font-medium">Reason</th>
              </tr>
            </thead>
            <tbody>
              {s.execution.safety_rejections.map(r => (
                <tr key={r.id} className="border-b border-gray-700/50 hover:bg-gray-700/30">
                  <td className="p-3 text-gray-500">
                    {formatSydneyTime(r.submitted_at)}
                  </td>
                  <td className="p-3 font-mono font-bold text-white">{r.symbol}</td>
                  <td className="p-3">
                    <span className={`px-2 py-0.5 rounded font-medium ${
                      r.side === 'buy' ? 'bg-emerald-800 text-emerald-200' : 'bg-red-900 text-red-200'
                    }`}>
                      {r.side.toUpperCase()}
                    </span>
                  </td>
                  <td className="p-3 text-right text-gray-300">{r.quantity}</td>
                  <td className="p-3 text-yellow-400">{r.violation_reason ?? '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

    </div>
  )
}
