'use client'

import { useState, useEffect, useCallback } from 'react'
import Link from 'next/link'
import { formatSydneyTime } from '@/lib/datetime'
import { GroupTabs } from '@/components/GroupTabs'
import { TRADING_TABS } from '@/lib/navGroups'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

interface LiveStrategy {
  id: string
  name: string
  type: string
  status: string
  allocation_pct: number
  sharpe: number | null
  cagr: number | null
  max_drawdown: number | null
  live_start_date: string | null
  paused_reason: string | null
  win_rate: number | null
  max_drawdown_pct_limit: number
  min_sharpe_limit: number
}

interface Overview {
  pipeline: Record<string, number>
  total_strategies: number
  live_allocation_pct: number
}

interface LastRun {
  status: 'never' | 'running' | 'ok' | 'error'
  output: string
  error: string
  finished_at: string | null
}

function pct(v: number | null, dec = 1): string {
  if (v == null) return '—'
  return `${(v * 100).toFixed(dec)}%`
}

function fix2(v: number | null): string {
  if (v == null) return '—'
  return v.toFixed(2)
}

function daysSince(dateStr: string | null): string {
  if (!dateStr) return '—'
  const days = Math.floor((Date.now() - new Date(dateStr).getTime()) / 86400000)
  if (days === 0) return 'today'
  if (days === 1) return '1 day'
  return `${days} days`
}

function fmtTime(iso: string | null): string {
  if (!iso) return ''
  return formatSydneyTime(iso, { hour: '2-digit', minute: '2-digit', second: '2-digit' })
}

function StatusDot({ on }: { on: boolean }) {
  return (
    <span className="relative flex h-2.5 w-2.5">
      {on && <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75" />}
      <span className={`relative inline-flex rounded-full h-2.5 w-2.5 ${on ? 'bg-emerald-500' : 'bg-gray-600'}`} />
    </span>
  )
}

export default function LiveTradingPage() {
  const [strategies, setStrategies] = useState<LiveStrategy[]>([])
  const [overview, setOverview] = useState<Overview | null>(null)
  const [traderRunning, setTraderRunning] = useState(false)
  const [lastRun, setLastRun] = useState<LastRun>({ status: 'never', output: '', error: '', finished_at: null })
  const [showLog, setShowLog] = useState(false)
  const [runLoading, setRunLoading] = useState(false)
  const [runError, setRunError] = useState<string | null>(null)
  const [transitioning, setTransitioning] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)

  const fetchData = useCallback(async () => {
    try {
      const [strRes, ovRes, trRes] = await Promise.all([
        fetch(`${API}/api/quant/strategies?status=live`),
        fetch(`${API}/api/quant/overview`),
        fetch(`${API}/api/trader/status`),
      ])
      if (strRes.ok) {
        const d = await strRes.json()
        setStrategies(d.strategies ?? [])
      }
      if (ovRes.ok) setOverview(await ovRes.json())
      if (trRes.ok) {
        const t = await trRes.json()
        setTraderRunning(t.running ?? false)
        if (t.last_run) setLastRun(t.last_run)
      }
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    fetchData()
    const id = setInterval(fetchData, 3000)
    return () => clearInterval(id)
  }, [fetchData])

  const runTrader = async () => {
    setRunLoading(true)
    setRunError(null)
    try {
      const res = await fetch(`${API}/api/trader/run`, { method: 'POST' })
      const data = await res.json()
      if (!res.ok) {
        setRunError(data.detail ?? 'Failed to start trader.')
      } else {
        setShowLog(true)
      }
    } catch {
      setRunError('Could not reach the trading engine. Is the backend running?')
    } finally {
      setRunLoading(false)
      setTimeout(fetchData, 500)
    }
  }

  const transition = async (id: string, toStatus: string, reason = 'Manual action') => {
    setTransitioning(id)
    try {
      await fetch(`${API}/api/quant/strategies/${id}/transition`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ to_status: toStatus, reason, by: 'user' }),
      })
      await fetchData()
    } finally {
      setTransitioning(null)
    }
  }

  const pipe = overview?.pipeline ?? {}
  const totalAfterBt = (pipe.paper ?? 0) + (pipe.approved ?? 0) + (pipe.live ?? 0) + (pipe.paused ?? 0)
  const totalAfterPaper = (pipe.approved ?? 0) + (pipe.live ?? 0) + (pipe.paused ?? 0)
  const totalLivePaused = (pipe.live ?? 0) + (pipe.paused ?? 0)

  const prereqs = [
    { step: '1', title: 'Create alpha in Research Lab', done: (overview?.total_strategies ?? 0) > 0, href: '/research' },
    { step: '2', title: 'Validate with backtest (Sharpe > 1.2, Max DD < 20%)', done: totalAfterBt > 0, href: '/backtest' },
    { step: '3', title: 'Paper trade for minimum 21 days', done: totalAfterPaper > 0, href: '/paper' },
    { step: '4', title: 'Promote to Approved in Strategy Registry', done: totalLivePaused > 0, href: '/registry' },
    { step: '5', title: 'Configure broker credentials', done: totalLivePaused > 0, href: '#broker' },
    { step: '6', title: 'Set capital allocation and go live', done: (overview?.live_allocation_pct ?? 0) > 0, href: '/registry' },
  ]

  const liveCount = strategies.filter(s => s.status === 'live').length
  const pausedCount = strategies.filter(s => s.status === 'paused').length
  const totalAlloc = overview?.live_allocation_pct ?? 0

  const lastRunBadgeColor =
    lastRun.status === 'ok' ? 'text-emerald-400 bg-emerald-900/40' :
    lastRun.status === 'error' ? 'text-red-400 bg-red-900/40' :
    lastRun.status === 'running' ? 'text-yellow-400 bg-yellow-900/40' :
    'text-gray-500 bg-gray-800'

  return (
    <div className="p-6 space-y-6">
      <GroupTabs tabs={TRADING_TABS} />
      <div>
        <h1 className="text-2xl font-bold text-white">Live Trading</h1>
        <p className="text-gray-500 text-sm mt-1">Deploy approved strategies to live brokers with real capital</p>
      </div>

      {/* Top status row */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {/* Engine card */}
        <div className="bg-gray-900 border border-gray-800 rounded-xl p-5">
          <div className="flex items-center gap-2 mb-3">
            <StatusDot on={traderRunning} />
            <span className="text-sm font-medium text-gray-300">
              Live Engine: {traderRunning ? 'Running' : 'Idle'}
            </span>
          </div>

          <button
            onClick={runTrader}
            disabled={runLoading || traderRunning}
            className="w-full py-2 px-4 rounded-lg text-sm font-medium transition-colors disabled:opacity-50 disabled:cursor-not-allowed bg-emerald-700 hover:bg-emerald-600 text-white"
          >
            {runLoading ? 'Starting…' : traderRunning ? 'Running…' : 'Run Trader Now'}
          </button>

          {runError && (
            <p className="mt-2 text-xs text-red-400">{runError}</p>
          )}

          {/* Last run status */}
          {lastRun.status !== 'never' && (
            <div className="mt-3 flex items-center justify-between">
              <span className={`text-xs px-2 py-0.5 rounded font-medium ${lastRunBadgeColor}`}>
                Last run: {lastRun.status}
              </span>
              {lastRun.finished_at && (
                <span className="text-xs text-gray-600">{fmtTime(lastRun.finished_at)}</span>
              )}
              <button
                onClick={() => setShowLog(v => !v)}
                className="text-xs text-gray-500 hover:text-gray-300"
              >
                {showLog ? 'hide log' : 'show log'}
              </button>
            </div>
          )}
        </div>

        {/* Portfolio summary */}
        <div className="bg-gray-900 border border-gray-800 rounded-xl p-5">
          <div className="text-xs text-gray-500 font-medium uppercase tracking-wide mb-3">Portfolio</div>
          <div className="space-y-2">
            <div className="flex justify-between text-sm">
              <span className="text-gray-400">Active strategies</span>
              <span className="text-white font-mono font-semibold">
                {loading ? '…' : liveCount}
                {pausedCount > 0 && <span className="text-yellow-400 ml-1">({pausedCount} paused)</span>}
              </span>
            </div>
            <div className="flex justify-between text-sm">
              <span className="text-gray-400">Total allocated</span>
              <span className={`font-mono font-semibold ${totalAlloc > 0 ? 'text-emerald-400' : 'text-gray-500'}`}>
                {loading ? '…' : pct(totalAlloc)}
              </span>
            </div>
            <div className="mt-1 h-1.5 bg-gray-700 rounded-full overflow-hidden">
              <div
                className="h-full bg-emerald-500 rounded-full transition-all"
                style={{ width: `${Math.min(totalAlloc * 100, 100)}%` }}
              />
            </div>
          </div>
        </div>

        {/* Broker connections */}
        <div className="bg-gray-900 border border-gray-800 rounded-xl p-5">
          <div className="text-xs text-gray-500 font-medium uppercase tracking-wide mb-3">Broker Connections</div>
          <div className="space-y-2">
            {[
              { name: 'Paper Broker', available: true },
              { name: 'Alpaca', available: false },
              { name: 'Interactive Brokers', available: false },
            ].map(b => (
              <div key={b.name} className="flex items-center justify-between text-sm">
                <span className="text-gray-300">{b.name}</span>
                <span className={`text-xs ${b.available ? 'text-emerald-400' : 'text-gray-600'}`}>
                  {b.available ? 'Available' : 'Not configured'}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Log output panel */}
      {showLog && (lastRun.output || lastRun.error) && (
        <div className="bg-gray-950 border border-gray-700 rounded-xl p-4">
          <div className="flex items-center justify-between mb-3">
            <span className="text-xs font-semibold text-gray-400 uppercase tracking-wide">
              Trader Output
              {traderRunning && <span className="ml-2 text-yellow-400 animate-pulse">● live</span>}
            </span>
            <button onClick={() => setShowLog(false)} className="text-xs text-gray-600 hover:text-gray-400">✕</button>
          </div>
          {lastRun.error && (
            <div className="mb-2 p-2 bg-red-950/50 border border-red-800/40 rounded text-xs text-red-400 font-mono whitespace-pre-wrap">
              {lastRun.error}
            </div>
          )}
          {lastRun.output && (
            <pre className="text-xs text-gray-300 font-mono whitespace-pre-wrap max-h-72 overflow-y-auto leading-5">
              {lastRun.output}
            </pre>
          )}
        </div>
      )}

      {/* Live strategies table */}
      <div className="bg-gray-900 border border-gray-800 rounded-xl overflow-hidden">
        <div className="px-5 py-4 border-b border-gray-800 flex items-center justify-between">
          <h2 className="text-sm font-semibold text-white">
            Live Strategies
            {!loading && (
              <span className="ml-2 text-xs font-normal text-gray-500">
                ({strategies.length} {strategies.length === 1 ? 'strategy' : 'strategies'})
              </span>
            )}
          </h2>
          <Link href="/registry" className="text-xs text-blue-400 hover:text-blue-300">
            Manage in Registry →
          </Link>
        </div>

        {loading ? (
          <div className="p-8 text-center text-gray-500 text-sm">Loading…</div>
        ) : strategies.length === 0 ? (
          <div className="p-8 text-center">
            <p className="text-gray-500 text-sm mb-3">No live strategies deployed.</p>
            <p className="text-gray-600 text-xs">
              Promote an approved strategy from the{' '}
              <Link href="/registry" className="text-blue-500 hover:underline">Strategy Registry</Link>.
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-gray-800">
                  <th className="text-left text-xs text-gray-500 font-medium px-5 py-3">Strategy</th>
                  <th className="text-left text-xs text-gray-500 font-medium px-3 py-3">Type</th>
                  <th className="text-right text-xs text-gray-500 font-medium px-3 py-3">Alloc</th>
                  <th className="text-right text-xs text-gray-500 font-medium px-3 py-3">Sharpe</th>
                  <th className="text-right text-xs text-gray-500 font-medium px-3 py-3">CAGR</th>
                  <th className="text-right text-xs text-gray-500 font-medium px-3 py-3">Max DD</th>
                  <th className="text-right text-xs text-gray-500 font-medium px-3 py-3">Live Since</th>
                  <th className="text-center text-xs text-gray-500 font-medium px-3 py-3">Status</th>
                  <th className="text-right text-xs text-gray-500 font-medium px-5 py-3">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-800/60">
                {strategies.map(s => (
                  <tr key={s.id} className="hover:bg-gray-800/30 transition-colors">
                    <td className="px-5 py-3">
                      <Link href="/registry" className="text-white font-medium hover:text-blue-400">
                        {s.name}
                      </Link>
                      {s.paused_reason && (
                        <p className="text-xs text-yellow-400 mt-0.5">{s.paused_reason}</p>
                      )}
                    </td>
                    <td className="px-3 py-3">
                      <span className="text-xs bg-gray-800 text-gray-400 px-2 py-0.5 rounded font-mono">
                        {s.type}
                      </span>
                    </td>
                    <td className="px-3 py-3 text-right font-mono text-white">
                      {pct(s.allocation_pct)}
                    </td>
                    <td className={`px-3 py-3 text-right font-mono font-semibold ${
                      s.sharpe == null ? 'text-gray-600' :
                      s.sharpe >= 1.5 ? 'text-emerald-400' :
                      s.sharpe >= 1.0 ? 'text-emerald-500' :
                      s.sharpe >= 0.5 ? 'text-yellow-400' : 'text-red-400'
                    }`}>
                      {fix2(s.sharpe)}
                    </td>
                    <td className={`px-3 py-3 text-right font-mono font-semibold ${
                      s.cagr == null ? 'text-gray-600' :
                      s.cagr >= 0 ? 'text-emerald-400' : 'text-red-400'
                    }`}>
                      {pct(s.cagr)}
                    </td>
                    <td className={`px-3 py-3 text-right font-mono font-semibold ${
                      s.max_drawdown == null ? 'text-gray-600' :
                      Math.abs(s.max_drawdown) <= 0.10 ? 'text-emerald-400' :
                      Math.abs(s.max_drawdown) <= 0.20 ? 'text-yellow-400' : 'text-red-400'
                    }`}>
                      {s.max_drawdown != null ? pct(Math.abs(s.max_drawdown)) : '—'}
                    </td>
                    <td className="px-3 py-3 text-right text-xs text-gray-400">
                      {daysSince(s.live_start_date)}
                    </td>
                    <td className="px-3 py-3 text-center">
                      <span className={`text-xs px-2 py-0.5 rounded font-medium ${
                        s.status === 'live' ? 'bg-emerald-900/60 text-emerald-300' :
                        s.status === 'paused' ? 'bg-yellow-900/60 text-yellow-300' :
                        'bg-gray-800 text-gray-400'
                      }`}>
                        {s.status}
                      </span>
                    </td>
                    <td className="px-5 py-3 text-right">
                      <div className="flex items-center justify-end gap-2">
                        {s.status === 'live' && (
                          <button
                            onClick={() => transition(s.id, 'paused', 'Manual pause')}
                            disabled={transitioning === s.id}
                            className="text-xs text-yellow-400 hover:text-yellow-300 disabled:opacity-40"
                          >
                            {transitioning === s.id ? '…' : 'Pause'}
                          </button>
                        )}
                        {s.status === 'paused' && (
                          <button
                            onClick={() => transition(s.id, 'live', 'Reinstated after review')}
                            disabled={transitioning === s.id}
                            className="text-xs text-emerald-400 hover:text-emerald-300 disabled:opacity-40"
                          >
                            {transitioning === s.id ? '…' : 'Reinstate'}
                          </button>
                        )}
                        <Link href="/registry" className="text-xs text-gray-500 hover:text-gray-300">
                          Detail →
                        </Link>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Prerequisites */}
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-5">
        <h3 className="text-sm font-semibold text-white mb-4">Deployment Pipeline</h3>
        <div className="space-y-2">
          {prereqs.map(item => (
            <Link key={item.step} href={item.href}
              className="flex items-center gap-3 p-2.5 rounded-lg hover:bg-gray-800/60 transition-colors group">
              <div className={`w-6 h-6 rounded-full border-2 flex items-center justify-center text-xs font-bold shrink-0 ${
                item.done
                  ? 'bg-emerald-600 border-emerald-600 text-white'
                  : 'border-gray-700 text-gray-600'
              }`}>
                {item.done ? '✓' : item.step}
              </div>
              <span className={`text-sm ${
                item.done ? 'text-gray-500 line-through' : 'text-gray-300 group-hover:text-white'
              }`}>
                {item.title}
              </span>
              {!item.done && (
                <span className="ml-auto text-gray-700 text-xs opacity-0 group-hover:opacity-100 transition-opacity">→</span>
              )}
            </Link>
          ))}
        </div>
      </div>
    </div>
  )
}
