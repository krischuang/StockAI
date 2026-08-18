'use client'

import { useEffect, useState, useCallback } from 'react'
import { formatSydneyDate } from '@/lib/datetime'
import { GroupTabs } from '@/components/GroupTabs'
import { PORTFOLIO_TABS } from '@/lib/navGroups'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

interface FundSnapshot {
  snapshot_date?: string
  total_capital?: number
  nav?: number
  daily_pnl?: number
  cumulative_return?: number
  portfolio_vol?: number
  portfolio_sharpe?: number
  max_drawdown?: number
  n_strategies?: number
  n_active?: number
  governance_mode?: string
}

interface FundOverview {
  fund: FundSnapshot
  governance_mode: string
  allocation: {
    method?: string
    total_capital?: number
    updated_at?: string
  }
  strategy_counts: Record<string, number>
  total_strategies: number
}

interface HistoryPoint {
  snapshot_date: string
  nav: number
  portfolio_sharpe: number
  portfolio_vol: number
  max_drawdown: number
  cumulative_return: number
}

interface RebalanceEvent {
  id: string
  trigger: string
  triggered_at: string
  approved_by: string
  n_adjustments: number
  total_turnover: number
  estimated_cost: number
}

const MODE_STYLE: Record<string, string> = {
  manual:           'bg-blue-900 text-blue-200 border border-blue-600',
  semi_autonomous:  'bg-yellow-900 text-yellow-200 border border-yellow-600',
  fully_autonomous: 'bg-emerald-900 text-emerald-200 border border-emerald-600',
}

const STATE_STYLE: Record<string, string> = {
  candidate:  'bg-gray-700 text-gray-200',
  validating: 'bg-blue-800 text-blue-200',
  paper:      'bg-purple-800 text-purple-200',
  shadow:     'bg-cyan-800 text-cyan-200',
  active:     'bg-emerald-800 text-emerald-200',
  watchlist:  'bg-yellow-800 text-yellow-200',
  degraded:   'bg-orange-800 text-orange-200',
  paused:     'bg-slate-700 text-slate-200',
  retired:    'bg-red-900 text-red-300',
  archived:   'bg-gray-800 text-gray-400',
}

function fmt(n: number | undefined, decimals = 2, suffix = '') {
  if (n === undefined || n === null) return '—'
  return n.toFixed(decimals) + suffix
}

function fmtM(n: number | undefined) {
  if (n === undefined || n === null) return '—'
  if (Math.abs(n) >= 1_000_000) return `$${(n / 1_000_000).toFixed(2)}M`
  if (Math.abs(n) >= 1_000) return `$${(n / 1_000).toFixed(1)}K`
  return `$${n.toFixed(0)}`
}

function fmtPct(n: number | undefined) {
  if (n === undefined || n === null) return '—'
  return `${(n * 100).toFixed(2)}%`
}

function color(n: number | undefined) {
  if (n === undefined) return 'text-gray-300'
  return n >= 0 ? 'text-emerald-400' : 'text-red-400'
}

export default function FundPage() {
  const [overview, setOverview] = useState<FundOverview | null>(null)
  const [history, setHistory] = useState<HistoryPoint[]>([])
  const [rebalances, setRebalances] = useState<RebalanceEvent[]>([])
  const [loading, setLoading] = useState(true)

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const [ov, hist, reb] = await Promise.all([
        fetch(`${API}/api/fund/overview`).then(r => r.json()),
        fetch(`${API}/api/fund/snapshot/history?limit=60`).then(r => r.json()),
        fetch(`${API}/api/fund/rebalances?limit=10`).then(r => r.json()),
      ])
      setOverview(ov)
      setHistory(Array.isArray(hist) ? hist.slice().reverse() : [])
      setRebalances(Array.isArray(reb) ? reb : [])
    } catch (e) {
      console.error(e)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { load() }, [load])

  if (loading) return (
    <div className="p-8 text-gray-400 text-sm">Loading fund overview…</div>
  )

  const f = overview?.fund ?? {}
  const counts = overview?.strategy_counts ?? {}

  return (
    <div className="p-6 space-y-6 max-w-7xl">
      <GroupTabs tabs={PORTFOLIO_TABS} />
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-white">Fund Overview</h1>
          {f.snapshot_date && (
            <p className="text-gray-400 text-sm mt-0.5">As of {f.snapshot_date}</p>
          )}
        </div>
        <div className="flex items-center gap-3">
          <span className={`text-xs px-3 py-1 rounded-full font-medium ${MODE_STYLE[overview?.governance_mode ?? 'manual'] ?? ''}`}>
            {(overview?.governance_mode ?? 'manual').replace('_', ' ').toUpperCase()}
          </span>
          <button
            onClick={load}
            className="text-xs px-3 py-1.5 bg-gray-700 hover:bg-gray-600 text-gray-200 rounded-lg"
          >
            Refresh
          </button>
        </div>
      </div>

      {/* KPI grid */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        {[
          { label: 'Total Capital', value: fmtM(f.total_capital), sub: null },
          { label: 'NAV', value: fmtM(f.nav), sub: null },
          { label: 'Daily P&L', value: fmtM(f.daily_pnl), color: color(f.daily_pnl), sub: null },
          { label: 'Cumulative Return', value: fmtPct(f.cumulative_return), color: color(f.cumulative_return), sub: null },
          { label: 'Portfolio Sharpe', value: fmt(f.portfolio_sharpe), color: (f.portfolio_sharpe ?? 0) >= 1 ? 'text-emerald-400' : 'text-yellow-400', sub: null },
          { label: 'Portfolio Vol', value: fmtPct(f.portfolio_vol), sub: 'annualised' },
          { label: 'Max Drawdown', value: fmtPct(f.max_drawdown), color: 'text-red-400', sub: null },
          { label: 'Active Strategies', value: `${f.n_active ?? 0} / ${f.n_strategies ?? 0}`, sub: 'active / total' },
        ].map(k => (
          <div key={k.label} className="bg-gray-800 rounded-xl p-4 border border-gray-700">
            <p className="text-gray-400 text-xs mb-1">{k.label}</p>
            <p className={`text-xl font-bold ${k.color ?? 'text-white'}`}>{k.value}</p>
            {k.sub && <p className="text-gray-500 text-xs mt-0.5">{k.sub}</p>}
          </div>
        ))}
      </div>

      {/* Strategy lifecycle distribution */}
      <div className="bg-gray-800 rounded-xl p-5 border border-gray-700">
        <h2 className="text-sm font-semibold text-gray-300 mb-4">Strategy Lifecycle Distribution</h2>
        <div className="flex flex-wrap gap-2">
          {Object.entries(counts).map(([state, n]) => (
            <div key={state} className={`flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-medium ${STATE_STYLE[state] ?? 'bg-gray-700 text-gray-300'}`}>
              <span>{state}</span>
              <span className="bg-black/30 rounded-full px-1.5 py-0.5 font-bold">{n}</span>
            </div>
          ))}
          {Object.keys(counts).length === 0 && (
            <p className="text-gray-500 text-sm">No strategies tracked yet</p>
          )}
        </div>
      </div>

      {/* NAV history sparkline */}
      {history.length > 1 && (
        <div className="bg-gray-800 rounded-xl p-5 border border-gray-700">
          <h2 className="text-sm font-semibold text-gray-300 mb-4">Cumulative Return History</h2>
          <div className="relative h-32">
            <svg className="w-full h-full" viewBox={`0 0 ${history.length - 1} 100`} preserveAspectRatio="none">
              {(() => {
                const vals = history.map(h => (h.cumulative_return ?? 0) * 100)
                const min = Math.min(...vals)
                const max = Math.max(...vals)
                const range = max - min || 1
                const points = vals.map((v, i) => `${i},${100 - ((v - min) / range) * 90 - 5}`)
                return (
                  <>
                    <polyline
                      points={points.join(' ')}
                      fill="none"
                      stroke="#34d399"
                      strokeWidth="1.5"
                      vectorEffect="non-scaling-stroke"
                    />
                    <polygon
                      points={`0,100 ${points.join(' ')} ${history.length - 1},100`}
                      fill="rgba(52,211,153,0.08)"
                    />
                  </>
                )
              })()}
            </svg>
            <div className="absolute bottom-0 left-0 right-0 flex justify-between text-gray-500 text-xs">
              <span>{history[0]?.snapshot_date?.slice(5)}</span>
              <span>{history[history.length - 1]?.snapshot_date?.slice(5)}</span>
            </div>
          </div>
          <div className="grid grid-cols-3 gap-3 mt-4">
            {history.length > 0 && [
              { label: 'Latest Sharpe', value: fmt(history[history.length - 1]?.portfolio_sharpe) },
              { label: 'Latest Vol', value: fmtPct(history[history.length - 1]?.portfolio_vol) },
              { label: 'Max DD', value: fmtPct(history[history.length - 1]?.max_drawdown) },
            ].map(m => (
              <div key={m.label} className="bg-gray-750 rounded-lg p-2">
                <p className="text-gray-500 text-xs">{m.label}</p>
                <p className="text-white font-semibold text-sm">{m.value}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Recent allocations */}
      <div className="bg-gray-800 rounded-xl p-5 border border-gray-700">
        <h2 className="text-sm font-semibold text-gray-300 mb-3">Allocation Method</h2>
        {overview?.allocation?.method ? (
          <div className="flex items-center gap-4 text-sm">
            <span className="bg-indigo-800 text-indigo-200 px-3 py-1 rounded-full font-medium text-xs">
              {overview.allocation.method.replace(/_/g, ' ')}
            </span>
            <span className="text-gray-400">
              Capital: {fmtM(overview.allocation.total_capital)}
            </span>
            {overview.allocation.updated_at && (
              <span className="text-gray-500 text-xs">
                Updated {formatSydneyDate(overview.allocation.updated_at)}
              </span>
            )}
          </div>
        ) : (
          <p className="text-gray-500 text-sm">No allocation computed yet</p>
        )}
      </div>

      {/* Recent rebalances */}
      <div className="bg-gray-800 rounded-xl p-5 border border-gray-700">
        <h2 className="text-sm font-semibold text-gray-300 mb-3">Recent Rebalances</h2>
        {rebalances.length === 0 ? (
          <p className="text-gray-500 text-sm">No rebalance events yet</p>
        ) : (
          <table className="w-full text-xs">
            <thead>
              <tr className="text-gray-500 border-b border-gray-700">
                <th className="text-left pb-2 font-medium">Date</th>
                <th className="text-left pb-2 font-medium">Trigger</th>
                <th className="text-right pb-2 font-medium">Adjustments</th>
                <th className="text-right pb-2 font-medium">Turnover</th>
                <th className="text-right pb-2 font-medium">Est. Cost</th>
                <th className="text-left pb-2 font-medium">Approved By</th>
              </tr>
            </thead>
            <tbody>
              {rebalances.map(r => (
                <tr key={r.id} className="border-b border-gray-700/50 hover:bg-gray-700/30">
                  <td className="py-2 text-gray-300">
                    {formatSydneyDate(r.triggered_at)}
                  </td>
                  <td className="py-2">
                    <span className="bg-gray-700 text-gray-200 px-2 py-0.5 rounded text-xs">
                      {r.trigger.replace(/_/g, ' ')}
                    </span>
                  </td>
                  <td className="py-2 text-right text-gray-300">{r.n_adjustments}</td>
                  <td className="py-2 text-right text-gray-300">{fmtPct(r.total_turnover)}</td>
                  <td className="py-2 text-right text-gray-300">{fmtM(r.estimated_cost)}</td>
                  <td className="py-2 text-gray-400">{r.approved_by}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  )
}
