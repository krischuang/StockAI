'use client'

import { useEffect, useState, useCallback } from 'react'
import {
  AreaChart, Area, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { GroupTabs } from '@/components/GroupTabs'
import { PORTFOLIO_TABS } from '@/lib/navGroups'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

interface Allocation {
  strategy_id: string
  trading_date: string
  recommended_capital: number
  recommended_weight: number
  max_position_notional: number
  max_daily_order_notional: number
  allocation_reason: string[]
  allocation_risk_flags: string[]
  composite_score: number
  hard_zero: boolean
  hard_zero_reason: string
}

interface Rejection {
  id: string
  trading_date: string
  strategy_id: string | null
  symbol: string
  stage: string
  limit_type: string
  requested_notional: number
  limit_value: number
  reason: string
  created_at: string
}

interface EquityPoint {
  trading_date: string
  equity: number
  cash: number
  gross_exposure: number
  net_exposure: number
  realized_pnl_cum: number
  unrealized_pnl: number
  daily_return: number
  drawdown: number
}

interface Metrics {
  total_return: number
  realized_pnl: number
  unrealized_pnl: number
  max_drawdown: number
  current_drawdown: number
  volatility_annualized: number
  sharpe: number
  sortino: number
  win_rate_by_strategy: Record<string, number>
  pnl_contribution_by_strategy: Record<string, number>
  drawdown_contribution_by_strategy: Record<string, number>
  exposure_by_symbol: Record<string, number>
  exposure_by_strategy: Record<string, number>
  herfindahl_index: number
  gross_exposure: number
  net_exposure: number
  cash: number
  equity: number
  insufficient_data: boolean
}

interface RiskLimits {
  max_total_gross_exposure_pct: number
  max_total_net_exposure_pct: number
  max_exposure_per_symbol_pct: number
  max_exposure_per_strategy_pct: number
  max_concurrent_positions: number
  max_daily_portfolio_loss_pct: number
  max_weekly_portfolio_loss_pct: number
  max_monthly_drawdown_pct: number
  min_order_notional: number
}

function fmtM(n: number | undefined | null) {
  if (n === undefined || n === null) return '—'
  const sign = n < 0 ? '-' : ''
  const abs = Math.abs(n)
  if (abs >= 1_000_000) return `${sign}$${(abs / 1_000_000).toFixed(2)}M`
  if (abs >= 1_000) return `${sign}$${(abs / 1_000).toFixed(1)}K`
  return `${sign}$${abs.toFixed(0)}`
}

function fmtPct(n: number | undefined | null, decimals = 2) {
  if (n === undefined || n === null) return '—'
  return `${(n * 100).toFixed(decimals)}%`
}

function pnlColor(n: number | undefined | null) {
  if (n === undefined || n === null) return 'text-gray-300'
  return n >= 0 ? 'text-emerald-400' : 'text-red-400'
}

function EquityTooltip({ active, payload, label }: { active?: boolean; payload?: { payload: EquityPoint }[]; label?: string }) {
  if (!active || !payload?.length) return null
  const p = payload[0]?.payload
  return (
    <div className="bg-gray-900 border border-gray-700 rounded-lg px-3 py-2 text-xs">
      <p className="text-gray-400 mb-1">{label}</p>
      <p className="text-white font-semibold">{fmtM(p.equity)}</p>
      <p className={pnlColor(p.drawdown ? -p.drawdown : 0)}>Drawdown {fmtPct(p.drawdown)}</p>
    </div>
  )
}

function UsageMeter({ label, used, cap, formatFn }: { label: string; used: number; cap: number; formatFn: (n: number) => string }) {
  const pct = cap > 0 ? Math.min(1, used / cap) : 0
  const barColor = pct >= 0.9 ? 'bg-red-500' : pct >= 0.7 ? 'bg-amber-500' : 'bg-emerald-500'
  return (
    <div>
      <div className="flex justify-between text-xs mb-1">
        <span className="text-gray-400">{label}</span>
        <span className="text-gray-300">{formatFn(used)} / {formatFn(cap)}</span>
      </div>
      <div className="h-1.5 bg-gray-700 rounded-full overflow-hidden">
        <div className={`h-full ${barColor} rounded-full`} style={{ width: `${pct * 100}%` }} />
      </div>
    </div>
  )
}

export default function PortfolioRiskPage() {
  const [allocations, setAllocations] = useState<Allocation[]>([])
  const [metrics, setMetrics] = useState<Metrics | null>(null)
  const [equityCurve, setEquityCurve] = useState<EquityPoint[]>([])
  const [rejections, setRejections] = useState<Rejection[]>([])
  const [limits, setLimits] = useState<RiskLimits | null>(null)
  const [loading, setLoading] = useState(true)

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const [allocRes, metricsRes, curveRes, rejRes, cfgRes] = await Promise.all([
        fetch(`${API}/api/portfolio-risk/allocations/latest`).then(r => r.json()).catch(() => ({ allocations: [] })),
        fetch(`${API}/api/portfolio-risk/metrics`).then(r => r.json()).catch(() => null),
        fetch(`${API}/api/portfolio-risk/equity-curve`).then(r => r.json()).catch(() => ({ equity_curve: [] })),
        fetch(`${API}/api/portfolio-risk/rejections?limit=50`).then(r => r.json()).catch(() => ({ rejections: [] })),
        fetch(`${API}/api/portfolio-risk/config`).then(r => r.json()).catch(() => null),
      ])
      setAllocations(allocRes?.allocations ?? [])
      setMetrics(metricsRes)
      setEquityCurve(curveRes?.equity_curve ?? [])
      setRejections(rejRes?.rejections ?? [])
      setLimits(cfgRes?.limits ?? null)
    } catch (e) {
      console.error(e)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { load() }, [load])

  if (loading) return <div className="p-8 text-gray-400 text-sm">Loading portfolio risk…</div>

  const activeAllocations = allocations.filter(a => !a.hard_zero && a.recommended_capital > 0)
  const zeroedAllocations = allocations.filter(a => a.hard_zero || a.recommended_capital <= 0)

  const pnlContributors = metrics
    ? Object.entries(metrics.pnl_contribution_by_strategy).sort((a, b) => b[1] - a[1])
    : []
  const drawdownContributors = metrics
    ? Object.entries(metrics.drawdown_contribution_by_strategy).sort((a, b) => a[1] - b[1])
    : []
  const exposureBySymbol = metrics
    ? Object.entries(metrics.exposure_by_symbol).sort((a, b) => b[1] - a[1])
    : []

  return (
    <div className="p-6 space-y-6 max-w-7xl">
      <GroupTabs tabs={PORTFOLIO_TABS} />
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-white">Portfolio Risk</h1>
          <p className="text-gray-400 text-sm mt-0.5">Capital allocation, exposure limits &amp; ledger (Phase 5.0)</p>
        </div>
        <button
          onClick={load}
          className="text-xs px-3 py-1.5 bg-gray-700 hover:bg-gray-600 text-gray-200 rounded-lg"
        >
          Refresh
        </button>
      </div>

      {/* Disclaimer */}
      <div className="bg-amber-900/30 border border-amber-700 rounded-xl px-4 py-3 text-amber-200 text-sm">
        Portfolio paper performance does not guarantee live trading profitability. Paper execution, fills, and
        slippage may differ from live markets.
      </div>

      {/* KPI grid */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        {[
          { label: 'Equity', value: fmtM(metrics?.equity), color: 'text-white' },
          { label: 'Cash', value: fmtM(metrics?.cash), color: 'text-white' },
          { label: 'Realized PnL', value: fmtM(metrics?.realized_pnl), color: pnlColor(metrics?.realized_pnl) },
          { label: 'Unrealized PnL', value: fmtM(metrics?.unrealized_pnl), color: pnlColor(metrics?.unrealized_pnl) },
          { label: 'Gross Exposure', value: fmtM(metrics?.gross_exposure), color: 'text-white' },
          { label: 'Net Exposure', value: fmtM(metrics?.net_exposure), color: 'text-white' },
          { label: 'Max Drawdown', value: fmtPct(metrics?.max_drawdown), color: 'text-red-400' },
          { label: 'Sharpe', value: metrics?.sharpe?.toFixed(2) ?? '—', color: (metrics?.sharpe ?? 0) >= 1 ? 'text-emerald-400' : 'text-yellow-400' },
        ].map(k => (
          <div key={k.label} className="bg-gray-800 rounded-xl p-4 border border-gray-700">
            <p className="text-gray-400 text-xs mb-1">{k.label}</p>
            <p className={`text-xl font-bold ${k.color}`}>{k.value}</p>
          </div>
        ))}
      </div>

      {metrics?.insufficient_data && (
        <div className="bg-gray-800 rounded-xl p-5 border border-gray-700 text-gray-400 text-sm">
          No equity history yet — the ledger populates once the autonomous pipeline runs at least once with an
          active IBKR-paper strategy.
        </div>
      )}

      {/* Equity curve */}
      {equityCurve.length > 1 && (
        <div className="bg-gray-800 rounded-xl p-5 border border-gray-700">
          <h2 className="text-sm font-semibold text-gray-300 mb-4">Equity Curve</h2>
          <ResponsiveContainer width="100%" height={240}>
            <AreaChart data={equityCurve} margin={{ top: 4, right: 8, left: 8, bottom: 4 }}>
              <defs>
                <linearGradient id="equityGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#34d399" stopOpacity={0.35} />
                  <stop offset="100%" stopColor="#34d399" stopOpacity={0} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
              <XAxis dataKey="trading_date" stroke="#374151" tick={{ fill: '#6b7280', fontSize: 10 }} tickLine={false} interval="preserveStartEnd" tickFormatter={(v: string) => v.slice(5)} />
              <YAxis stroke="#374151" tick={{ fill: '#6b7280', fontSize: 10 }} tickLine={false} tickFormatter={(v: number) => `$${(v / 1000).toFixed(1)}k`} domain={['auto', 'auto']} width={60} />
              <Tooltip content={<EquityTooltip />} />
              <Area type="monotone" dataKey="equity" stroke="#34d399" strokeWidth={2} fill="url(#equityGrad)" dot={false} activeDot={{ r: 4, fill: '#34d399', stroke: '#030712' }} />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Risk limit usage */}
      {limits && metrics && (
        <div className="bg-gray-800 rounded-xl p-5 border border-gray-700">
          <h2 className="text-sm font-semibold text-gray-300 mb-4">Risk Limit Usage</h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <UsageMeter
              label="Gross Exposure" used={metrics.gross_exposure}
              cap={limits.max_total_gross_exposure_pct * (metrics.equity || 1)} formatFn={fmtM}
            />
            <UsageMeter
              label="Net Exposure" used={Math.abs(metrics.net_exposure)}
              cap={limits.max_total_net_exposure_pct * (metrics.equity || 1)} formatFn={fmtM}
            />
            <UsageMeter
              label="Current Drawdown" used={metrics.current_drawdown} cap={limits.max_monthly_drawdown_pct}
              formatFn={(n) => fmtPct(n)}
            />
            <UsageMeter
              label="Concentration (Herfindahl)" used={metrics.herfindahl_index} cap={1.0}
              formatFn={(n) => n.toFixed(3)}
            />
          </div>
        </div>
      )}

      {/* Allocation by strategy */}
      <div className="bg-gray-800 rounded-xl p-5 border border-gray-700">
        <h2 className="text-sm font-semibold text-gray-300 mb-4">Allocation by Strategy</h2>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="text-gray-500 border-b border-gray-700">
                <th className="text-left py-2 pr-4">Strategy</th>
                <th className="text-right py-2 pr-4">Capital</th>
                <th className="text-right py-2 pr-4">Weight</th>
                <th className="text-right py-2 pr-4">Max Position</th>
                <th className="text-left py-2 pr-4">Flags</th>
              </tr>
            </thead>
            <tbody>
              {activeAllocations.map(a => (
                <tr key={a.strategy_id} className="border-b border-gray-800">
                  <td className="py-2 pr-4 text-gray-300 font-mono">{a.strategy_id.slice(0, 8)}</td>
                  <td className="py-2 pr-4 text-right text-white">{fmtM(a.recommended_capital)}</td>
                  <td className="py-2 pr-4 text-right text-gray-300">{fmtPct(a.recommended_weight)}</td>
                  <td className="py-2 pr-4 text-right text-gray-300">{fmtM(a.max_position_notional)}</td>
                  <td className="py-2 pr-4">
                    {a.allocation_risk_flags.map(f => (
                      <span key={f} className="inline-block bg-amber-900/50 text-amber-300 text-[10px] px-1.5 py-0.5 rounded mr-1">{f}</span>
                    ))}
                  </td>
                </tr>
              ))}
              {zeroedAllocations.map(a => (
                <tr key={a.strategy_id} className="border-b border-gray-800 opacity-50">
                  <td className="py-2 pr-4 text-gray-500 font-mono">{a.strategy_id.slice(0, 8)}</td>
                  <td className="py-2 pr-4 text-right text-gray-500">$0</td>
                  <td className="py-2 pr-4 text-right text-gray-500">0%</td>
                  <td className="py-2 pr-4 text-right text-gray-500">—</td>
                  <td className="py-2 pr-4 text-gray-500 italic">{a.hard_zero_reason || 'zero allocation'}</td>
                </tr>
              ))}
              {allocations.length === 0 && (
                <tr><td colSpan={5} className="py-4 text-center text-gray-500">No allocations computed yet</td></tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* Allocation / exposure by symbol */}
        <div className="bg-gray-800 rounded-xl p-5 border border-gray-700">
          <h2 className="text-sm font-semibold text-gray-300 mb-4">Exposure by Symbol</h2>
          <div className="space-y-2">
            {exposureBySymbol.slice(0, 10).map(([symbol, notional]) => (
              <div key={symbol} className="flex justify-between text-xs">
                <span className="text-gray-300 font-mono">{symbol}</span>
                <span className="text-white">{fmtM(notional)}</span>
              </div>
            ))}
            {exposureBySymbol.length === 0 && <p className="text-gray-500 text-sm">No open exposure</p>}
          </div>
        </div>

        {/* Rejected decisions */}
        <div className="bg-gray-800 rounded-xl p-5 border border-gray-700">
          <div className="flex items-center gap-2 mb-4">
            <h2 className="text-sm font-semibold text-gray-300">Portfolio Risk Rejections</h2>
            {rejections.length > 0 && (
              <span className="bg-red-900/60 text-red-300 text-[10px] px-1.5 py-0.5 rounded-full font-bold">{rejections.length}</span>
            )}
          </div>
          <div className="space-y-2 max-h-64 overflow-y-auto">
            {rejections.map(r => (
              <div key={r.id} className="text-xs border-b border-gray-800 pb-2">
                <div className="flex justify-between">
                  <span className="text-gray-300">{r.strategy_id ? r.strategy_id.slice(0, 8) : 'PORTFOLIO'} · {r.symbol || '—'}</span>
                  <span className="text-red-400 font-mono">{r.limit_type}</span>
                </div>
                <p className="text-gray-500 mt-0.5">{r.reason}</p>
              </div>
            ))}
            {rejections.length === 0 && <p className="text-gray-500 text-sm">No rejections recorded</p>}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* Top PnL contributors */}
        <div className="bg-gray-800 rounded-xl p-5 border border-gray-700">
          <h2 className="text-sm font-semibold text-gray-300 mb-4">Top PnL Contributors</h2>
          <div className="space-y-2">
            {pnlContributors.slice(0, 8).map(([sid, pnl]) => (
              <div key={sid} className="flex justify-between text-xs">
                <span className="text-gray-300 font-mono">{sid.slice(0, 8)}</span>
                <span className={pnlColor(pnl)}>{fmtM(pnl)}</span>
              </div>
            ))}
            {pnlContributors.length === 0 && <p className="text-gray-500 text-sm">No realized/unrealized PnL yet</p>}
          </div>
        </div>

        {/* Top drawdown contributors */}
        <div className="bg-gray-800 rounded-xl p-5 border border-gray-700">
          <h2 className="text-sm font-semibold text-gray-300 mb-4">Top Drawdown Contributors</h2>
          <p className="text-gray-500 text-[10px] mb-2">Approximate — PnL delta over the current drawdown window, not a full attribution.</p>
          <div className="space-y-2">
            {drawdownContributors.slice(0, 8).map(([sid, pnl]) => (
              <div key={sid} className="flex justify-between text-xs">
                <span className="text-gray-300 font-mono">{sid.slice(0, 8)}</span>
                <span className={pnlColor(pnl)}>{fmtM(pnl)}</span>
              </div>
            ))}
            {drawdownContributors.length === 0 && <p className="text-gray-500 text-sm">No drawdown window active</p>}
          </div>
        </div>
      </div>
    </div>
  )
}
