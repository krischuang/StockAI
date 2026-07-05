'use client'

import { useCallback, useEffect, useState } from 'react'
import Link from 'next/link'
import { GroupTabs } from '@/components/GroupTabs'
import { TRADING_TABS } from '@/lib/navGroups'
import {
  Area,
  AreaChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

// ─── Types ────────────────────────────────────────────────────────────────────

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

interface PaperSession {
  id: string
  name: string
  strategy_name: string
  universe: string[]
  starting_capital: number
  currency: string
  status: string
  created_at: string
}

interface Position {
  symbol: string
  shares: number
  avg_cost: number
  current_price: number
  market_value: number
  unrealized_pnl: number
  unrealized_pnl_pct: number
  opened_at: string
}

interface SessionSummary {
  session_id: string
  name: string
  strategy_name: string
  currency: string
  starting_capital: number
  cash: number
  market_value: number
  equity: number
  total_return_pct: number
  unrealized_pnl: number
  realized_pnl: number
  num_positions: number
  num_trades: number
  status: string
  positions: Position[]
}

interface Trade {
  id: string
  symbol: string
  action: string
  shares: number
  price: number
  commission: number
  pnl: number | null
  reason: string
  executed_at: string
}

interface EquityPoint {
  date: string
  equity: number
  cash: number
}

interface Metrics {
  total_return_pct: number
  cagr_pct: number
  sharpe_ratio: number
  sortino_ratio: number
  calmar_ratio: number
  max_drawdown_pct: number
  annualized_vol_pct: number
  trading_days: number
}

// ─── Helpers ──────────────────────────────────────────────────────────────────

const STRATEGIES = [
  'dual_momentum', 'multi_asset_rotation', 'risk_parity', 'trend_following',
  'connors_rsi', 'donchian_breakout', 'supertrend',
  'ma_crossover', 'rsi_mean_reversion', 'momentum',
]

const DEFAULT_UNIVERSE = ['SPY', 'QQQ', 'TLT', 'GLD']

const fmt = (v: number, ccy: string) =>
  new Intl.NumberFormat('en-AU', { style: 'currency', currency: ccy }).format(v)

const pct = (v: number | undefined | null) =>
  v == null || isNaN(v) ? '—' : `${v >= 0 ? '+' : ''}${v.toFixed(2)}%`

const fix2 = (v: number | undefined | null) =>
  v == null || isNaN(v) ? '—' : v.toFixed(2)

const fmtDate = (s: string) => s?.substring(0, 10) ?? ''

// ─── Sub-components ───────────────────────────────────────────────────────────

function MetricCard({
  label, value, sub, accent,
}: {
  label: string; value: string; sub?: string; accent?: 'green' | 'red' | 'neutral'
}) {
  const color =
    accent === 'green' ? 'text-emerald-400' :
    accent === 'red' ? 'text-red-400' : 'text-white'
  return (
    <div className="bg-gray-900 border border-gray-800 rounded-xl p-4 flex flex-col gap-1">
      <span className="text-gray-500 text-xs uppercase tracking-wider">{label}</span>
      <span className={`text-2xl font-bold font-mono ${color}`}>{value}</span>
      {sub && <span className="text-gray-600 text-xs">{sub}</span>}
    </div>
  )
}

function Badge({ children, color = 'gray' }: { children: React.ReactNode; color?: string }) {
  const bg = color === 'green' ? 'bg-emerald-900/50 text-emerald-400 border-emerald-800'
           : color === 'red' ? 'bg-red-900/50 text-red-400 border-red-800'
           : color === 'blue' ? 'bg-blue-900/50 text-blue-400 border-blue-800'
           : 'bg-gray-900/50 text-gray-400 border-gray-700'
  return (
    <span className={`inline-flex items-center px-2 py-0.5 rounded text-xs font-medium border ${bg}`}>
      {children}
    </span>
  )
}

// ─── Create Session Modal ─────────────────────────────────────────────────────

function CreateSessionModal({ onCreated, onClose }: {
  onCreated: (id: string) => void
  onClose: () => void
}) {
  const [name, setName] = useState('My Paper Portfolio')
  const [strategy, setStrategy] = useState('dual_momentum')
  const [universeStr, setUniverseStr] = useState(DEFAULT_UNIVERSE.join(', '))
  const [capital, setCapital] = useState(1000)
  const [currency, setCurrency] = useState('AUD')
  const [creating, setCreating] = useState(false)
  const [error, setError] = useState('')

  const create = async () => {
    setCreating(true)
    setError('')
    try {
      const universe = universeStr.split(',').map(s => s.trim().toUpperCase()).filter(Boolean)
      const res = await fetch(`${API}/api/paper/sessions`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name, strategy_name: strategy, universe,
          starting_capital: capital, currency,
        }),
      })
      if (!res.ok) {
        const err = await res.json()
        throw new Error(err.detail || 'Failed to create session')
      }
      const data = await res.json()
      onCreated(data.session_id)
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setCreating(false)
    }
  }

  return (
    <div className="fixed inset-0 bg-black/70 flex items-center justify-center z-50">
      <div className="bg-gray-900 border border-gray-700 rounded-2xl p-6 w-full max-w-md shadow-2xl">
        <h2 className="text-lg font-bold mb-4">New Paper Trading Session</h2>
        <div className="space-y-3">
          <div>
            <label className="text-xs text-gray-400 block mb-1">Session Name</label>
            <input
              value={name} onChange={e => setName(e.target.value)}
              className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-sm focus:outline-none focus:border-blue-500"
            />
          </div>
          <div>
            <label className="text-xs text-gray-400 block mb-1">Strategy</label>
            <select
              value={strategy} onChange={e => setStrategy(e.target.value)}
              className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-sm focus:outline-none focus:border-blue-500"
            >
              {STRATEGIES.map(s => (
                <option key={s} value={s}>{s.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase())}</option>
              ))}
            </select>
          </div>
          <div>
            <label className="text-xs text-gray-400 block mb-1">Universe (comma-separated tickers)</label>
            <input
              value={universeStr} onChange={e => setUniverseStr(e.target.value)}
              placeholder="SPY, QQQ, TLT, GLD"
              className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-sm focus:outline-none focus:border-blue-500"
            />
          </div>
          <div className="flex gap-3">
            <div className="flex-1">
              <label className="text-xs text-gray-400 block mb-1">Starting Capital</label>
              <input
                type="number" value={capital} onChange={e => setCapital(Number(e.target.value))}
                className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-sm focus:outline-none focus:border-blue-500"
              />
            </div>
            <div className="w-24">
              <label className="text-xs text-gray-400 block mb-1">Currency</label>
              <select
                value={currency} onChange={e => setCurrency(e.target.value)}
                className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-sm focus:outline-none focus:border-blue-500"
              >
                <option>AUD</option>
                <option>USD</option>
                <option>GBP</option>
                <option>EUR</option>
              </select>
            </div>
          </div>
          {error && <p className="text-red-400 text-xs">{error}</p>}
        </div>
        <div className="flex gap-3 mt-5">
          <button onClick={onClose} className="flex-1 py-2 bg-gray-800 rounded-lg text-sm hover:bg-gray-700">Cancel</button>
          <button
            onClick={create} disabled={creating}
            className="flex-1 py-2 bg-blue-600 hover:bg-blue-500 rounded-lg text-sm font-medium disabled:opacity-50"
          >
            {creating ? 'Creating…' : 'Create Session'}
          </button>
        </div>
      </div>
    </div>
  )
}

// ─── Main Page ────────────────────────────────────────────────────────────────

export default function PaperTradingPage() {
  const [sessions, setSessions] = useState<PaperSession[]>([])
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [summary, setSummary] = useState<SessionSummary | null>(null)
  const [equity, setEquity] = useState<EquityPoint[]>([])
  const [benchmark, setBenchmark] = useState<EquityPoint[]>([])
  const [trades, setTrades] = useState<Trade[]>([])
  const [metrics, setMetrics] = useState<Metrics | null>(null)
  const [showCreate, setShowCreate] = useState(false)
  const [running, setRunning] = useState(false)
  const [runMsg, setRunMsg] = useState('')
  const [loading, setLoading] = useState(false)

  const loadSessions = useCallback(async () => {
    try {
      const res = await fetch(`${API}/api/paper/sessions`)
      if (res.ok) {
        const data = await res.json()
        setSessions(data.sessions || [])
        if (!selectedId && data.sessions?.length) {
          setSelectedId(data.sessions[0].id)
        }
      }
    } catch { /* ignore */ }
  }, [selectedId])

  const loadSessionData = useCallback(async (id: string) => {
    setLoading(true)
    try {
      const [sumRes, eqRes, trRes, metRes] = await Promise.all([
        fetch(`${API}/api/paper/sessions/${id}/summary`),
        fetch(`${API}/api/paper/sessions/${id}/equity`),
        fetch(`${API}/api/paper/sessions/${id}/trades`),
        fetch(`${API}/api/paper/sessions/${id}/metrics`),
      ])
      if (sumRes.ok) setSummary(await sumRes.json())
      if (eqRes.ok) {
        const eq = await eqRes.json()
        setEquity(eq.equity_curve || [])
        setBenchmark(eq.benchmark || [])
      }
      if (trRes.ok) {
        const t = await trRes.json()
        setTrades(t.trades || [])
      }
      if (metRes.ok) {
        const m = await metRes.json()
        setMetrics(m.metrics || null)
      }
    } catch { /* ignore */ } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { loadSessions() }, [loadSessions])
  useEffect(() => {
    if (selectedId) loadSessionData(selectedId)
  }, [selectedId, loadSessionData])

  const runCycle = async () => {
    if (!selectedId) return
    setRunning(true)
    setRunMsg('')
    try {
      const res = await fetch(`${API}/api/paper/sessions/${selectedId}/run`, { method: 'POST' })
      const data = await res.json()
      if (res.ok) {
        setRunMsg(`✓ ${data.executed_trades} trade(s) executed. Equity: ${data.equity?.toFixed(2)} ${data.currency}`)
        loadSessionData(selectedId)
      } else {
        setRunMsg(`✗ ${data.detail}`)
      }
    } catch (e: unknown) {
      setRunMsg(`✗ ${e instanceof Error ? e.message : String(e)}`)
    } finally {
      setRunning(false)
    }
  }

  const ccy = summary?.currency ?? 'AUD'

  // Merge equity + benchmark for chart
  const chartData = equity.map((e, i) => ({
    date: e.date,
    portfolio: e.equity,
    benchmark: benchmark[i]?.equity ?? null,
  }))

  const returnAccent = (v: number) => v >= 0 ? 'green' : 'red'

  return (
    <div className="min-h-screen bg-gray-950 text-gray-100 p-6">
      <GroupTabs tabs={TRADING_TABS} />
      {/* ── Header ── */}
      <div className="flex items-center justify-between mb-6">
        <div>
          <h1 className="text-2xl font-bold">Paper Trading</h1>
          <p className="text-gray-500 text-sm mt-0.5">Validate strategies with real market data, zero risk</p>
        </div>
        <div className="flex items-center gap-3">
          <Link href="/" className="text-gray-500 hover:text-gray-300 text-sm">← Dashboard</Link>
          <button
            onClick={() => setShowCreate(true)}
            className="px-4 py-2 bg-blue-600 hover:bg-blue-500 rounded-lg text-sm font-medium"
          >
            + New Session
          </button>
        </div>
      </div>

      {/* ── Session Selector ── */}
      {sessions.length > 0 && (
        <div className="flex gap-2 mb-6 flex-wrap">
          {sessions.map(s => (
            <button
              key={s.id}
              onClick={() => setSelectedId(s.id)}
              className={`px-4 py-2 rounded-lg text-sm border transition-colors ${
                selectedId === s.id
                  ? 'bg-blue-600 border-blue-500 text-white'
                  : 'bg-gray-900 border-gray-700 text-gray-400 hover:border-gray-500'
              }`}
            >
              <span className="font-medium">{s.name}</span>
              <span className="ml-2 text-xs opacity-70">{s.strategy_name.replace(/_/g, ' ')}</span>
              {s.status === 'closed' && <span className="ml-2 text-xs text-red-400">[closed]</span>}
            </button>
          ))}
        </div>
      )}

      {sessions.length === 0 && !loading && (
        <div className="flex flex-col items-center justify-center py-24 text-gray-600">
          <p className="text-lg mb-2">No paper trading sessions yet</p>
          <p className="text-sm mb-6">Create a session to start simulating trades with real market data</p>
          <button
            onClick={() => setShowCreate(true)}
            className="px-6 py-3 bg-blue-600 hover:bg-blue-500 rounded-xl font-medium"
          >
            Create First Session
          </button>
        </div>
      )}

      {/* ── Session Detail ── */}
      {summary && !loading && (
        <>
          {/* KPI Row */}
          <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-3 mb-6">
            <MetricCard
              label="Equity"
              value={fmt(summary.equity, ccy)}
              sub={`Started ${fmt(summary.starting_capital, ccy)}`}
              accent="neutral"
            />
            <MetricCard
              label="Total Return"
              value={pct(summary.total_return_pct)}
              sub={`${summary.currency} portfolio`}
              accent={returnAccent(summary.total_return_pct)}
            />
            <MetricCard
              label="Cash"
              value={fmt(summary.cash, ccy)}
              sub={`${summary.equity > 0 ? ((summary.cash / summary.equity) * 100).toFixed(0) : '0'}% of portfolio`}
              accent="neutral"
            />
            <MetricCard
              label="Unrealized P&L"
              value={fmt(summary.unrealized_pnl, ccy)}
              sub="Open positions"
              accent={returnAccent(summary.unrealized_pnl)}
            />
            <MetricCard
              label="Realized P&L"
              value={fmt(summary.realized_pnl, ccy)}
              sub="Closed trades"
              accent={returnAccent(summary.realized_pnl)}
            />
            <MetricCard
              label="Positions"
              value={String(summary.num_positions)}
              sub={`${summary.num_trades} total trades`}
              accent="neutral"
            />
          </div>

          {/* Run Controls */}
          <div className="bg-gray-900 border border-gray-800 rounded-xl p-4 mb-6 flex items-center gap-4">
            <div className="flex-1">
              <p className="text-sm text-gray-400">
                Strategy: <span className="text-white font-medium">{summary.strategy_name.replace(/_/g, ' ')}</span>
                {' · '}Universe: <span className="text-white font-mono text-xs">
                  {sessions.find(s => s.id === selectedId)?.universe?.join(', ') ?? ''}
                </span>
              </p>
              {runMsg && (
                <p className={`text-sm mt-1 ${runMsg.startsWith('✓') ? 'text-emerald-400' : 'text-red-400'}`}>
                  {runMsg}
                </p>
              )}
            </div>
            <button
              onClick={runCycle} disabled={running || summary.status === 'closed'}
              className="px-5 py-2 bg-emerald-700 hover:bg-emerald-600 disabled:opacity-40 rounded-lg text-sm font-medium"
            >
              {running ? 'Running…' : '▶ Run Daily Cycle'}
            </button>
          </div>

          {/* Metrics Strip */}
          {metrics && (
            <div className="grid grid-cols-4 lg:grid-cols-8 gap-2 mb-6">
              {[
                { label: 'CAGR', value: pct(metrics.cagr_pct) },
                { label: 'Sharpe', value: fix2(metrics.sharpe_ratio) },
                { label: 'Sortino', value: fix2(metrics.sortino_ratio) },
                { label: 'Calmar', value: fix2(metrics.calmar_ratio) },
                { label: 'Max DD', value: pct(metrics.max_drawdown_pct) },
                { label: 'Ann. Vol', value: pct(metrics.annualized_vol_pct) },
                { label: 'Days', value: String(metrics.trading_days ?? '—') },
              ].map(m => (
                <div key={m.label} className="bg-gray-900 border border-gray-800 rounded-lg p-3 text-center">
                  <div className="text-gray-500 text-xs mb-1">{m.label}</div>
                  <div className="text-white font-mono text-sm font-bold">{m.value}</div>
                </div>
              ))}
            </div>
          )}

          {/* Charts */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 mb-6">
            {/* Equity Curve */}
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
              <h3 className="text-sm font-medium text-gray-400 mb-3">Equity Curve vs Buy &amp; Hold</h3>
              {chartData.length > 1 ? (
                <ResponsiveContainer width="100%" height={200}>
                  <LineChart data={chartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                    <XAxis dataKey="date" tick={{ fontSize: 10, fill: '#6b7280' }} tickFormatter={d => d.substring(5)} />
                    <YAxis tick={{ fontSize: 10, fill: '#6b7280' }} tickFormatter={v => `${v}`} width={50} />
                    <Tooltip
                      contentStyle={{ background: '#111827', border: '1px solid #374151', borderRadius: 8 }}
                      labelStyle={{ color: '#9ca3af' }}
                      formatter={(v: number) => [fmt(v, ccy), '']}
                    />
                    <Line type="monotone" dataKey="portfolio" stroke="#34d399" dot={false} strokeWidth={2} name="Portfolio" />
                    {benchmark.length > 0 && (
                      <Line type="monotone" dataKey="benchmark" stroke="#6b7280" dot={false} strokeWidth={1} strokeDasharray="4 4" name="Buy & Hold" />
                    )}
                  </LineChart>
                </ResponsiveContainer>
              ) : (
                <div className="h-48 flex items-center justify-center text-gray-600 text-sm">
                  Run the daily cycle to build the equity curve
                </div>
              )}
            </div>

            {/* Cash vs Invested */}
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
              <h3 className="text-sm font-medium text-gray-400 mb-3">Portfolio Composition Over Time</h3>
              {equity.length > 1 ? (
                <ResponsiveContainer width="100%" height={200}>
                  <AreaChart data={equity}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                    <XAxis dataKey="date" tick={{ fontSize: 10, fill: '#6b7280' }} tickFormatter={d => d.substring(5)} />
                    <YAxis tick={{ fontSize: 10, fill: '#6b7280' }} width={50} />
                    <Tooltip
                      contentStyle={{ background: '#111827', border: '1px solid #374151', borderRadius: 8 }}
                      labelStyle={{ color: '#9ca3af' }}
                      formatter={(v: number) => [fmt(v, ccy), '']}
                    />
                    <Area type="monotone" dataKey="equity" stroke="#34d399" fill="#34d39920" strokeWidth={2} name="Total Equity" />
                    <Area type="monotone" dataKey="cash" stroke="#60a5fa" fill="#60a5fa10" strokeWidth={1} name="Cash" />
                  </AreaChart>
                </ResponsiveContainer>
              ) : (
                <div className="h-48 flex items-center justify-center text-gray-600 text-sm">No history yet</div>
              )}
            </div>
          </div>

          {/* Open Positions */}
          <div className="bg-gray-900 border border-gray-800 rounded-xl p-4 mb-4">
            <h3 className="text-sm font-medium text-gray-400 mb-3">Open Positions ({summary.num_positions})</h3>
            {summary.positions.length === 0 ? (
              <p className="text-gray-600 text-sm py-4 text-center">No open positions</p>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="text-gray-500 text-xs border-b border-gray-800">
                      <th className="text-left py-2 pr-4">Symbol</th>
                      <th className="text-right py-2 pr-4">Shares</th>
                      <th className="text-right py-2 pr-4">Avg Cost</th>
                      <th className="text-right py-2 pr-4">Current</th>
                      <th className="text-right py-2 pr-4">Value</th>
                      <th className="text-right py-2">Unreal. P&L</th>
                    </tr>
                  </thead>
                  <tbody>
                    {summary.positions.map(p => (
                      <tr key={p.symbol} className="border-b border-gray-800/50 hover:bg-gray-800/30">
                        <td className="py-2 pr-4 font-mono font-bold text-white">{p.symbol}</td>
                        <td className="text-right py-2 pr-4 font-mono text-gray-300">{p.shares.toFixed(4)}</td>
                        <td className="text-right py-2 pr-4 font-mono text-gray-400">{p.avg_cost.toFixed(2)}</td>
                        <td className="text-right py-2 pr-4 font-mono text-gray-300">{p.current_price.toFixed(2)}</td>
                        <td className="text-right py-2 pr-4 font-mono">{fmt(p.market_value, ccy)}</td>
                        <td className={`text-right py-2 font-mono font-medium ${p.unrealized_pnl >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>
                          {fmt(p.unrealized_pnl, ccy)}{' '}
                          <span className="text-xs">({pct(p.unrealized_pnl_pct)})</span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {/* Trade History */}
          <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
            <h3 className="text-sm font-medium text-gray-400 mb-3">Trade History ({trades.length})</h3>
            {trades.length === 0 ? (
              <p className="text-gray-600 text-sm py-4 text-center">No trades yet — run the daily cycle</p>
            ) : (
              <div className="overflow-x-auto max-h-64 overflow-y-auto">
                <table className="w-full text-sm">
                  <thead className="sticky top-0 bg-gray-900">
                    <tr className="text-gray-500 text-xs border-b border-gray-800">
                      <th className="text-left py-2 pr-4">Date</th>
                      <th className="text-left py-2 pr-4">Symbol</th>
                      <th className="text-left py-2 pr-4">Action</th>
                      <th className="text-right py-2 pr-4">Shares</th>
                      <th className="text-right py-2 pr-4">Price</th>
                      <th className="text-right py-2 pr-4">Commission</th>
                      <th className="text-right py-2">P&L</th>
                    </tr>
                  </thead>
                  <tbody>
                    {trades.map(t => (
                      <tr key={t.id} className="border-b border-gray-800/50 hover:bg-gray-800/30">
                        <td className="py-1.5 pr-4 text-gray-500 text-xs">{fmtDate(t.executed_at)}</td>
                        <td className="py-1.5 pr-4 font-mono font-bold text-white">{t.symbol}</td>
                        <td className="py-1.5 pr-4">
                          <Badge color={t.action === 'buy' ? 'green' : 'red'}>{t.action.toUpperCase()}</Badge>
                        </td>
                        <td className="text-right py-1.5 pr-4 font-mono text-gray-300">{t.shares.toFixed(4)}</td>
                        <td className="text-right py-1.5 pr-4 font-mono text-gray-300">{t.price.toFixed(2)}</td>
                        <td className="text-right py-1.5 pr-4 font-mono text-gray-500 text-xs">{t.commission.toFixed(2)}</td>
                        <td className={`text-right py-1.5 font-mono text-xs ${t.pnl == null ? 'text-gray-600' : t.pnl >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>
                          {t.pnl != null ? fmt(t.pnl, ccy) : '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}

      {loading && (
        <div className="flex items-center justify-center py-24 text-gray-600">
          <span className="animate-spin mr-3">⟳</span> Loading session data…
        </div>
      )}

      {showCreate && (
        <CreateSessionModal
          onCreated={id => { setShowCreate(false); setSelectedId(id); loadSessions() }}
          onClose={() => setShowCreate(false)}
        />
      )}
    </div>
  )
}
