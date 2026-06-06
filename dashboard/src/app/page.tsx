'use client'

import { useCallback, useEffect, useState } from 'react'
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

// ─── Types ────────────────────────────────────────────────────────────────────

interface Position {
  symbol: string
  shares: number
  avg_cost: number
  opened_at: string
}

interface Trade {
  symbol: string
  action: string
  shares: number
  price: number
  total: number
  commission: number
  reason: string
  timestamp: string
}

interface EquityPoint {
  date: string
  equity: number
  cash: number
  positions: number
}

interface Portfolio {
  cash: number
  starting_capital: number
  peak_equity: number
  positions: Record<string, Position>
  trades: Trade[]
  equity_history: EquityPoint[]
}

interface OpenPosition {
  shares: number
  avg_cost: number
  current: number | null
}

interface ReportSummary {
  equity: number
  cash: number
  starting_capital: number
  total_return_pct: number
  peak_equity: number
  drawdown_pct: number
  open_positions: Record<string, OpenPosition>
  total_trades: number
}

interface Signal {
  symbol: string
  action: string
  strength: number
  reason: string
}

interface Decision {
  symbol: string
  action: string
  shares: number
  reason: string
}

interface Report {
  date: string
  run_time: string
  summary: ReportSummary
  decisions: Decision[]
  signals: Signal[]
}

interface ReportsResponse {
  latest: Report | null
  dates: string[]
}

// ─── Helpers ──────────────────────────────────────────────────────────────────

const usd = (v: number) =>
  new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' }).format(v)

const pct = (v: number) => `${v >= 0 ? '+' : ''}${v.toFixed(2)}%`

// ─── Sub-components ───────────────────────────────────────────────────────────

function MetricCard({
  label,
  value,
  sub,
  accent,
}: {
  label: string
  value: string
  sub?: string
  accent?: 'green' | 'red' | 'neutral'
}) {
  const color =
    accent === 'green' ? 'text-emerald-400' : accent === 'red' ? 'text-red-400' : 'text-white'
  return (
    <div className="bg-gray-900 border border-gray-800 rounded-xl p-4 flex flex-col gap-1">
      <span className="text-gray-500 text-xs uppercase tracking-wider">{label}</span>
      <span className={`text-2xl font-bold font-mono ${color}`}>{value}</span>
      {sub && <span className="text-gray-600 text-xs">{sub}</span>}
    </div>
  )
}

function ChartTooltip({
  active,
  payload,
  label,
}: {
  active?: boolean
  payload?: Array<{ value: number }>
  label?: string
}) {
  if (!active || !payload?.length) return null
  return (
    <div className="bg-gray-900 border border-gray-700 rounded-lg p-3 text-sm shadow-xl">
      <div className="text-gray-400 mb-1">{label}</div>
      <div className="text-emerald-400 font-mono font-bold">{usd(payload[0].value)}</div>
    </div>
  )
}

function Badge({ action }: { action: string }) {
  const isBuy = action === 'buy'
  return (
    <span
      className={`text-xs font-bold px-2 py-0.5 rounded ${
        isBuy ? 'bg-emerald-400/10 text-emerald-400' : 'bg-red-400/10 text-red-400'
      }`}
    >
      {action.toUpperCase()}
    </span>
  )
}

// ─── Dashboard ────────────────────────────────────────────────────────────────

type RunState = 'idle' | 'running' | 'done' | 'error'

export default function Dashboard() {
  const [portfolio, setPortfolio] = useState<Portfolio | null>(null)
  const [reports, setReports] = useState<ReportsResponse | null>(null)
  const [livePrices, setLivePrices] = useState<Record<string, number>>({})
  const [lastUpdated, setLastUpdated] = useState<Date | null>(null)
  const [loading, setLoading] = useState(true)
  const [runState, setRunState] = useState<RunState>('idle')
  const [runOutput, setRunOutput] = useState<string | null>(null)

  const refresh = useCallback(async () => {
    try {
      const [portRes, repRes, priceRes] = await Promise.all([
        fetch('/api/portfolio'),
        fetch('/api/reports'),
        fetch('/api/prices'),
      ])
      setPortfolio(await portRes.json())
      setReports(await repRes.json())
      const priceData = await priceRes.json()
      if (priceData.prices && Object.keys(priceData.prices).length > 0) {
        setLivePrices(priceData.prices)
      }
      setLastUpdated(new Date())
    } catch (e) {
      console.error('fetch error', e)
    } finally {
      setLoading(false)
    }
  }, [])

  const runTrader = useCallback(async () => {
    setRunState('running')
    setRunOutput(null)
    try {
      const res = await fetch('http://localhost:8000/api/trader/run', { method: 'POST' })
      const data = await res.json()
      if (!res.ok) {
        setRunOutput(data.detail ?? 'Unknown error')
        setRunState('error')
      } else {
        setRunOutput(data.output ?? '')
        setRunState('done')
        refresh()
      }
    } catch {
      setRunOutput('Could not reach the backend at localhost:8000')
      setRunState('error')
    }
    setTimeout(() => setRunState('idle'), 5_000)
  }, [refresh])

  useEffect(() => {
    refresh()
    const id = setInterval(refresh, 30_000)
    return () => clearInterval(id)
  }, [refresh])

  const latest = reports?.latest
  const summary = latest?.summary

  const equity = summary?.equity ?? portfolio?.cash ?? 10_000
  const cash = summary?.cash ?? portfolio?.cash ?? 10_000
  const startingCapital = portfolio?.starting_capital ?? 10_000
  const totalReturn = summary?.total_return_pct ?? 0
  const drawdown = summary?.drawdown_pct ?? 0
  const openPositions = summary?.open_positions ?? {}
  const totalTrades = summary?.total_trades ?? portfolio?.trades.length ?? 0
  const equityHistory = portfolio?.equity_history ?? []
  const recentTrades = [...(portfolio?.trades ?? [])].reverse().slice(0, 10)
  const signals = latest?.signals ?? []
  const decisions = latest?.decisions ?? []

  const today = new Date().toISOString().split('T')[0]
  const lastRunDate = latest?.date
  const isLive = lastRunDate === today
  const isStale = !!lastRunDate && lastRunDate !== today

  return (
    <div className="min-h-screen bg-gray-950 text-gray-100 p-4 md:p-6 space-y-5">
      {/* ── Header ── */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <h1 className="text-xl font-bold text-white">Stock System</h1>
          <span className="text-gray-600 text-sm hidden sm:block">Live Trading Dashboard</span>
          <a
            href="/stocks"
            className="text-gray-500 hover:text-white text-xs border border-gray-800 hover:border-gray-600 rounded-lg px-3 py-1.5 transition-colors hidden sm:block"
          >
            Stock Lookup →
          </a>
          <a
            href="/backtest"
            className="text-gray-500 hover:text-white text-xs border border-gray-800 hover:border-gray-600 rounded-lg px-3 py-1.5 transition-colors hidden sm:block"
          >
            Backtest →
          </a>
        </div>
        <div className="flex items-center gap-4 text-sm">
          {isLive && (
            <div className="flex items-center gap-1.5">
              <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
              <span className="text-emerald-400 text-xs font-medium">Live today</span>
            </div>
          )}
          {isStale && (
            <div className="flex items-center gap-1.5">
              <span className="w-2 h-2 rounded-full bg-yellow-400" />
              <span className="text-yellow-400 text-xs">Last run {lastRunDate}</span>
            </div>
          )}
          {!lastRunDate && (
            <div className="flex items-center gap-1.5">
              <span className="w-2 h-2 rounded-full bg-gray-700" />
              <span className="text-gray-500 text-xs">No runs yet</span>
            </div>
          )}
          {lastUpdated && (
            <span className="text-gray-600 text-xs hidden sm:block">
              Updated {lastUpdated.toLocaleTimeString()}
            </span>
          )}
          <button
            onClick={runTrader}
            disabled={runState === 'running'}
            className={`text-xs font-medium rounded-lg px-3 py-1.5 transition-colors border ${
              runState === 'running'
                ? 'border-blue-700 text-blue-400 cursor-not-allowed'
                : runState === 'done'
                  ? 'border-emerald-700 text-emerald-400'
                  : runState === 'error'
                    ? 'border-red-700 text-red-400'
                    : 'border-gray-700 text-gray-400 hover:border-gray-500 hover:text-white'
            }`}
          >
            {runState === 'running'
              ? 'Running…'
              : runState === 'done'
                ? 'Done ✓'
                : runState === 'error'
                  ? 'Failed ✗'
                  : 'Run Trader'}
          </button>
          <button
            onClick={refresh}
            className="text-gray-400 hover:text-white text-xs border border-gray-700 hover:border-gray-500 rounded-lg px-3 py-1.5 transition-colors"
          >
            Refresh
          </button>
        </div>
      </div>

      {loading ? (
        <div className="flex items-center justify-center h-64">
          <div className="text-gray-600 text-sm">Loading portfolio data…</div>
        </div>
      ) : (
        <>
          {/* ── KPI Row ── */}
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
            <MetricCard label="Total Equity" value={usd(equity)} />
            <MetricCard
              label="Cash"
              value={usd(cash)}
              sub={`${((cash / equity) * 100).toFixed(1)}% of equity`}
            />
            <MetricCard
              label="Total Return"
              value={pct(totalReturn)}
              sub={`from ${usd(startingCapital)}`}
              accent={totalReturn >= 0 ? 'green' : 'red'}
            />
            <MetricCard
              label="Drawdown"
              value={`-${drawdown.toFixed(2)}%`}
              sub="from peak"
              accent={drawdown > 10 ? 'red' : drawdown > 5 ? 'neutral' : 'green'}
            />
            <MetricCard
              label="Open Positions"
              value={Object.keys(openPositions).length.toString()}
            />
            <MetricCard label="Total Trades" value={totalTrades.toString()} />
          </div>

          {/* ── Equity Chart ── */}
          <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
            <h2 className="text-xs text-gray-500 uppercase tracking-wider font-medium mb-4">
              Equity History
            </h2>
            {equityHistory.length > 1 ? (
              <ResponsiveContainer width="100%" height={240}>
                <AreaChart data={equityHistory} margin={{ top: 4, right: 8, left: 8, bottom: 4 }}>
                  <defs>
                    <linearGradient id="eqGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#34d399" stopOpacity={0.25} />
                      <stop offset="95%" stopColor="#34d399" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                  <XAxis
                    dataKey="date"
                    stroke="#374151"
                    tick={{ fill: '#6b7280', fontSize: 11 }}
                    tickLine={false}
                  />
                  <YAxis
                    stroke="#374151"
                    tick={{ fill: '#6b7280', fontSize: 11 }}
                    tickLine={false}
                    tickFormatter={(v: number) => `$${(v / 1000).toFixed(1)}k`}
                    domain={['auto', 'auto']}
                  />
                  <Tooltip content={<ChartTooltip />} />
                  <Area
                    type="monotone"
                    dataKey="equity"
                    stroke="#34d399"
                    strokeWidth={2}
                    fill="url(#eqGrad)"
                    dot={false}
                    activeDot={{ r: 4, fill: '#34d399', stroke: '#030712' }}
                  />
                </AreaChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-60 flex flex-col items-center justify-center gap-2">
                <div className="text-gray-600 text-sm">No equity history yet</div>
                <div className="text-gray-700 text-xs">
                  Run the trader to start tracking:{' '}
                  <code className="text-gray-500">python -m live_trader.main</code>
                </div>
              </div>
            )}
          </div>

          {/* ── Positions & Trades ── */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {/* Open Positions */}
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
              <h2 className="text-xs text-gray-500 uppercase tracking-wider font-medium mb-4 flex items-center gap-2">
                Open Positions ({Object.keys(openPositions).length})
                {Object.keys(livePrices).length > 0 && (
                  <span className="text-emerald-400 text-xs font-normal flex items-center gap-1">
                    <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse inline-block" />
                    live prices
                  </span>
                )}
              </h2>
              {Object.keys(openPositions).length > 0 ? (
                <div className="overflow-x-auto">
                  <table className="w-full text-sm">
                    <thead>
                      <tr className="text-gray-600 text-xs border-b border-gray-800">
                        <th className="text-left pb-2.5">Symbol</th>
                        <th className="text-right pb-2.5">Shares</th>
                        <th className="text-right pb-2.5">Avg Cost</th>
                        <th className="text-right pb-2.5">Current</th>
                        <th className="text-right pb-2.5">P&amp;L</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(openPositions).map(([sym, pos]) => {
                        const current = livePrices[sym] ?? pos.current
                        const pnlPct =
                          current != null
                            ? ((current - pos.avg_cost) / pos.avg_cost) * 100
                            : null
                        const pnlAbs =
                          current != null
                            ? (current - pos.avg_cost) * pos.shares
                            : null
                        return (
                          <tr
                            key={sym}
                            className="border-b border-gray-800/40 hover:bg-gray-800/20"
                          >
                            <td className="py-2.5 font-mono font-semibold text-white">{sym}</td>
                            <td className="py-2.5 text-right font-mono text-gray-300">
                              {pos.shares.toFixed(4)}
                            </td>
                            <td className="py-2.5 text-right font-mono text-gray-400">
                              {usd(pos.avg_cost)}
                            </td>
                            <td className="py-2.5 text-right font-mono text-gray-300">
                              {current != null ? usd(current) : <span className="text-gray-700">—</span>}
                            </td>
                            <td className="py-2.5 text-right font-mono">
                              {pnlPct != null ? (
                                <span className={pnlPct >= 0 ? 'text-emerald-400' : 'text-red-400'}>
                                  {pct(pnlPct)}
                                  {pnlAbs != null && (
                                    <span className="ml-1 text-xs opacity-70">
                                      ({pnlAbs >= 0 ? '+' : ''}
                                      {usd(pnlAbs)})
                                    </span>
                                  )}
                                </span>
                              ) : (
                                <span className="text-gray-700">—</span>
                              )}
                            </td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="h-24 flex items-center justify-center text-gray-600 text-sm">
                  No open positions
                </div>
              )}
            </div>

            {/* Recent Trades */}
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
              <h2 className="text-xs text-gray-500 uppercase tracking-wider font-medium mb-4">
                Recent Trades
              </h2>
              {recentTrades.length > 0 ? (
                <div className="overflow-x-auto">
                  <table className="w-full text-sm">
                    <thead>
                      <tr className="text-gray-600 text-xs border-b border-gray-800">
                        <th className="text-left pb-2.5">Action</th>
                        <th className="text-left pb-2.5">Symbol</th>
                        <th className="text-right pb-2.5">Shares</th>
                        <th className="text-right pb-2.5">Price</th>
                        <th className="text-right pb-2.5">Reason</th>
                      </tr>
                    </thead>
                    <tbody>
                      {recentTrades.map((t, i) => (
                        <tr key={i} className="border-b border-gray-800/40 hover:bg-gray-800/20">
                          <td className="py-2.5">
                            <Badge action={t.action} />
                          </td>
                          <td className="py-2.5 font-mono font-semibold text-white">{t.symbol}</td>
                          <td className="py-2.5 text-right font-mono text-gray-400">
                            {t.shares.toFixed(4)}
                          </td>
                          <td className="py-2.5 text-right font-mono text-gray-300">
                            {usd(t.price)}
                          </td>
                          <td className="py-2.5 text-right text-gray-500 text-xs max-w-[120px] truncate">
                            {t.reason}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="h-24 flex items-center justify-center text-gray-600 text-sm">
                  No trades yet
                </div>
              )}
            </div>
          </div>

          {/* ── Today's Decisions ── */}
          {decisions.filter((d) => d.action !== 'hold').length > 0 && (
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
              <h2 className="text-xs text-gray-500 uppercase tracking-wider font-medium mb-4">
                Today&apos;s Decisions — {latest?.date}
              </h2>
              <div className="flex flex-wrap gap-2">
                {decisions
                  .filter((d) => d.action !== 'hold')
                  .map((d, i) => (
                    <div
                      key={i}
                      className="bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-sm flex items-center gap-2"
                    >
                      <Badge action={d.action} />
                      <span className="font-mono font-semibold text-white">{d.symbol}</span>
                      <span className="text-gray-400 font-mono">{d.shares.toFixed(4)} sh</span>
                      <span className="text-gray-600 text-xs hidden sm:block">{d.reason}</span>
                    </div>
                  ))}
              </div>
            </div>
          )}

          {/* ── Strategy Signals ── */}
          {signals.length > 0 && (
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
              <h2 className="text-xs text-gray-500 uppercase tracking-wider font-medium mb-4">
                Strategy Signals — {latest?.date}
              </h2>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-3">
                {signals.map((s, i) => {
                  const isBuy = s.action === 'buy'
                  const isSell = s.action === 'sell'
                  const borderColor = isBuy
                    ? 'border-emerald-400/25'
                    : isSell
                      ? 'border-red-400/25'
                      : 'border-gray-700'
                  const barColor = isBuy ? 'bg-emerald-400' : isSell ? 'bg-red-400' : 'bg-gray-600'
                  return (
                    <div key={i} className={`border ${borderColor} rounded-lg p-3`}>
                      <div className="flex items-center justify-between mb-1">
                        <span className="font-mono font-bold text-white">{s.symbol}</span>
                        <Badge action={s.action} />
                      </div>
                      <div className="text-xs text-gray-500 mb-2 truncate">{s.reason}</div>
                      <div className="flex items-center gap-2">
                        <div className="flex-1 bg-gray-800 rounded-full h-1.5">
                          <div
                            className={`h-1.5 rounded-full ${barColor}`}
                            style={{ width: `${Math.min(s.strength * 100, 100)}%` }}
                          />
                        </div>
                        <span className="text-xs text-gray-500 font-mono w-9 text-right">
                          {(s.strength * 100).toFixed(0)}%
                        </span>
                      </div>
                    </div>
                  )
                })}
              </div>
            </div>
          )}

          {/* ── Footer ── */}
          <div className="text-center text-gray-700 text-xs py-2">
            Paper trading · Runs daily at 21:00 UTC · Auto-refreshes every 30s
          </div>
        </>
      )}

      {/* ── Bottom Drawer ── */}
      <div
        className={`fixed bottom-0 left-0 right-0 z-50 transition-transform duration-300 ease-in-out ${
          runOutput ? 'translate-y-0' : 'translate-y-full'
        }`}
      >
        <div
          className={`border-t ${
            runState === 'error' ? 'border-red-800' : 'border-emerald-800'
          } bg-gray-950`}
        >
          <div
            className={`flex items-center justify-between px-5 py-2.5 border-b ${
              runState === 'error' ? 'border-red-900/50' : 'border-emerald-900/50'
            }`}
          >
            <span
              className={`text-xs font-medium uppercase tracking-wider ${
                runState === 'error' ? 'text-red-400' : 'text-emerald-400'
              }`}
            >
              {runState === 'error' ? 'Trader — Failed' : 'Trader — Output'}
            </span>
            <button
              onClick={() => setRunOutput(null)}
              className="text-gray-500 hover:text-white text-xs px-2 py-0.5 rounded transition-colors"
            >
              ✕ Close
            </button>
          </div>
          <pre
            className={`px-5 py-4 text-xs font-mono whitespace-pre-wrap leading-relaxed max-h-64 overflow-y-auto ${
              runState === 'error' ? 'text-red-300' : 'text-emerald-300'
            }`}
          >
            {runOutput}
          </pre>
        </div>
      </div>
    </div>
  )
}
