'use client'

import { useCallback, useEffect, useRef, useState } from 'react'
import Link from 'next/link'
import {
  Area,
  Bar,
  CartesianGrid,
  Cell,
  ComposedChart,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { GroupTabs } from '@/components/GroupTabs'
import { WATCHLIST_TABS } from '@/lib/navGroups'

// ─── Constants ────────────────────────────────────────────────────────────────

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

const DEFAULT_COINS = [
  { symbol: 'BTC/USDT', name: 'Bitcoin' },
  { symbol: 'ETH/USDT', name: 'Ethereum' },
  { symbol: 'BNB/USDT', name: 'BNB' },
  { symbol: 'SOL/USDT', name: 'Solana' },
  { symbol: 'XRP/USDT', name: 'Ripple' },
  { symbol: 'ADA/USDT', name: 'Cardano' },
  { symbol: 'AVAX/USDT', name: 'Avalanche' },
  { symbol: 'DOGE/USDT', name: 'Dogecoin' },
  { symbol: 'TRX/USDT', name: 'TRON' },
  { symbol: 'DOT/USDT', name: 'Polkadot' },
  { symbol: 'MATIC/USDT', name: 'Polygon' },
  { symbol: 'LTC/USDT', name: 'Litecoin' },
  { symbol: 'LINK/USDT', name: 'Chainlink' },
  { symbol: 'UNI/USDT', name: 'Uniswap' },
  { symbol: 'ATOM/USDT', name: 'Cosmos' },
  { symbol: 'NEAR/USDT', name: 'NEAR Protocol' },
  { symbol: 'APT/USDT', name: 'Aptos' },
  { symbol: 'ARB/USDT', name: 'Arbitrum' },
  { symbol: 'OP/USDT', name: 'Optimism' },
  { symbol: 'INJ/USDT', name: 'Injective' },
]

const COMPARE_DEFAULTS = ['BTC/USDT', 'ETH/USDT', 'SOL/USDT', 'BNB/USDT']

const PERIOD_OPTIONS = [
  { label: '7D', days: 7 },
  { label: '1M', days: 30 },
  { label: '3M', days: 90 },
  { label: '6M', days: 180 },
  { label: '1Y', days: 365 },
]

const MA_COLORS: Record<string, string> = {
  sma20: '#fbbf24',
  sma50: '#60a5fa',
  sma200: '#a78bfa',
  ema9: '#f97316',
}

const COIN_COLORS = ['#34d399', '#60a5fa', '#f97316', '#a78bfa', '#f43f5e', '#facc15']

// ─── Types ────────────────────────────────────────────────────────────────────

interface Candle {
  date: string
  open: number | null
  high: number | null
  low: number | null
  close: number | null
  volume: number | null
  sma20: number | null
  sma50: number | null
  sma200: number | null
  ema9: number | null
  ema21: number | null
  bb_upper: number | null
  bb_mid: number | null
  bb_lower: number | null
  rsi: number | null
  macd: number | null
  macd_signal: number | null
  macd_hist: number | null
  atr: number | null
  vol_sma20: number | null
}

interface ChartData {
  symbol: string
  name: string
  current_price: number
  change_24h_pct: number
  change_7d_pct: number | null
  change_30d_pct: number | null
  change_90d_pct: number | null
  vol_30d_annualised_pct: number
  rsi_current: number | null
  trend_score: number
  atr_pct: number | null
  candles: Candle[]
}

interface CoinStat {
  symbol: string
  name: string
  price?: number
  change_24h_pct?: number | null
  change_7d_pct?: number | null
  change_30d_pct?: number | null
  rsi?: number | null
  vol_pct?: number
  above_sma200?: boolean | null
  error?: string
}

interface ComparePerf {
  symbol: string
  name: string
  total_return_pct: number
  volatility_pct: number
  sharpe: number
  rsi: number | null
}

interface CompareData {
  symbols: string[]
  performance: ComparePerf[]
  normalised: Record<string, number | null>[]
  correlations: Record<string, Record<string, number | null>>
}

// ─── Helpers ──────────────────────────────────────────────────────────────────

const usd = (v: number | null | undefined, decimals = 2) =>
  v == null ? '—' : new Intl.NumberFormat('en-US', {
    style: 'currency', currency: 'USD',
    minimumFractionDigits: v < 1 ? 4 : decimals,
    maximumFractionDigits: v < 1 ? 6 : decimals,
  }).format(v)

const pct = (v: number | null | undefined) =>
  v == null ? '—' : `${v >= 0 ? '+' : ''}${v.toFixed(2)}%`

const fix2 = (v: number | null | undefined) =>
  v == null ? '—' : v.toFixed(2)

const pctColor = (v: number | null | undefined) =>
  v == null ? 'text-gray-400' : v >= 0 ? 'text-emerald-400' : 'text-red-400'

// ─── Sub-components ───────────────────────────────────────────────────────────

function StatCard({ label, value, sub, accent }: {
  label: string; value: string; sub?: string
  accent?: 'green' | 'red' | 'yellow' | 'neutral'
}) {
  const col = accent === 'green' ? 'text-emerald-400'
            : accent === 'red' ? 'text-red-400'
            : accent === 'yellow' ? 'text-yellow-400'
            : 'text-white'
  return (
    <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
      <div className="text-gray-500 text-xs uppercase tracking-wider mb-1">{label}</div>
      <div className={`text-xl font-bold font-mono ${col}`}>{value}</div>
      {sub && <div className="text-gray-600 text-xs mt-0.5">{sub}</div>}
    </div>
  )
}

function RsiBadge({ rsi }: { rsi: number | null | undefined }) {
  if (rsi == null) return <span className="text-gray-500">—</span>
  const label = rsi >= 70 ? 'Overbought' : rsi <= 30 ? 'Oversold' : 'Neutral'
  const color = rsi >= 70 ? 'text-red-400' : rsi <= 30 ? 'text-emerald-400' : 'text-gray-300'
  return (
    <span className={`font-mono font-bold ${color}`}>
      {rsi.toFixed(1)} <span className="text-xs font-normal text-gray-500">({label})</span>
    </span>
  )
}

function TrendBadge({ score }: { score: number }) {
  const labels = ['Strong Down', 'Bearish', 'Mixed', 'Bullish', 'Strong Up']
  const colors = ['text-red-500', 'text-red-400', 'text-yellow-400', 'text-emerald-400', 'text-emerald-300']
  return (
    <span className={`font-medium ${colors[score]}`}>{labels[score]}</span>
  )
}

function ChartTooltipContent({ active, payload, label }: {
  active?: boolean; payload?: Array<{ name: string; value: number; color: string }>; label?: string
}) {
  if (!active || !payload?.length) return null
  return (
    <div className="bg-gray-900 border border-gray-700 rounded-lg p-3 text-xs shadow-xl space-y-1">
      <div className="text-gray-400 mb-1">{label}</div>
      {payload.map(p => (
        <div key={p.name} className="flex justify-between gap-4">
          <span style={{ color: p.color }}>{p.name}</span>
          <span className="font-mono text-white">{typeof p.value === 'number' ? p.value.toFixed(p.value > 100 ? 2 : 4) : p.value}</span>
        </div>
      ))}
    </div>
  )
}

// ─── Tab: Chart ───────────────────────────────────────────────────────────────

function ChartTab({ data, showBB, showMAs }: {
  data: ChartData; showBB: boolean; showMAs: boolean
}) {
  const candles = data.candles

  return (
    <div className="space-y-4">
      {/* Price chart */}
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-sm font-medium text-gray-300">Price Chart (USD)</h3>
          <div className="flex gap-3 text-xs">
            {showMAs && Object.entries(MA_COLORS).map(([k, c]) => (
              <span key={k} className="flex items-center gap-1 text-gray-500">
                <span className="w-3 h-0.5 inline-block" style={{ backgroundColor: c }} />
                {k.toUpperCase()}
              </span>
            ))}
            {showBB && <span className="text-gray-500 text-xs">• BB bands</span>}
          </div>
        </div>
        <ResponsiveContainer width="100%" height={300}>
          <ComposedChart data={candles}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
            <XAxis dataKey="date" tick={{ fontSize: 10, fill: '#6b7280' }}
                   tickFormatter={d => d?.substring(5)} interval="preserveStartEnd" />
            <YAxis tick={{ fontSize: 10, fill: '#6b7280' }} width={70}
                   tickFormatter={v => usd(v, 0)} domain={['auto', 'auto']} />
            <Tooltip content={<ChartTooltipContent />} />
            {showBB && (
              <>
                <Area dataKey="bb_upper" fill="#6b728010" stroke="#6b728040" strokeWidth={1} dot={false} name="BB Upper" />
                <Area dataKey="bb_lower" fill="#6b728010" stroke="#6b728040" strokeWidth={1} dot={false} name="BB Lower" />
              </>
            )}
            <Line type="monotone" dataKey="close" stroke="#34d399" dot={false} strokeWidth={2} name="Price" connectNulls />
            {showMAs && (
              <>
                <Line type="monotone" dataKey="sma20" stroke={MA_COLORS.sma20} dot={false} strokeWidth={1} name="SMA20" connectNulls />
                <Line type="monotone" dataKey="sma50" stroke={MA_COLORS.sma50} dot={false} strokeWidth={1} name="SMA50" connectNulls />
                <Line type="monotone" dataKey="sma200" stroke={MA_COLORS.sma200} dot={false} strokeWidth={1.5} name="SMA200" connectNulls strokeDasharray="4 4" />
                <Line type="monotone" dataKey="ema9" stroke={MA_COLORS.ema9} dot={false} strokeWidth={1} name="EMA9" connectNulls />
              </>
            )}
          </ComposedChart>
        </ResponsiveContainer>
      </div>

      {/* Volume */}
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
        <h3 className="text-sm font-medium text-gray-300 mb-3">Volume</h3>
        <ResponsiveContainer width="100%" height={100}>
          <ComposedChart data={candles}>
            <XAxis dataKey="date" hide />
            <YAxis tick={{ fontSize: 9, fill: '#6b7280' }} width={60}
                   tickFormatter={v => v >= 1e9 ? `${(v / 1e9).toFixed(1)}B` : v >= 1e6 ? `${(v / 1e6).toFixed(0)}M` : String(v)} />
            <Tooltip content={<ChartTooltipContent />} />
            <Bar dataKey="volume" fill="#374151" name="Volume">
              {candles.map((c, i) => (
                <Cell key={i} fill={(c.close ?? 0) >= (c.open ?? 0) ? '#34d39950' : '#f8717150'} />
              ))}
            </Bar>
            <Line type="monotone" dataKey="vol_sma20" stroke="#60a5fa" dot={false} strokeWidth={1} name="Vol SMA20" connectNulls />
          </ComposedChart>
        </ResponsiveContainer>
      </div>

      {/* RSI */}
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
        <h3 className="text-sm font-medium text-gray-300 mb-3">RSI (14)</h3>
        <ResponsiveContainer width="100%" height={120}>
          <LineChart data={candles}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
            <XAxis dataKey="date" tick={{ fontSize: 10, fill: '#6b7280' }}
                   tickFormatter={d => d?.substring(5)} interval="preserveStartEnd" />
            <YAxis domain={[0, 100]} tick={{ fontSize: 10, fill: '#6b7280' }} width={30} ticks={[30, 50, 70]} />
            <Tooltip content={<ChartTooltipContent />} />
            <ReferenceLine y={70} stroke="#f8717160" strokeDasharray="4 4" />
            <ReferenceLine y={30} stroke="#34d39960" strokeDasharray="4 4" />
            <ReferenceLine y={50} stroke="#6b728040" strokeDasharray="2 2" />
            <Line type="monotone" dataKey="rsi" stroke="#a78bfa" dot={false} strokeWidth={1.5} name="RSI" connectNulls />
          </LineChart>
        </ResponsiveContainer>
      </div>

      {/* MACD */}
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
        <h3 className="text-sm font-medium text-gray-300 mb-3">MACD (12, 26, 9)</h3>
        <ResponsiveContainer width="100%" height={120}>
          <ComposedChart data={candles}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
            <XAxis dataKey="date" tick={{ fontSize: 10, fill: '#6b7280' }}
                   tickFormatter={d => d?.substring(5)} interval="preserveStartEnd" />
            <YAxis tick={{ fontSize: 10, fill: '#6b7280' }} width={50} tickFormatter={v => v.toFixed(0)} />
            <Tooltip content={<ChartTooltipContent />} />
            <ReferenceLine y={0} stroke="#6b7280" />
            <Bar dataKey="macd_hist" name="Histogram">
              {candles.map((c, i) => (
                <Cell key={i} fill={(c.macd_hist ?? 0) >= 0 ? '#34d39960' : '#f8717160'} />
              ))}
            </Bar>
            <Line type="monotone" dataKey="macd" stroke="#60a5fa" dot={false} strokeWidth={1.5} name="MACD" connectNulls />
            <Line type="monotone" dataKey="macd_signal" stroke="#f97316" dot={false} strokeWidth={1} name="Signal" connectNulls />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}

// ─── Tab: Compare ─────────────────────────────────────────────────────────────

function CompareTab({ symbols }: { symbols: string[] }) {
  const [compareData, setCompareData] = useState<CompareData | null>(null)
  const [loading, setLoading] = useState(false)
  const [days, setDays] = useState(90)
  const [selected, setSelected] = useState<Set<string>>(new Set(COMPARE_DEFAULTS))

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const res = await fetch(`${API}/api/crypto/compare`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ symbols: Array.from(selected), days }),
      })
      if (res.ok) setCompareData(await res.json())
    } catch { /* ignore */ } finally {
      setLoading(false)
    }
  }, [selected, days])

  useEffect(() => { load() }, [load])

  const toggle = (sym: string) => {
    setSelected(prev => {
      const next = new Set(prev)
      if (next.has(sym)) { if (next.size > 1) next.delete(sym) }
      else next.add(sym)
      return next
    })
  }

  return (
    <div className="space-y-4">
      {/* Coin picker */}
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
        <div className="flex flex-wrap gap-2 mb-3">
          {symbols.map((sym, i) => (
            <button key={sym}
              onClick={() => toggle(sym)}
              className={`px-2.5 py-1 rounded-lg text-xs border transition-colors ${
                selected.has(sym)
                  ? 'border-transparent text-black font-medium'
                  : 'bg-gray-800 border-gray-700 text-gray-400 hover:border-gray-500'
              }`}
              style={selected.has(sym) ? { backgroundColor: COIN_COLORS[i % COIN_COLORS.length] } : {}}
            >
              {sym.replace('/USDT', '')}
            </button>
          ))}
        </div>
        <div className="flex gap-2">
          {PERIOD_OPTIONS.map(p => (
            <button key={p.label}
              onClick={() => setDays(p.days)}
              className={`px-3 py-1 rounded text-xs transition-colors ${
                days === p.days ? 'bg-blue-600 text-white' : 'bg-gray-800 text-gray-400 hover:bg-gray-700'
              }`}
            >
              {p.label}
            </button>
          ))}
        </div>
      </div>

      {loading && (
        <div className="flex items-center justify-center py-16 text-gray-600">
          <span className="animate-spin mr-2">⟳</span> Fetching comparison data…
        </div>
      )}

      {compareData && !loading && (
        <>
          {/* Normalised chart */}
          <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
            <h3 className="text-sm font-medium text-gray-300 mb-3">Normalised Performance (base 100)</h3>
            <ResponsiveContainer width="100%" height={280}>
              <LineChart data={compareData.normalised}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                <XAxis dataKey="date" tick={{ fontSize: 10, fill: '#6b7280' }}
                       tickFormatter={d => d?.substring(5)} interval="preserveStartEnd" />
                <YAxis tick={{ fontSize: 10, fill: '#6b7280' }} width={45} />
                <ReferenceLine y={100} stroke="#6b728040" strokeDasharray="3 3" />
                <Tooltip content={<ChartTooltipContent />} />
                {compareData.symbols.map((sym, i) => (
                  <Line key={sym} type="monotone" dataKey={sym}
                        stroke={COIN_COLORS[i % COIN_COLORS.length]}
                        dot={false} strokeWidth={1.5}
                        name={sym.replace('/USDT', '')} connectNulls />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>

          {/* Performance table */}
          <div className="bg-gray-900 border border-gray-800 rounded-xl overflow-hidden">
            <div className="px-4 py-3 border-b border-gray-800">
              <h3 className="text-sm font-medium text-gray-300">Performance Comparison</h3>
            </div>
            <table className="w-full text-sm">
              <thead>
                <tr className="text-gray-500 text-xs border-b border-gray-800">
                  <th className="text-left py-2 px-4">Coin</th>
                  <th className="text-right py-2 px-3">Return ({days}d)</th>
                  <th className="text-right py-2 px-3">Volatility</th>
                  <th className="text-right py-2 px-3">Sharpe</th>
                  <th className="text-right py-2 px-4">RSI</th>
                </tr>
              </thead>
              <tbody>
                {compareData.performance.map((p, i) => (
                  <tr key={p.symbol} className="border-b border-gray-800/50 hover:bg-gray-800/30">
                    <td className="py-2 px-4">
                      <div className="flex items-center gap-2">
                        <div className="w-2 h-2 rounded-full"
                             style={{ backgroundColor: COIN_COLORS[i % COIN_COLORS.length] }} />
                        <span className="font-mono font-bold text-white">{p.symbol.replace('/USDT', '')}</span>
                        <span className="text-gray-500 text-xs">{p.name}</span>
                      </div>
                    </td>
                    <td className={`text-right py-2 px-3 font-mono font-medium ${pctColor(p.total_return_pct)}`}>
                      {pct(p.total_return_pct)}
                    </td>
                    <td className="text-right py-2 px-3 font-mono text-gray-300">{p.volatility_pct.toFixed(1)}%</td>
                    <td className={`text-right py-2 px-3 font-mono font-medium ${p.sharpe >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>
                      {fix2(p.sharpe)}
                    </td>
                    <td className="text-right py-2 px-4"><RsiBadge rsi={p.rsi} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Correlation matrix */}
          <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
            <h3 className="text-sm font-medium text-gray-300 mb-3">Correlation Matrix</h3>
            <div className="overflow-x-auto">
              <table className="text-xs">
                <thead>
                  <tr>
                    <th className="w-16" />
                    {compareData.symbols.map(s => (
                      <th key={s} className="text-gray-400 text-center px-2 py-1 font-mono">
                        {s.replace('/USDT', '')}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {compareData.symbols.map(s1 => (
                    <tr key={s1}>
                      <td className="text-gray-400 font-mono pr-3 py-1">{s1.replace('/USDT', '')}</td>
                      {compareData.symbols.map(s2 => {
                        const v = compareData.correlations[s1]?.[s2]
                        const abs = v != null ? Math.abs(v) : 0
                        const bg = s1 === s2 ? 'bg-gray-700'
                          : abs > 0.8 ? (v! > 0 ? 'bg-emerald-900/60' : 'bg-red-900/60')
                          : abs > 0.5 ? (v! > 0 ? 'bg-emerald-900/30' : 'bg-red-900/30')
                          : 'bg-gray-800/40'
                        return (
                          <td key={s2} className={`text-center px-2 py-1 rounded ${bg}`}>
                            <span className="font-mono text-gray-300">
                              {v != null ? v.toFixed(2) : '—'}
                            </span>
                          </td>
                        )
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  )
}

// ─── Tab: Market Overview ─────────────────────────────────────────────────────

function OverviewTab() {
  const [stats, setStats] = useState<CoinStat[]>([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    const syms = DEFAULT_COINS.slice(0, 12).map(c => c.symbol).join(',')
    fetch(`${API}/api/crypto/stats?symbols=${encodeURIComponent(syms)}&days=90`)
      .then(r => r.ok ? r.json() : null)
      .then(d => { if (d) setStats(d.stats) })
      .catch(() => {})
      .finally(() => setLoading(false))
  }, [])

  if (loading) return (
    <div className="flex items-center justify-center py-24 text-gray-600">
      <span className="animate-spin mr-2">⟳</span> Loading market overview…
    </div>
  )

  return (
    <div className="bg-gray-900 border border-gray-800 rounded-xl overflow-hidden">
      <div className="px-4 py-3 border-b border-gray-800">
        <h3 className="text-sm font-medium text-gray-300">Crypto Market Overview</h3>
      </div>
      <table className="w-full text-sm">
        <thead>
          <tr className="text-gray-500 text-xs border-b border-gray-800">
            <th className="text-left py-2 px-4">Coin</th>
            <th className="text-right py-2 px-3">Price</th>
            <th className="text-right py-2 px-3">24H</th>
            <th className="text-right py-2 px-3">7D</th>
            <th className="text-right py-2 px-3">30D</th>
            <th className="text-right py-2 px-3">RSI</th>
            <th className="text-right py-2 px-3">Volatility</th>
            <th className="text-right py-2 px-4">Trend</th>
          </tr>
        </thead>
        <tbody>
          {stats.map(s => (
            <tr key={s.symbol} className="border-b border-gray-800/50 hover:bg-gray-800/30 transition-colors">
              <td className="py-2.5 px-4">
                <div className="font-mono font-bold text-white">{s.symbol.replace('/USDT', '')}</div>
                <div className="text-gray-500 text-xs">{s.name}</div>
              </td>
              <td className="text-right py-2.5 px-3 font-mono text-white">{usd(s.price)}</td>
              <td className={`text-right py-2.5 px-3 font-mono text-sm ${pctColor(s.change_24h_pct)}`}>
                {pct(s.change_24h_pct)}
              </td>
              <td className={`text-right py-2.5 px-3 font-mono text-sm ${pctColor(s.change_7d_pct)}`}>
                {pct(s.change_7d_pct)}
              </td>
              <td className={`text-right py-2.5 px-3 font-mono text-sm ${pctColor(s.change_30d_pct)}`}>
                {pct(s.change_30d_pct)}
              </td>
              <td className="text-right py-2.5 px-3"><RsiBadge rsi={s.rsi} /></td>
              <td className="text-right py-2.5 px-3 font-mono text-gray-400 text-sm">
                {s.vol_pct != null ? `${s.vol_pct.toFixed(1)}%` : '—'}
              </td>
              <td className="text-right py-2.5 px-4 text-xs">
                {s.above_sma200 == null ? <span className="text-gray-600">—</span>
                  : s.above_sma200
                    ? <span className="text-emerald-400">Above SMA200</span>
                    : <span className="text-red-400">Below SMA200</span>}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

// ─── Main Page ────────────────────────────────────────────────────────────────

export default function CryptoPage() {
  const [coins, setCoins] = useState(DEFAULT_COINS)
  const [selected, setSelected] = useState('BTC/USDT')
  const [days, setDays] = useState(90)
  const [tab, setTab] = useState<'chart' | 'compare' | 'overview'>('overview')
  const [chartData, setChartData] = useState<ChartData | null>(null)
  const [loading, setLoading] = useState(false)
  const [showBB, setShowBB] = useState(false)
  const [showMAs, setShowMAs] = useState(true)
  const abortRef = useRef<AbortController | null>(null)

  // Load supported coins from backend
  useEffect(() => {
    fetch(`${API}/api/crypto/coins`)
      .then(r => r.ok ? r.json() : null)
      .then(d => { if (d?.coins?.length) setCoins(d.coins) })
      .catch(() => {})
  }, [])

  const loadChart = useCallback(async (symbol: string, numDays: number) => {
    abortRef.current?.abort()
    abortRef.current = new AbortController()
    setLoading(true)
    setChartData(null)
    try {
      const res = await fetch(
        `${API}/api/crypto/chart?symbol=${encodeURIComponent(symbol)}&days=${numDays}`,
        { signal: abortRef.current.signal },
      )
      if (res.ok) setChartData(await res.json())
    } catch (e) {
      if ((e as Error).name !== 'AbortError') console.error(e)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    if (tab === 'chart') loadChart(selected, days)
  }, [selected, days, tab, loadChart])

  const coin = coins.find(c => c.symbol === selected)

  return (
    <div className="min-h-screen bg-gray-950 text-gray-100 p-6">
      <GroupTabs tabs={WATCHLIST_TABS} />
      {/* ── Header ── */}
      <div className="flex flex-wrap items-center justify-between gap-3 mb-6">
        <div>
          <h1 className="text-2xl font-bold">Crypto Analysis</h1>
          <p className="text-gray-500 text-sm mt-0.5">Technical analysis and comparison for crypto assets</p>
        </div>
        <div className="flex items-center gap-3">
          <Link href="/" className="text-gray-500 hover:text-gray-300 text-sm">← Dashboard</Link>
          <Link href="/scanner" className="text-gray-500 hover:text-gray-300 text-sm">Scanner →</Link>
          <Link href="/paper" className="text-gray-500 hover:text-gray-300 text-sm">Paper Trading →</Link>
        </div>
      </div>

      {/* ── Tabs ── */}
      <div className="flex gap-1 mb-6 bg-gray-900 border border-gray-800 rounded-xl p-1 w-fit">
        {[
          { key: 'overview', label: 'Market Overview' },
          { key: 'chart', label: 'Chart & Indicators' },
          { key: 'compare', label: 'Compare Coins' },
        ].map(t => (
          <button key={t.key}
            onClick={() => setTab(t.key as typeof tab)}
            className={`px-4 py-2 rounded-lg text-sm transition-colors ${
              tab === t.key ? 'bg-blue-600 text-white font-medium' : 'text-gray-400 hover:text-white'
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {/* ── Chart tab controls ── */}
      {tab === 'chart' && (
        <div className="flex flex-wrap items-center gap-3 mb-4">
          {/* Coin selector */}
          <select
            value={selected}
            onChange={e => setSelected(e.target.value)}
            className="bg-gray-900 border border-gray-700 rounded-lg px-3 py-2 text-sm focus:outline-none focus:border-blue-500"
          >
            {coins.map(c => (
              <option key={c.symbol} value={c.symbol}>
                {c.symbol.replace('/USDT', '')} — {c.name}
              </option>
            ))}
          </select>

          {/* Period */}
          <div className="flex gap-1">
            {PERIOD_OPTIONS.map(p => (
              <button key={p.label}
                onClick={() => setDays(p.days)}
                className={`px-3 py-2 rounded-lg text-xs transition-colors ${
                  days === p.days ? 'bg-blue-600 text-white' : 'bg-gray-900 border border-gray-700 text-gray-400 hover:border-gray-500'
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>

          {/* Overlays */}
          <label className="flex items-center gap-1.5 text-xs text-gray-400 cursor-pointer select-none">
            <input type="checkbox" checked={showMAs} onChange={e => setShowMAs(e.target.checked)}
                   className="accent-blue-500" />
            Moving Averages
          </label>
          <label className="flex items-center gap-1.5 text-xs text-gray-400 cursor-pointer select-none">
            <input type="checkbox" checked={showBB} onChange={e => setShowBB(e.target.checked)}
                   className="accent-blue-500" />
            Bollinger Bands
          </label>
        </div>
      )}

      {/* ── Chart tab: stats row ── */}
      {tab === 'chart' && chartData && (
        <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-8 gap-3 mb-4">
          <StatCard label="Price" value={usd(chartData.current_price)}
                    sub={coin?.name} accent="neutral" />
          <StatCard label="24H" value={pct(chartData.change_24h_pct)}
                    accent={chartData.change_24h_pct >= 0 ? 'green' : 'red'} />
          <StatCard label="7D" value={pct(chartData.change_7d_pct)}
                    accent={(chartData.change_7d_pct ?? 0) >= 0 ? 'green' : 'red'} />
          <StatCard label="30D" value={pct(chartData.change_30d_pct)}
                    accent={(chartData.change_30d_pct ?? 0) >= 0 ? 'green' : 'red'} />
          <StatCard label="90D" value={pct(chartData.change_90d_pct)}
                    accent={(chartData.change_90d_pct ?? 0) >= 0 ? 'green' : 'red'} />
          <StatCard label="RSI (14)"
                    value={chartData.rsi_current != null ? chartData.rsi_current.toFixed(1) : '—'}
                    sub={chartData.rsi_current != null
                      ? chartData.rsi_current >= 70 ? 'Overbought'
                      : chartData.rsi_current <= 30 ? 'Oversold' : 'Neutral'
                      : undefined}
                    accent={chartData.rsi_current != null
                      ? chartData.rsi_current >= 70 ? 'red'
                      : chartData.rsi_current <= 30 ? 'green' : 'neutral'
                      : 'neutral'} />
          <StatCard label="Ann. Volatility"
                    value={`${chartData.vol_30d_annualised_pct.toFixed(1)}%`}
                    accent={chartData.vol_30d_annualised_pct > 80 ? 'red'
                          : chartData.vol_30d_annualised_pct > 50 ? 'yellow' : 'green'} />
          <StatCard label="Trend"
                    value={['↓↓', '↓', '→', '↑', '↑↑'][chartData.trend_score]}
                    sub={['Strong Down', 'Bearish', 'Mixed', 'Bullish', 'Strong Up'][chartData.trend_score]}
                    accent={chartData.trend_score >= 3 ? 'green'
                          : chartData.trend_score <= 1 ? 'red' : 'yellow'} />
        </div>
      )}

      {tab === 'chart' && loading && (
        <div className="flex items-center justify-center py-24 text-gray-600">
          <span className="animate-spin mr-2">⟳</span> Fetching {selected} data…
        </div>
      )}

      {tab === 'chart' && !loading && chartData && (
        <ChartTab data={chartData} showBB={showBB} showMAs={showMAs} />
      )}

      {tab === 'chart' && !loading && !chartData && (
        <div className="flex flex-col items-center justify-center py-24 text-gray-600">
          <p className="text-lg mb-2">Select a coin and click a period to load the chart</p>
          <p className="text-xs text-gray-700">Data is fetched live from Binance via ccxt</p>
        </div>
      )}

      {tab === 'compare' && (
        <CompareTab symbols={coins.map(c => c.symbol)} />
      )}

      {tab === 'overview' && <OverviewTab />}
    </div>
  )
}
