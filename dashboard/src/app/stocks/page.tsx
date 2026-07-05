'use client'

import Link from 'next/link'
import { Suspense, useCallback, useEffect, useRef, useState } from 'react'
import { useSearchParams } from 'next/navigation'
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { formatSydneyTime, sydneyMinuteBucket } from '@/lib/datetime'
import { GroupTabs } from '@/components/GroupTabs'
import { WATCHLIST_TABS } from '@/lib/navGroups'
import { loadPinned, savePinned } from '@/lib/watchlist'

// ─── Types ────────────────────────────────────────────────────────────────────

interface Tick {
  symbol: string
  price: number
  prev_close: number
  change: number
  change_pct: number
  timestamp: string
  error?: string
}

interface Bar {
  time: string
  price: number
  sma20?: number | null
  sma50?: number | null
  ema9?: number | null
  vwap?: number | null
}

type IndicatorKey = 'sma20' | 'sma50' | 'ema9' | 'vwap'

interface Indicator {
  key: IndicatorKey
  label: string
  color: string
  dash?: string
}

type Timeframe = 'intraday' | '1W' | '1M' | '3M' | '6M' | '1Y' | '5Y' | 'MAX'

interface TimeframeOption {
  key: Timeframe
  label: string
}

// ─── Constants ────────────────────────────────────────────────────────────────

const INDICATORS: Indicator[] = [
  { key: 'sma20', label: 'SMA 20', color: '#60a5fa' },
  { key: 'sma50', label: 'SMA 50', color: '#f59e0b', dash: '6 3' },
  { key: 'ema9',  label: 'EMA 9',  color: '#a78bfa' },
  { key: 'vwap',  label: 'VWAP',   color: '#fb923c', dash: '4 2' },
]

const TIMEFRAMES: TimeframeOption[] = [
  { key: 'intraday', label: 'Intraday' },
  { key: '1W',  label: '1W' },
  { key: '1M',  label: '1M' },
  { key: '3M',  label: '3M' },
  { key: '6M',  label: '6M' },
  { key: '1Y',  label: '1Y' },
  { key: '5Y',  label: '5Y' },
  { key: 'MAX', label: 'MAX' },
]

// Only intraday bars carry a same-session VWAP — hide it everywhere else.
const isIntraday = (tf: Timeframe) => tf === 'intraday'

const BACKEND = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

// ─── Helpers ──────────────────────────────────────────────────────────────────

const usd = (v: number) =>
  new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', minimumFractionDigits: 2 }).format(v)

const pct = (v: number) => `${v >= 0 ? '+' : ''}${v.toFixed(2)}%`

function tickColor(tick: Tick | undefined): string {
  if (!tick) return '#6b7280'
  return tick.change >= 0 ? '#34d399' : '#f87171'
}

function tickColorClass(tick: Tick | undefined): string {
  if (!tick) return 'text-gray-500'
  return tick.change >= 0 ? 'text-emerald-400' : 'text-red-400'
}

// Bar.time is "HH:MM"-sliceable ISO for intraday, or a plain "YYYY-MM-DD" date otherwise.
function formatBarLabel(time: string, tf: Timeframe, short: boolean): string {
  if (isIntraday(tf)) return time.slice(11, 16)
  const d = new Date(time)
  if (isNaN(d.getTime())) return time
  if (short && (tf === '5Y' || tf === 'MAX')) return d.toLocaleDateString('en-US', { month: 'short', year: '2-digit' })
  if (short) return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric' })
  return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' })
}

// ─── Sparkline ────────────────────────────────────────────────────────────────

function Sparkline({ prices, color }: { prices: number[]; color: string }) {
  if (prices.length < 2) return <div className="w-20 h-8" />
  const W = 80, H = 32
  const min = Math.min(...prices)
  const max = Math.max(...prices)
  const range = max - min || 1
  const pts = prices
    .map((p, i) => `${(i / (prices.length - 1)) * W},${H - ((p - min) / range) * (H - 2) + 1}`)
    .join(' ')
  return (
    <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} className="overflow-visible shrink-0">
      <polyline
        points={pts}
        fill="none"
        stroke={color}
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  )
}

// ─── Stock tile ───────────────────────────────────────────────────────────────

function StockTile({
  symbol,
  tick,
  sparkline,
  connected,
  selected,
  onSelect,
  onUnpin,
}: {
  symbol: string
  tick: Tick | undefined
  sparkline: number[]
  connected: boolean
  selected: boolean
  onSelect: (sym: string) => void
  onUnpin: (sym: string) => void
}) {
  const color   = tickColor(tick)
  const colorCls = tickColorClass(tick)

  const borderCls = selected
    ? 'ring-1 ring-offset-0 bg-gray-800/60'
    : 'border-gray-800 hover:border-gray-600 bg-gray-900'

  return (
    <button
      onClick={() => onSelect(symbol)}
      className={`relative w-full text-left rounded-xl border p-4 transition-all ${borderCls}`}
      style={selected ? { borderColor: color + '80', boxShadow: `0 0 0 1px ${color}40` } : {}}
    >
      {/* Remove button */}
      <span
        role="button"
        tabIndex={0}
        onClick={(e) => { e.stopPropagation(); onUnpin(symbol) }}
        onKeyDown={(e) => { if (e.key === 'Enter') { e.stopPropagation(); onUnpin(symbol) } }}
        className="absolute top-2.5 right-2.5 text-gray-600 hover:text-gray-300 text-xs px-1 py-0.5 rounded transition-colors leading-none"
        aria-label={`Unpin ${symbol}`}
      >
        ✕
      </span>

      {/* Symbol + live dot */}
      <div className="flex items-center gap-1.5 mb-2 pr-5">
        <span
          className={`w-1.5 h-1.5 rounded-full shrink-0 ${connected ? 'bg-emerald-400 animate-pulse' : 'bg-gray-600'}`}
        />
        <span className="font-mono font-bold text-white text-sm tracking-wide">{symbol}</span>
      </div>

      {/* Price */}
      <div className="font-mono font-bold text-white text-xl tabular-nums mb-1.5">
        {tick ? usd(tick.price) : <span className="text-gray-600 animate-pulse">—</span>}
      </div>

      {/* Change + sparkline */}
      <div className="flex items-end justify-between gap-2">
        <div className="flex flex-col gap-0.5">
          <span className={`text-xs font-mono font-medium ${colorCls}`}>
            {tick ? `${tick.change >= 0 ? '+' : ''}${usd(tick.change)}` : '—'}
          </span>
          <span className={`text-xs font-mono ${colorCls}`}>
            {tick ? pct(tick.change_pct) : ''}
          </span>
        </div>
        <Sparkline prices={sparkline} color={color} />
      </div>
    </button>
  )
}

// ─── Chart tooltip ────────────────────────────────────────────────────────────

interface TooltipEntry {
  dataKey: string
  name: string
  value: number | null | undefined
  color: string
}

function ChartTooltip({
  active,
  payload,
  label,
  activeIndicators,
  accentColor,
  timeframe,
}: {
  active?: boolean
  payload?: TooltipEntry[]
  label?: string
  activeIndicators: Set<IndicatorKey>
  accentColor: string
  timeframe: Timeframe
}) {
  if (!active || !payload?.length) return null
  const time = label ? formatBarLabel(label, timeframe, false) : ''
  const priceEntry = payload.find((p) => p.dataKey === 'price')
  const indicatorEntries = INDICATORS
    .filter((ind) => (ind.key !== 'vwap' || isIntraday(timeframe)) && activeIndicators.has(ind.key))
    .map((ind) => ({
      ...ind,
      value: payload.find((p) => p.dataKey === ind.key)?.value ?? null,
    }))
  return (
    <div className="bg-gray-900 border border-gray-700 rounded-lg p-3 text-xs shadow-xl min-w-[140px]">
      <div className="text-gray-400 mb-2 font-medium">{time}</div>
      {priceEntry?.value != null && (
        <div className="flex justify-between gap-4 mb-1">
          <span style={{ color: accentColor }} className="font-semibold">Price</span>
          <span className="font-mono text-white">{usd(priceEntry.value)}</span>
        </div>
      )}
      {indicatorEntries.map(
        (ind) =>
          ind.value != null && (
            <div key={ind.key} className="flex justify-between gap-4">
              <span style={{ color: ind.color }}>{ind.label}</span>
              <span className="font-mono text-gray-200">{usd(ind.value)}</span>
            </div>
          ),
      )}
    </div>
  )
}

// ─── Indicator toggle ─────────────────────────────────────────────────────────

function IndicatorToggle({
  indicator,
  active,
  onToggle,
}: {
  indicator: Indicator
  active: boolean
  onToggle: () => void
}) {
  return (
    <button
      onClick={onToggle}
      className={`flex items-center gap-1.5 px-2.5 py-1 rounded-md border text-xs font-medium transition-all ${
        active ? 'border-transparent opacity-100' : 'border-gray-700 opacity-40 hover:opacity-60'
      }`}
      style={active ? { borderColor: indicator.color + '55', backgroundColor: indicator.color + '18' } : {}}
    >
      <span
        className="inline-block w-5"
        style={
          indicator.dash
            ? { height: 0, borderTop: `2px dashed ${active ? indicator.color : '#6b7280'}` }
            : { height: '2px', backgroundColor: active ? indicator.color : '#6b7280' }
        }
      />
      <span style={{ color: active ? indicator.color : '#6b7280' }}>{indicator.label}</span>
    </button>
  )
}

// ─── Timeframe selector ───────────────────────────────────────────────────────

function TimeframeSelector({
  value,
  onChange,
}: {
  value: Timeframe
  onChange: (tf: Timeframe) => void
}) {
  return (
    <div className="flex gap-1 overflow-x-auto -mx-1 px-1 pb-0.5" style={{ scrollbarWidth: 'none' }}>
      {TIMEFRAMES.map((tf) => (
        <button
          key={tf.key}
          onClick={() => onChange(tf.key)}
          className={`shrink-0 px-2.5 py-1 rounded-md text-xs font-semibold transition-colors ${
            value === tf.key
              ? 'bg-gray-700 text-white'
              : 'text-gray-500 hover:text-gray-300 hover:bg-gray-800/60'
          }`}
        >
          {tf.label}
        </button>
      ))}
    </div>
  )
}

// ─── Page ─────────────────────────────────────────────────────────────────────

function StocksPageInner() {
  const searchParams = useSearchParams()

  // ── Watchlist state ──────────────────────────────────────────────────────────
  const [pinnedSymbols, setPinnedSymbols] = useState<string[]>([])
  const [ticks,         setTicks]         = useState<Record<string, Tick>>({})
  const [sparklines,    setSparklines]    = useState<Record<string, number[]>>({})
  const [connectedSet,  setConnectedSet]  = useState<Set<string>>(new Set())

  // ── Search ───────────────────────────────────────────────────────────────────
  const [input, setInput] = useState('')

  // ── Chart state ──────────────────────────────────────────────────────────────
  const [selectedSymbol,   setSelectedSymbol]   = useState<string | null>(null)
  const [timeframe,        setTimeframe]        = useState<Timeframe>('intraday')
  const [bars,             setBars]             = useState<Bar[]>([])
  const [loadingChart,     setLoadingChart]     = useState(false)
  const [chartError,       setChartError]       = useState<string | null>(null)
  const [activeIndicators, setActiveIndicators] = useState<Set<IndicatorKey>>(
    new Set(['sma20', 'ema9', 'vwap']),
  )

  // ── Refs ─────────────────────────────────────────────────────────────────────
  const esMapRef         = useRef<Record<string, EventSource>>({})
  const chartIntervalRef = useRef<ReturnType<typeof setInterval> | null>(null)
  const barsCacheRef     = useRef<Map<string, Bar[]>>(new Map())
  const fetchSeqRef      = useRef(0)

  // ── SSE management ───────────────────────────────────────────────────────────
  const openSSE = useCallback((sym: string) => {
    if (esMapRef.current[sym]) return
    const es = new EventSource(`${BACKEND}/api/stock/stream?symbol=${sym}`)
    esMapRef.current[sym] = es

    es.onopen = () =>
      setConnectedSet((prev) => new Set([...prev, sym]))

    es.onerror = () =>
      setConnectedSet((prev) => { const s = new Set(prev); s.delete(sym); return s })

    es.onmessage = (e) => {
      const data = JSON.parse(e.data) as Tick
      if (data.error) return
      setConnectedSet((prev) => new Set([...prev, sym]))
      setTicks((prev) => ({ ...prev, [sym]: data }))
      setSparklines((prev) => ({
        ...prev,
        [sym]: [...(prev[sym] ?? []), data.price].slice(-60),
      }))
    }
  }, [])

  const closeSSE = useCallback((sym: string) => {
    esMapRef.current[sym]?.close()
    delete esMapRef.current[sym]
    setConnectedSet((prev) => { const s = new Set(prev); s.delete(sym); return s })
  }, [])

  // ── Pin / Unpin ───────────────────────────────────────────────────────────────
  const pin = useCallback((sym: string) => {
    setPinnedSymbols((prev) => {
      if (prev.includes(sym)) return prev
      const next = [...prev, sym]
      savePinned(next)
      return next
    })
    openSSE(sym)
  }, [openSSE])

  const unpin = useCallback((sym: string) => {
    setPinnedSymbols((prev) => {
      const next = prev.filter((s) => s !== sym)
      savePinned(next)
      return next
    })
    closeSSE(sym)
    setTicks((prev)      => { const n = { ...prev };      delete n[sym]; return n })
    setSparklines((prev) => { const n = { ...prev };      delete n[sym]; return n })
    setSelectedSymbol((prev) => (prev === sym ? null : prev))
  }, [closeSSE])

  // ── Load localStorage + open SSE streams after hydration ─────────────────────
  useEffect(() => {
    const saved = loadPinned()
    if (saved.length) {
      setPinnedSymbols(saved)
      saved.forEach((sym) => openSSE(sym))
    }
    const esMap = esMapRef.current
    const intervalRef = chartIntervalRef
    return () => {
      Object.values(esMap).forEach((es) => es.close())
      if (intervalRef.current) clearInterval(intervalRef.current)
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // ── Deep-link support: /stocks?symbol=X pins and opens that symbol ───────────
  useEffect(() => {
    const sym = searchParams.get('symbol')?.toUpperCase().trim()
    if (sym) {
      pin(sym)
      setSelectedSymbol(sym)
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [searchParams])

  // ── Chart data fetch — cached per symbol+timeframe so re-selecting a
  //    previously loaded timeframe is instant and avoids a redundant request ───
  const loadChart = useCallback(async (sym: string, tf: Timeframe, opts: { refresh?: boolean } = {}) => {
    const cacheKey = `${sym}:${tf}`
    const cached = barsCacheRef.current.get(cacheKey)
    if (cached && !opts.refresh) {
      setBars(cached)
      setChartError(null)
      return
    }
    const seq = ++fetchSeqRef.current
    if (!cached) { setLoadingChart(true); setBars([]); setChartError(null) }
    try {
      const url = isIntraday(tf)
        ? `${BACKEND}/api/stock/intraday?symbol=${sym}`
        : `${BACKEND}/api/stock/history?symbol=${sym}&timeframe=${tf}`
      const res  = await fetch(url)
      if (seq !== fetchSeqRef.current) return // superseded by a newer request
      if (!res.ok) throw new Error(`HTTP ${res.status}`)
      const data = await res.json()
      const nextBars: Bar[] = data.bars ?? []
      barsCacheRef.current.set(cacheKey, nextBars)
      setBars(nextBars)
      setChartError(null)
    } catch {
      if (seq !== fetchSeqRef.current) return
      if (!cached) { setBars([]); setChartError('Historical data unavailable') }
      // else: keep showing the last cached bars for a failed background refresh
    } finally {
      if (seq === fetchSeqRef.current) setLoadingChart(false)
    }
  }, [])

  // ── When symbol/timeframe changes → load chart; intraday also gets a 60s poll ─
  useEffect(() => {
    if (chartIntervalRef.current) clearInterval(chartIntervalRef.current)
    if (!selectedSymbol) { setBars([]); setChartError(null); return }
    loadChart(selectedSymbol, timeframe)
    if (isIntraday(timeframe)) {
      chartIntervalRef.current = setInterval(
        () => loadChart(selectedSymbol, timeframe, { refresh: true }),
        60_000,
      )
    }
    return () => { if (chartIntervalRef.current) clearInterval(chartIntervalRef.current) }
  }, [selectedSymbol, timeframe, loadChart])

  // ── Patch last bar on every tick for the selected symbol (intraday only) ─────
  const selectedTick = selectedSymbol ? ticks[selectedSymbol] : undefined
  useEffect(() => {
    if (!isIntraday(timeframe) || !selectedTick || selectedTick.error) return
    setBars((prev) => {
      if (!prev.length) return prev
      const minute = sydneyMinuteBucket()
      const last   = prev[prev.length - 1]
      if (last.time === minute) return [...prev.slice(0, -1), { ...last, price: selectedTick.price }]
      return [...prev, { time: minute, price: selectedTick.price }]
    })
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedTick?.price, selectedTick?.timestamp, timeframe])

  // ── Search form ───────────────────────────────────────────────────────────────
  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    const sym = input.trim().toUpperCase()
    if (!sym) return
    pin(sym)
    setInput('')
    setSelectedSymbol(sym)
  }

  const alreadyPinned = pinnedSymbols.includes(input.trim().toUpperCase())

  // ── Chart derivations ─────────────────────────────────────────────────────────
  const accentColor  = (selectedTick?.change ?? 0) >= 0 ? '#34d399' : '#f87171'
  const accentBorder = (selectedTick?.change ?? 0) >= 0 ? 'border-emerald-800' : 'border-red-800'

  const allValues = bars.flatMap((b) => {
    const vals: number[] = [b.price]
    for (const ind of INDICATORS)
      if (activeIndicators.has(ind.key) && b[ind.key] != null) vals.push(b[ind.key] as number)
    return vals
  })
  const chartMin = allValues.length ? Math.min(...allValues) * 0.999 : undefined
  const chartMax = allValues.length ? Math.max(...allValues) * 1.001 : undefined

  const toggleIndicator = (key: IndicatorKey) =>
    setActiveIndicators((prev) => {
      const next = new Set(prev)
      if (next.has(key)) { next.delete(key) } else { next.add(key) }
      return next
    })

  // ── Render ────────────────────────────────────────────────────────────────────
  return (
    <div className="min-h-screen bg-gray-950 text-gray-100 p-4 md:p-6 space-y-5">
      <GroupTabs tabs={WATCHLIST_TABS} />

      {/* ── Header ── */}
      <div className="flex items-center gap-3">
        <Link href="/" className="text-gray-500 hover:text-white text-sm transition-colors">
          ← Dashboard
        </Link>
        <span className="text-gray-700">|</span>
        <h1 className="text-xl font-bold text-white">Watchlist</h1>
      </div>

      {/* ── Pin form ── */}
      <form onSubmit={handleSubmit} className="flex gap-2 max-w-sm">
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value.toUpperCase())}
          placeholder="Symbol — e.g. AAPL"
          className="flex-1 bg-gray-900 border border-gray-700 focus:border-gray-500 rounded-lg px-4 py-2 text-sm font-mono text-white placeholder-gray-600 outline-none transition-colors"
        />
        <button
          type="submit"
          disabled={!input.trim() || alreadyPinned}
          className="bg-gray-800 hover:bg-gray-700 disabled:opacity-40 disabled:cursor-not-allowed border border-gray-700 rounded-lg px-5 py-2 text-sm font-medium transition-colors"
        >
          {alreadyPinned ? 'Pinned ✓' : 'Pin'}
        </button>
      </form>

      {/* ── Watchlist tiles ── */}
      {pinnedSymbols.length > 0 ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-3">
          {pinnedSymbols.map((sym) => (
            <StockTile
              key={sym}
              symbol={sym}
              tick={ticks[sym]}
              sparkline={sparklines[sym] ?? []}
              connected={connectedSet.has(sym)}
              selected={selectedSymbol === sym}
              onSelect={(s) => setSelectedSymbol((prev) => (prev === s ? null : s))}
              onUnpin={unpin}
            />
          ))}
        </div>
      ) : (
        <div className="flex flex-col items-center justify-center h-48 gap-2 text-center">
          <p className="text-gray-600 text-sm">No stocks pinned yet.</p>
          <p className="text-gray-700 text-xs">Search a symbol above and click Pin to start tracking it.</p>
        </div>
      )}

      {/* ── Detail panel — price card + chart ── */}
      {selectedSymbol && (
        <>
          {/* Price card */}
          <div className={`bg-gray-900 border ${accentBorder} rounded-xl p-5`}>
            {selectedTick?.error ? (
              <div className="text-red-400 text-sm">{selectedTick.error}</div>
            ) : selectedTick ? (
              <div className="flex flex-wrap items-end gap-6">
                <div>
                  <div className="text-gray-500 text-xs uppercase tracking-wider mb-1">
                    {selectedTick.symbol}
                  </div>
                  <div className="text-5xl font-bold font-mono text-white tabular-nums">
                    {usd(selectedTick.price)}
                  </div>
                </div>
                <div className="flex flex-col gap-1 pb-1">
                  <span className={`text-2xl font-mono font-semibold ${tickColorClass(selectedTick)}`}>
                    {selectedTick.change >= 0 ? '+' : ''}{usd(selectedTick.change)}
                  </span>
                  <span className={`text-lg font-mono ${tickColorClass(selectedTick)}`}>
                    {pct(selectedTick.change_pct)}
                  </span>
                </div>
                <div className="flex flex-col gap-1 pb-1 text-sm text-gray-500">
                  <span>
                    Prev close:{' '}
                    <span className="text-gray-400 font-mono">{usd(selectedTick.prev_close)}</span>
                  </span>
                  <span>
                    Updated:{' '}
                    <span className="text-gray-400">
                      {formatSydneyTime(selectedTick.timestamp)}
                    </span>
                  </span>
                </div>
              </div>
            ) : (
              <div className="text-gray-500 text-sm animate-pulse">
                Fetching price for {selectedSymbol}…
              </div>
            )}
          </div>

          {/* Chart */}
          <div className="bg-gray-900 border border-gray-800 rounded-xl p-5">
            <div className="mb-3">
              <TimeframeSelector value={timeframe} onChange={setTimeframe} />
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
              <h2 className="text-xs text-gray-500 uppercase tracking-wider font-medium">
                {TIMEFRAMES.find((t) => t.key === timeframe)?.label} — {selectedSymbol}
              </h2>
              <div className="flex flex-wrap items-center gap-2">
                {INDICATORS.filter((ind) => ind.key !== 'vwap' || isIntraday(timeframe)).map((ind) => (
                  <IndicatorToggle
                    key={ind.key}
                    indicator={ind}
                    active={activeIndicators.has(ind.key)}
                    onToggle={() => toggleIndicator(ind.key)}
                  />
                ))}
              </div>
            </div>

            {loadingChart ? (
              <div className="h-56 flex items-center justify-center text-gray-600 text-sm animate-pulse">
                Loading chart…
              </div>
            ) : chartError ? (
              <div className="h-56 flex items-center justify-center text-gray-600 text-sm">
                {chartError}
              </div>
            ) : bars.length > 0 ? (
              <ResponsiveContainer width="100%" height={260}>
                <ComposedChart data={bars} margin={{ top: 4, right: 4, left: 0, bottom: 0 }}>
                  <defs>
                    <linearGradient id="priceGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%"  stopColor={accentColor} stopOpacity={0.15} />
                      <stop offset="95%" stopColor={accentColor} stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                  <XAxis
                    dataKey="time"
                    tick={{ fill: '#6b7280', fontSize: 10 }}
                    tickLine={false}
                    axisLine={false}
                    interval="preserveStartEnd"
                    tickFormatter={(v: string) => formatBarLabel(v, timeframe, true)}
                  />
                  <YAxis
                    domain={[chartMin!, chartMax!]}
                    tick={{ fill: '#6b7280', fontSize: 10 }}
                    tickLine={false}
                    axisLine={false}
                    width={72}
                    tickFormatter={(v: number) => usd(v)}
                  />
                  <Tooltip
                    cursor={{ stroke: '#4b5563', strokeWidth: 1 }}
                    content={
                      <ChartTooltip
                        activeIndicators={activeIndicators}
                        accentColor={accentColor}
                        timeframe={timeframe}
                      />
                    }
                  />
                  <Area
                    type="monotone"
                    dataKey="price"
                    name="Price"
                    stroke={accentColor}
                    strokeWidth={2}
                    fill="url(#priceGrad)"
                    dot={false}
                    isAnimationActive={false}
                  />
                  {INDICATORS.map(
                    (ind) =>
                      (ind.key !== 'vwap' || isIntraday(timeframe)) &&
                      activeIndicators.has(ind.key) && (
                        <Line
                          key={ind.key}
                          type="monotone"
                          dataKey={ind.key}
                          name={ind.label}
                          stroke={ind.color}
                          strokeWidth={1.5}
                          strokeDasharray={ind.dash}
                          dot={false}
                          connectNulls={false}
                          isAnimationActive={false}
                        />
                      ),
                  )}
                </ComposedChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-56 flex items-center justify-center text-gray-600 text-sm">
                {isIntraday(timeframe) ? 'No intraday data — market may be closed' : 'No historical data available'}
              </div>
            )}
          </div>
        </>
      )}
    </div>
  )
}

export default function StocksPage() {
  return (
    <Suspense fallback={<div className="min-h-screen bg-gray-950 text-gray-500 p-6">Loading…</div>}>
      <StocksPageInner />
    </Suspense>
  )
}
