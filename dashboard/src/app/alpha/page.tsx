'use client'

import Link from 'next/link'
import { Suspense, useCallback, useEffect, useState } from 'react'
import { useRouter, useSearchParams } from 'next/navigation'
import { formatSydneyTime } from '@/lib/datetime'
import { addToWatchlist, loadPinned } from '@/lib/watchlist'
import { RegimeStrip, regimeFavoredGroups, useRegimeSummary } from '@/components/RegimeStrip'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

// ─── Types ────────────────────────────────────────────────────────────────────

interface RankResult {
  rank: number
  symbol: string
  score: number
  momentum_score: number
  rs_score: number
  trend_score: number
  vol_score: number
  liquidity_score: number
  reason: string
}

interface Weights {
  momentum: number
  rs: number
  trend: number
  volatility: number
  liquidity: number
}

// ─── Constants ────────────────────────────────────────────────────────────────

const UNIVERSES = [
  { key: 'nasdaq100', label: 'NASDAQ 100' },
  { key: 'sp500_largecap', label: 'S&P 500 Large Cap' },
  { key: 'etfs', label: 'ETFs' },
  { key: 'crypto_top', label: 'Crypto Top 20' },
]

const DEFAULT_WEIGHTS: Weights = {
  momentum: 35,
  rs: 25,
  trend: 20,
  volatility: 10,
  liquidity: 10,
}

const FACTOR_COLORS: Record<keyof Weights, string> = {
  momentum: 'bg-blue-500',
  rs: 'bg-purple-500',
  trend: 'bg-emerald-500',
  volatility: 'bg-yellow-500',
  liquidity: 'bg-gray-500',
}

const FACTOR_LABELS: Record<keyof Weights, string> = {
  momentum: 'Momentum',
  rs: 'Rel. Strength',
  trend: 'Trend',
  volatility: 'Low Volatility',
  liquidity: 'Liquidity',
}

const TOP_CARD_COUNT = 9

type Classification = 'Strong Buy' | 'Buy' | 'Watch' | 'Hold' | 'Avoid'

const CLASSIFICATION_STARS: Record<Classification, string> = {
  'Strong Buy': '★★★★★',
  Buy: '★★★★',
  Watch: '★★★',
  Hold: '★★',
  Avoid: '★',
}

const CLASSIFICATION_STYLE: Record<Classification, string> = {
  'Strong Buy': 'border-emerald-600/50 bg-emerald-950/10',
  Buy: 'border-blue-600/50 bg-blue-950/10',
  Watch: 'border-yellow-600/40 bg-yellow-950/10',
  Hold: 'border-gray-700 bg-gray-900',
  Avoid: 'border-red-800/40 bg-red-950/10',
}

const CLASSIFICATION_TEXT: Record<Classification, string> = {
  'Strong Buy': 'text-emerald-400',
  Buy: 'text-blue-400',
  Watch: 'text-yellow-400',
  Hold: 'text-gray-400',
  Avoid: 'text-red-400',
}

const RECOMMENDED_ACTION: Record<Classification, string> = {
  'Strong Buy': 'BUY',
  Buy: 'BUY',
  Watch: 'WATCH',
  Hold: 'HOLD',
  Avoid: 'AVOID',
}

// ─── Derived decision-support helpers ──────────────────────────────────────────
// Everything below is computed purely from the existing factor scores the
// scanner already returns — the scoring engine itself is untouched.

function classify(score: number): Classification {
  if (score >= 80) return 'Strong Buy'
  if (score >= 65) return 'Buy'
  if (score >= 50) return 'Watch'
  if (score >= 35) return 'Hold'
  return 'Avoid'
}

function factorList(r: RankResult) {
  return [
    { label: 'Momentum', value: r.momentum_score, color: FACTOR_COLORS.momentum },
    { label: 'Relative Strength', value: r.rs_score, color: FACTOR_COLORS.rs },
    { label: 'Trend', value: r.trend_score, color: FACTOR_COLORS.trend },
    { label: 'Low Volatility', value: r.vol_score, color: FACTOR_COLORS.volatility },
    { label: 'Liquidity', value: r.liquidity_score, color: FACTOR_COLORS.liquidity },
  ]
}

// Only Momentum and Trend map cleanly onto a regime-routed strategy group —
// Relative Strength / Low Volatility / Liquidity don't correspond to one of
// the five strategy groups the Regime Detection page routes, so they're left
// unflagged rather than forcing a loose match.
const FACTOR_TO_STRATEGY_GROUP: Record<string, string> = {
  Momentum: 'Momentum',
  Trend: 'Trend Following',
}

function isFavoredInRegime(r: RankResult, favoredGroups: Set<string>): boolean {
  if (favoredGroups.size === 0) return false
  const dominant = factorList(r).reduce((a, b) => (b.value > a.value ? b : a))
  const group = FACTOR_TO_STRATEGY_GROUP[dominant.label]
  return group ? favoredGroups.has(group) : false
}

// Confidence rewards a high composite score further when the five factors
// agree with each other, and discounts it when they're widely spread — a high
// score built on one dominant factor is less robust than one where every
// factor points the same way.
function confidence(r: RankResult): number {
  const values = factorList(r).map(f => f.value)
  const mean = values.reduce((a, b) => a + b, 0) / values.length
  const variance = values.reduce((a, b) => a + (b - mean) ** 2, 0) / values.length
  const stdev = Math.sqrt(variance)
  const consistency = Math.max(0, 1 - stdev / 50)
  return Math.round(Math.min(100, Math.max(0, r.score * (0.7 + 0.3 * consistency))))
}

// Momentum-led signals tend to decay faster than trend or low-volatility
// signals, so the suggested horizon follows whichever factor dominates the
// composite score for that stock.
function holdingPeriod(r: RankResult): string {
  const factors = factorList(r)
  const dominant = factors.reduce((a, b) => (b.value > a.value ? b : a))
  switch (dominant.label) {
    case 'Momentum': return '20–30 trading days'
    case 'Trend': return '40–60 trading days'
    case 'Low Volatility': return '60–90 trading days'
    default: return '30–45 trading days'
  }
}

function reasonBullets(r: RankResult): string[] {
  const bullets: string[] = []
  if (r.momentum_score >= 70) bullets.push('Strong momentum')
  else if (r.momentum_score >= 55) bullets.push('Moderate momentum')
  if (r.rs_score >= 70) bullets.push('Relative strength in top percentile')
  if (r.trend_score >= 75) bullets.push('Trend confirmed — trading above key moving averages')
  if (r.vol_score >= 70) bullets.push('Low volatility — stable price action')
  if (r.liquidity_score >= 70) bullets.push('High liquidity — suitable for larger positions')
  if (bullets.length === 0) {
    const top = factorList(r).reduce((a, b) => (b.value > a.value ? b : a))
    bullets.push(`Leading factor: ${top.label}`)
  }
  return bullets
}

function explain(r: RankResult): string {
  const phrase: Record<string, string> = {
    Momentum: 'momentum has accelerated over the recent period',
    'Relative Strength': 'relative strength is among the strongest in the universe',
    Trend: 'the trend remains positive across multiple timeframes',
    'Low Volatility': 'price action has been stable with low volatility',
    Liquidity: 'liquidity is sufficient for institutional-sized positions',
  }
  const strengths = factorList(r).filter(f => f.value >= 60).sort((a, b) => b.value - a.value)
  const weaknesses = factorList(r).filter(f => f.value < 40)

  if (strengths.length === 0) {
    return `${r.symbol} doesn't show a standout factor right now — its composite score of ${r.score.toFixed(1)} reflects an average profile across momentum, trend, and liquidity.`
  }
  let sentence = `This stock ranks highly because ${strengths.slice(0, 3).map(f => phrase[f.label]).join(', ')}`
  if (weaknesses.length > 0) {
    sentence += `. ${weaknesses[0].label} is comparatively weak, so size the position accordingly`
  }
  return sentence + '.'
}

// ─── Small presentational helpers ──────────────────────────────────────────────

function ScoreBar({ value, color }: { value: number; color: string }) {
  return (
    <div className="flex items-center gap-1.5">
      <div className="flex-1 h-1.5 bg-gray-800 rounded-full overflow-hidden">
        <div
          className={`h-full rounded-full ${color}`}
          style={{ width: `${Math.min(100, Math.max(0, value))}%` }}
        />
      </div>
      <span className="text-xs font-mono text-gray-500 w-7 text-right">{value.toFixed(0)}</span>
    </div>
  )
}

function scoreColor(v: number) {
  if (v >= 75) return 'text-emerald-400'
  if (v >= 50) return 'text-yellow-400'
  return 'text-gray-500'
}

function ActionButton({ href, onClick, children }: { href?: string; onClick?: () => void; children: React.ReactNode }) {
  const cls = 'px-2.5 py-1.5 rounded-lg text-xs bg-gray-800 text-gray-300 hover:bg-gray-700 hover:text-white transition-colors whitespace-nowrap'
  if (href) return <Link href={href} className={cls}>{children}</Link>
  return <button onClick={onClick} className={cls}>{children}</button>
}

// ─── Opportunity Card ───────────────────────────────────────────────────────────

function OpportunityCard({
  r, pinned, onAdd, expanded, onToggleExpand, favoredGroups,
}: {
  r: RankResult
  pinned: boolean
  onAdd: () => void
  expanded: boolean
  onToggleExpand: () => void
  favoredGroups: Set<string>
}) {
  const cls = classify(r.score)
  const conf = confidence(r)
  const hold = holdingPeriod(r)
  const bullets = reasonBullets(r)
  const favored = isFavoredInRegime(r, favoredGroups)

  return (
    <div className={`border rounded-xl p-5 flex flex-col gap-3 ${CLASSIFICATION_STYLE[cls]}`}>
      {/* Header */}
      <div className="flex items-start justify-between">
        <div>
          <div className="flex items-center gap-2">
            <span className="text-white font-bold text-lg">{r.symbol}</span>
            <span className="text-gray-600 text-xs font-mono">#{r.rank}</span>
          </div>
          <div className={`text-xs font-semibold mt-0.5 ${CLASSIFICATION_TEXT[cls]}`}>
            {CLASSIFICATION_STARS[cls]} {cls}
          </div>
          {favored && (
            <div className="text-xs text-blue-400 mt-0.5">⚡ Favored in current regime</div>
          )}
        </div>
        <div className="text-right">
          <div className={`text-xl font-mono font-bold ${scoreColor(r.score)}`}>{r.score.toFixed(1)}</div>
          <div className="text-gray-600 text-xs">Alpha Score</div>
        </div>
      </div>

      {/* Reasons */}
      <ul className="space-y-1">
        {bullets.map(b => (
          <li key={b} className="text-xs text-gray-400 flex items-start gap-1.5">
            <span className="text-gray-600 mt-0.5">•</span>{b}
          </li>
        ))}
      </ul>

      {/* Explanation */}
      <p className="text-xs text-gray-500 italic leading-relaxed">{explain(r)}</p>

      {/* Decision stats */}
      <div className="grid grid-cols-3 gap-2 pt-1">
        <div className="bg-gray-950/60 rounded-lg px-2 py-2 text-center">
          <div className="text-gray-600 text-[10px] uppercase tracking-wide">Action</div>
          <div className={`text-sm font-bold mt-0.5 ${CLASSIFICATION_TEXT[cls]}`}>{RECOMMENDED_ACTION[cls]}</div>
        </div>
        <div className="bg-gray-950/60 rounded-lg px-2 py-2 text-center">
          <div className="text-gray-600 text-[10px] uppercase tracking-wide">Confidence</div>
          <div className="text-sm font-bold mt-0.5 text-white">{conf}%</div>
        </div>
        <div className="bg-gray-950/60 rounded-lg px-2 py-2 text-center">
          <div className="text-gray-600 text-[10px] uppercase tracking-wide">Hold Period</div>
          <div className="text-[11px] font-semibold mt-0.5 text-white leading-tight">{hold}</div>
        </div>
      </div>

      {/* Expanded factor breakdown */}
      {expanded && (
        <div className="pt-2 border-t border-gray-800/60 space-y-1.5">
          {factorList(r).map(f => (
            <div key={f.label} className="flex items-center gap-2">
              <span className="text-xs text-gray-500 w-28 shrink-0">{f.label}</span>
              <ScoreBar value={f.value} color={f.color} />
            </div>
          ))}
          <p className="text-xs text-gray-600 pt-1">Model signal: {r.reason}</p>
        </div>
      )}

      {/* Actions */}
      <div className="flex flex-wrap gap-1.5 pt-1">
        <ActionButton href={`/stocks?symbol=${r.symbol}`}>View Research</ActionButton>
        <ActionButton onClick={onToggleExpand}>{expanded ? 'Hide Report' : 'Full Report'}</ActionButton>
        <ActionButton href={`/backtest?symbol=${r.symbol}`}>View Backtest</ActionButton>
        <ActionButton onClick={onAdd}>{pinned ? '✓ On Watchlist' : 'Add to Watchlist'}</ActionButton>
        <ActionButton href="/research?new=1">Generate Strategy</ActionButton>
        <ActionButton href="/paper">Paper Trade</ActionButton>
      </div>
    </div>
  )
}

// ─── Main Page ────────────────────────────────────────────────────────────────

function MarketOpportunitiesPageInner() {
  const searchParams = useSearchParams()
  const router = useRouter()

  const [universe, setUniverse] = useState('nasdaq100')
  const [topN, setTopN] = useState(20)
  const [weights, setWeights] = useState<Weights>(DEFAULT_WEIGHTS)
  const [rankings, setRankings] = useState<RankResult[]>([])
  const [loading, setLoading] = useState(false)
  const [lastRun, setLastRun] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [showAdvanced, setShowAdvanced] = useState(false)
  const [expandedSymbol, setExpandedSymbol] = useState<string | null>(null)
  const [pinnedSymbols, setPinnedSymbols] = useState<string[]>([])
  const [candidateSymbols, setCandidateSymbols] = useState<Set<string> | null>(null)
  const [candidateUniverse, setCandidateUniverse] = useState<string | null>(null)
  const regimeSummary = useRegimeSummary()
  const favoredGroups = regimeFavoredGroups(regimeSummary)

  useEffect(() => { setPinnedSymbols(loadPinned()) }, [])

  // Arriving from Scanner: /alpha?universe=X&symbols=A,B,C — evaluate only
  // the candidates the scan matched, not the whole universe. Bump topN so
  // the cached rankings fetch below doesn't truncate candidates out.
  useEffect(() => {
    const symbolsParam = searchParams.get('symbols')
    const universeParam = searchParams.get('universe')
    if (!symbolsParam) return
    const syms = symbolsParam.split(',').map(s => s.trim().toUpperCase()).filter(Boolean)
    if (syms.length === 0) return
    setCandidateSymbols(new Set(syms))
    setCandidateUniverse(universeParam)
    if (universeParam) setUniverse(universeParam)
    setTopN(prev => Math.max(prev, syms.length))
  }, [searchParams])

  const clearCandidates = () => {
    setCandidateSymbols(null)
    setCandidateUniverse(null)
    router.replace('/alpha')
  }

  // Load cached rankings on mount
  useEffect(() => {
    fetch(`${API}/api/quant/alpha/rankings?universe=${universe}&top_n=${topN}`)
      .then(r => r.ok ? r.json() : null)
      .then(d => {
        if (d?.rankings?.length) setRankings(d.rankings)
      })
      .catch(() => {})
  }, [universe, topN])

  const runRankings = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const total = Object.values(weights).reduce((a, b) => a + b, 0)
      const normalised = Object.fromEntries(
        Object.entries(weights).map(([k, v]) => [k, v / total])
      )

      const res = await fetch(`${API}/api/quant/alpha/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          universe,
          top_n: topN,
          factor_weights: normalised,
        }),
      })
      if (!res.ok) {
        const e = await res.json()
        throw new Error(e.detail ?? 'Run failed')
      }
      const data = await res.json()
      setRankings(data.rankings ?? [])
      setLastRun(data.generated_at)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setLoading(false)
    }
  }, [universe, topN, weights])

  const setWeight = (factor: keyof Weights, val: number) => {
    setWeights(prev => ({ ...prev, [factor]: val }))
  }

  const totalWeight = Object.values(weights).reduce((a, b) => a + b, 0)
  const addToWatch = (sym: string) => setPinnedSymbols(addToWatchlist(sym))

  const displayedRankings = candidateSymbols
    ? rankings.filter(r => candidateSymbols.has(r.symbol))
    : rankings

  const topCards = displayedRankings.slice(0, TOP_CARD_COUNT)
  const remaining = displayedRankings.slice(TOP_CARD_COUNT)

  return (
    <div className="p-6 max-w-6xl">
      <RegimeStrip />

      {/* Header */}
      <div className="mb-6 flex items-start justify-between gap-4 flex-wrap">
        <div>
          <h1 className="text-2xl font-bold">Market Opportunities</h1>
          <p className="text-gray-500 text-sm mt-1 max-w-2xl">
            Auto-generated by the latest research cycle — ranked by the Alpha Score model across
            momentum, relative strength, trend, low volatility, and liquidity — with the reasoning,
            confidence, and next action behind each one.
          </p>
        </div>
        <div className="flex flex-col items-end gap-1 shrink-0">
          <div className="flex items-center gap-3">
            <span className="text-xs text-gray-600">
              {UNIVERSES.find(u => u.key === universe)?.label ?? universe} · Top {topN}
            </span>
            <button
              onClick={runRankings}
              disabled={loading}
              className="px-3 py-1.5 bg-gray-800 text-gray-300 border border-gray-700 rounded-lg text-xs font-medium hover:bg-gray-700 disabled:opacity-50 transition-colors"
              title="Manual override — normally refreshed automatically each research cycle"
            >
              {loading ? 'Scanning…' : 'Refresh Now'}
            </button>
          </div>
          <span className="text-[11px] text-gray-700">Updates automatically each autonomous research cycle</span>
        </div>
      </div>

      {lastRun && (
        <div className="text-xs text-gray-600 mb-3">Last run: {formatSydneyTime(lastRun)}</div>
      )}
      {error && <div className="text-xs text-red-400 mb-3">{error}</div>}

      {candidateSymbols && (
        <div className="bg-blue-950/20 border border-blue-900/50 rounded-xl px-4 py-3 mb-6 flex items-center justify-between flex-wrap gap-3">
          <p className="text-xs text-blue-300">
            Evaluating <span className="font-semibold">{candidateSymbols.size}</span> candidate{candidateSymbols.size === 1 ? '' : 's'} from
            your Scanner run{candidateUniverse ? ` in ${candidateUniverse.replace(/_/g, ' ').toUpperCase()}` : ''}.
          </p>
          <button onClick={clearCandidates} className="text-xs text-blue-400 hover:underline">
            Clear — view full universe
          </button>
        </div>
      )}

      {/* Advanced settings — collapsed by default; most users won't touch these daily */}
      <div className="bg-gray-900 border border-gray-800 rounded-xl mb-6 overflow-hidden">
        <button
          onClick={() => setShowAdvanced(v => !v)}
          className="w-full flex items-center justify-between px-5 py-3 text-left"
        >
          <span className="text-sm font-medium text-gray-300">⚙ Advanced Settings — universe, top N, factor weights</span>
          <span className="text-gray-600 text-xs">{showAdvanced ? '▲ collapse' : '▼ expand'}</span>
        </button>

        {showAdvanced && (
          <div className="px-5 pb-5 border-t border-gray-800">
            <div className="flex flex-wrap gap-6 pt-4">
              <div className="space-y-4 min-w-[220px]">
                <div>
                  <label className="block text-xs text-gray-500 mb-1.5">Universe</label>
                  <div className="flex flex-wrap gap-1.5">
                    {UNIVERSES.map(u => (
                      <button key={u.key}
                        onClick={() => setUniverse(u.key)}
                        className={`px-3 py-1.5 rounded-lg text-xs transition-colors ${universe === u.key ? 'bg-blue-600 text-white' : 'bg-gray-800 text-gray-400 hover:bg-gray-700'}`}
                      >
                        {u.label}
                      </button>
                    ))}
                  </div>
                </div>
                <div>
                  <label className="block text-xs text-gray-500 mb-1.5">
                    Top N results: <span className="text-white font-mono">{topN}</span>
                  </label>
                  <input type="range" min={5} max={50} step={5} value={topN}
                    onChange={e => setTopN(Number(e.target.value))}
                    className="w-full accent-blue-500" />
                </div>
              </div>

              <div className="w-px bg-gray-800 self-stretch hidden md:block" />

              <div className="flex-1 min-w-[280px]">
                <div className="text-xs text-gray-500 mb-3">
                  Factor Weights
                  <span className="ml-2 text-gray-600">(total: {totalWeight})</span>
                </div>
                <div className="space-y-2">
                  {(Object.keys(weights) as (keyof Weights)[]).map(factor => (
                    <div key={factor} className="flex items-center gap-3">
                      <div className="flex items-center gap-1.5 w-32 shrink-0">
                        <div className={`w-2 h-2 rounded-full ${FACTOR_COLORS[factor]}`} />
                        <span className="text-xs text-gray-400">{FACTOR_LABELS[factor]}</span>
                      </div>
                      <input type="range" min={0} max={100} step={5} value={weights[factor]}
                        onChange={e => setWeight(factor, Number(e.target.value))}
                        className="flex-1 accent-blue-500" />
                      <span className="text-xs font-mono text-gray-400 w-8 text-right">
                        {weights[factor]}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* Factor weight legend bar */}
            <div className="flex h-1.5 rounded-full overflow-hidden mt-4">
              {(Object.keys(weights) as (keyof Weights)[]).map(factor => {
                const pct = (weights[factor] / totalWeight) * 100
                return (
                  <div key={factor} className={`${FACTOR_COLORS[factor]} transition-all`}
                    style={{ width: `${pct}%` }} />
                )
              })}
            </div>
          </div>
        )}
      </div>

      {/* Loading */}
      {loading && (
        <div className="flex items-center gap-2 text-gray-600 py-20 justify-center">
          <span className="animate-spin">⟳</span>
          Scanning universe and computing factor scores…
        </div>
      )}

      {/* Results */}
      {!loading && displayedRankings.length > 0 && (
        <>
          <h2 className="text-sm font-semibold text-gray-300 mb-3">Top Opportunities</h2>
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4 mb-8">
            {topCards.map(r => (
              <OpportunityCard
                key={r.symbol}
                r={r}
                pinned={pinnedSymbols.includes(r.symbol)}
                onAdd={() => addToWatch(r.symbol)}
                expanded={expandedSymbol === r.symbol}
                onToggleExpand={() => setExpandedSymbol(s => s === r.symbol ? null : r.symbol)}
                favoredGroups={favoredGroups}
              />
            ))}
          </div>

          {/* Remaining ranks — compact reference table */}
          {remaining.length > 0 && (
            <div className="bg-gray-900 border border-gray-800 rounded-xl overflow-hidden">
              <div className="px-4 py-3 border-b border-gray-800 flex items-center justify-between">
                <h3 className="text-sm font-medium text-gray-300">Also Ranked — {universe.toUpperCase()}</h3>
                <div className="flex gap-3 text-xs text-gray-600">
                  {(Object.keys(FACTOR_LABELS) as (keyof Weights)[]).map(f => (
                    <span key={f} className="flex items-center gap-1">
                      <div className={`w-1.5 h-1.5 rounded-full ${FACTOR_COLORS[f]}`} />
                      {FACTOR_LABELS[f]}
                    </span>
                  ))}
                </div>
              </div>
              <table className="w-full text-sm">
                <thead>
                  <tr className="text-gray-600 text-xs border-b border-gray-800">
                    <th className="text-center py-2 px-3 w-12">#</th>
                    <th className="text-left py-2 px-3">Symbol</th>
                    <th className="text-left py-2 px-3">Classification</th>
                    <th className="text-right py-2 px-3">Alpha Score</th>
                    <th className="text-right py-2 px-3 hidden md:table-cell">Momentum</th>
                    <th className="text-right py-2 px-3 hidden md:table-cell">Rel. Str.</th>
                    <th className="text-right py-2 px-3 hidden lg:table-cell">Trend</th>
                    <th className="text-right py-2 px-3 hidden lg:table-cell">Low Vol</th>
                    <th className="text-left py-2 px-3 w-10"></th>
                  </tr>
                </thead>
                <tbody>
                  {remaining.map(r => {
                    const cls = classify(r.score)
                    return (
                      <tr key={r.symbol} className="border-b border-gray-800/50 hover:bg-gray-800/20 transition-colors">
                        <td className="py-2.5 px-3 text-center text-sm font-mono font-bold text-gray-700">
                          {r.rank}
                        </td>
                        <td className="py-2.5 px-3 font-mono font-bold text-white">{r.symbol}</td>
                        <td className={`py-2.5 px-3 text-xs font-medium ${CLASSIFICATION_TEXT[cls]}`}>
                          {CLASSIFICATION_STARS[cls]} {cls}
                        </td>
                        <td className={`py-2.5 px-3 text-right font-mono font-bold ${scoreColor(r.score)}`}>
                          {r.score.toFixed(1)}
                        </td>
                        <td className="py-2.5 px-3 hidden md:table-cell">
                          <ScoreBar value={r.momentum_score} color={FACTOR_COLORS.momentum} />
                        </td>
                        <td className="py-2.5 px-3 hidden md:table-cell">
                          <ScoreBar value={r.rs_score} color={FACTOR_COLORS.rs} />
                        </td>
                        <td className="py-2.5 px-3 hidden lg:table-cell">
                          <ScoreBar value={r.trend_score} color={FACTOR_COLORS.trend} />
                        </td>
                        <td className="py-2.5 px-3 hidden lg:table-cell">
                          <ScoreBar value={r.vol_score} color={FACTOR_COLORS.volatility} />
                        </td>
                        <td className="py-2.5 px-3">
                          <button
                            onClick={() => addToWatch(r.symbol)}
                            className="text-xs text-gray-500 hover:text-white"
                            title="Add to Watchlist"
                          >
                            {pinnedSymbols.includes(r.symbol) ? '✓' : '+ Watch'}
                          </button>
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}

      {!loading && displayedRankings.length === 0 && rankings.length > 0 && (
        <div className="flex flex-col items-center justify-center py-24 text-gray-600">
          <div className="text-4xl mb-4">◎</div>
          <div className="text-lg mb-2">None of your candidates are ranked yet</div>
          <div className="text-sm">Click Refresh Now, or clear the candidate filter above to see the full universe</div>
        </div>
      )}

      {!loading && rankings.length === 0 && (
        <div className="flex flex-col items-center justify-center py-24 text-gray-600">
          <div className="text-4xl mb-4">◎</div>
          <div className="text-lg mb-2">No opportunities yet</div>
          <div className="text-sm">Click Refresh Now to scan the universe and generate today&apos;s rankings</div>
        </div>
      )}
    </div>
  )
}

export default function MarketOpportunitiesPage() {
  return (
    <Suspense fallback={<div className="p-6 text-gray-500">Loading…</div>}>
      <MarketOpportunitiesPageInner />
    </Suspense>
  )
}
