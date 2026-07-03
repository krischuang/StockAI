'use client'

import { useCallback, useEffect, useState } from 'react'
import { formatSydneyTime } from '@/lib/datetime'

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

// ─── Helpers ──────────────────────────────────────────────────────────────────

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

// ─── Main Page ────────────────────────────────────────────────────────────────

export default function AlphaRankingsPage() {
  const [universe, setUniverse] = useState('nasdaq100')
  const [topN, setTopN] = useState(20)
  const [weights, setWeights] = useState<Weights>(DEFAULT_WEIGHTS)
  const [rankings, setRankings] = useState<RankResult[]>([])
  const [loading, setLoading] = useState(false)
  const [lastRun, setLastRun] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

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

  const top3 = rankings.slice(0, 3)
  const rest = rankings.slice(3)

  return (
    <div className="p-6 max-w-6xl">
      {/* Header */}
      <div className="mb-6">
        <h1 className="text-2xl font-bold">Alpha Rankings</h1>
        <p className="text-gray-500 text-sm mt-1">
          Cross-sectional factor scoring across your universe — ranked by composite alpha score
        </p>
      </div>

      {/* Controls */}
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 mb-6">
        <div className="flex flex-wrap gap-6">
          {/* Left: universe + top N */}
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

          {/* Divider */}
          <div className="w-px bg-gray-800 self-stretch hidden md:block" />

          {/* Right: factor weights */}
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

        <div className="mt-5 flex items-center gap-3">
          <button
            onClick={runRankings}
            disabled={loading}
            className="px-5 py-2.5 bg-blue-600 text-white rounded-xl text-sm font-medium hover:bg-blue-700 disabled:opacity-50 transition-colors"
          >
            {loading ? 'Ranking…' : 'Run Alpha Rankings'}
          </button>
          {lastRun && (
            <span className="text-xs text-gray-600">
              Last run: {formatSydneyTime(lastRun)}
            </span>
          )}
          {error && <span className="text-xs text-red-400">{error}</span>}
        </div>
      </div>

      {/* Factor weight legend bar */}
      <div className="flex h-1.5 rounded-full overflow-hidden mb-6">
        {(Object.keys(weights) as (keyof Weights)[]).map(factor => {
          const pct = (weights[factor] / totalWeight) * 100
          return (
            <div key={factor} className={`${FACTOR_COLORS[factor]} transition-all`}
              style={{ width: `${pct}%` }} />
          )
        })}
      </div>

      {/* Loading */}
      {loading && (
        <div className="flex items-center gap-2 text-gray-600 py-20 justify-center">
          <span className="animate-spin">⟳</span>
          Scanning universe and computing factor scores…
        </div>
      )}

      {/* Results */}
      {!loading && rankings.length > 0 && (
        <>
          {/* Top 3 podium */}
          <div className="grid grid-cols-3 gap-4 mb-6">
            {top3.map((r, i) => (
              <div key={r.symbol}
                className={`bg-gray-900 border rounded-xl p-5 text-center ${
                  i === 0 ? 'border-yellow-600/50 bg-yellow-950/10' :
                  i === 1 ? 'border-gray-600/50' : 'border-orange-700/30 bg-orange-950/10'
                }`}>
                <div className={`text-2xl font-bold mb-1 ${i === 0 ? 'text-yellow-400' : i === 1 ? 'text-gray-400' : 'text-orange-400'}`}>
                  #{r.rank}
                </div>
                <div className="text-white font-bold text-lg">{r.symbol}</div>
                <div className={`text-2xl font-mono font-bold mt-1 ${scoreColor(r.score)}`}>
                  {r.score.toFixed(1)}
                </div>
                <div className="text-gray-600 text-xs mt-0.5">composite score</div>
                <div className="mt-3 space-y-1 text-left">
                  <ScoreBar value={r.momentum_score} color={FACTOR_COLORS.momentum} />
                  <ScoreBar value={r.rs_score} color={FACTOR_COLORS.rs} />
                  <ScoreBar value={r.trend_score} color={FACTOR_COLORS.trend} />
                </div>
              </div>
            ))}
          </div>

          {/* Full rankings table */}
          <div className="bg-gray-900 border border-gray-800 rounded-xl overflow-hidden">
            <div className="px-4 py-3 border-b border-gray-800 flex items-center justify-between">
              <h3 className="text-sm font-medium text-gray-300">Full Rankings — {universe.toUpperCase()}</h3>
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
                  <th className="text-right py-2 px-3">Alpha Score</th>
                  <th className="text-right py-2 px-3 hidden md:table-cell">Momentum</th>
                  <th className="text-right py-2 px-3 hidden md:table-cell">Rel. Str.</th>
                  <th className="text-right py-2 px-3 hidden lg:table-cell">Trend</th>
                  <th className="text-right py-2 px-3 hidden lg:table-cell">Low Vol</th>
                  <th className="text-left py-2 px-4 hidden xl:table-cell">Signal</th>
                </tr>
              </thead>
              <tbody>
                {rankings.map(r => (
                  <tr key={r.symbol} className="border-b border-gray-800/50 hover:bg-gray-800/20 transition-colors">
                    <td className={`py-2.5 px-3 text-center text-sm font-mono font-bold ${
                      r.rank <= 5 ? 'text-yellow-400' : r.rank <= 10 ? 'text-gray-400' : 'text-gray-700'
                    }`}>
                      {r.rank}
                    </td>
                    <td className="py-2.5 px-3 font-mono font-bold text-white">{r.symbol}</td>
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
                    <td className="py-2.5 px-4 hidden xl:table-cell text-xs text-gray-600 max-w-xs truncate">
                      {r.reason}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

      {!loading && rankings.length === 0 && (
        <div className="flex flex-col items-center justify-center py-24 text-gray-600">
          <div className="text-4xl mb-4">◎</div>
          <div className="text-lg mb-2">No rankings yet</div>
          <div className="text-sm">Select a universe, configure weights, and click Run Alpha Rankings</div>
        </div>
      )}
    </div>
  )
}
