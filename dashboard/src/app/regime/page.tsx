'use client'

import { useCallback, useEffect, useState } from 'react'
import { formatSydneyDate, formatSydneyDateTime } from '@/lib/datetime'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

// ─── Types ────────────────────────────────────────────────────────────────────

interface RegimeState {
  regime_type: string
  confidence: number
  detected_at: string
  method: string
  features: Record<string, number>
  history: Array<{ regime: string; date: string }>
}

interface RegimeHistory {
  detected_at: string
  regime: string
  confidence: number
  method: string
}

interface RegimeRouting {
  preferred_strategy_types: string[]
  avoid_strategy_types: string[]
  allocation_multiplier: number
  notes: string
}

interface AllMethods {
  [method: string]: {
    regime: string
    confidence: number
  }
}

// ─── Regime color map ─────────────────────────────────────────────────────────

const REGIME_COLORS: Record<string, { bg: string; text: string; border: string }> = {
  bull_trend:      { bg: 'bg-emerald-900/30', text: 'text-emerald-400', border: 'border-emerald-800/40' },
  bear_trend:      { bg: 'bg-red-900/30',     text: 'text-red-400',     border: 'border-red-800/40' },
  sideways:        { bg: 'bg-gray-800/60',    text: 'text-gray-400',    border: 'border-gray-700/40' },
  high_volatility: { bg: 'bg-orange-900/30',  text: 'text-orange-400',  border: 'border-orange-800/40' },
  low_volatility:  { bg: 'bg-blue-900/30',    text: 'text-blue-400',    border: 'border-blue-800/40' },
  risk_on:         { bg: 'bg-purple-900/30',  text: 'text-purple-400',  border: 'border-purple-800/40' },
  risk_off:        { bg: 'bg-yellow-900/30',  text: 'text-yellow-400',  border: 'border-yellow-800/40' },
  crisis:          { bg: 'bg-red-950/60',     text: 'text-red-300',     border: 'border-red-900/60' },
  recovery:        { bg: 'bg-teal-900/30',    text: 'text-teal-400',    border: 'border-teal-800/40' },
  unknown:         { bg: 'bg-gray-800/40',    text: 'text-gray-500',    border: 'border-gray-700/30' },
}

function regimeStyle(regime: string) {
  return REGIME_COLORS[regime] ?? REGIME_COLORS.unknown
}

// ─── Components ───────────────────────────────────────────────────────────────

function RegimeBadge({ regime, confidence }: { regime: string; confidence?: number }) {
  const s = regimeStyle(regime)
  return (
    <span className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-lg border text-sm font-medium ${s.bg} ${s.text} ${s.border}`}>
      <span className="w-2 h-2 rounded-full bg-current opacity-80" />
      {regime.replace(/_/g, ' ')}
      {confidence != null && <span className="text-xs opacity-60">({(confidence * 100).toFixed(0)}%)</span>}
    </span>
  )
}

function FeatureBar({ label, value, min = -3, max = 3 }: { label: string; value: number; min?: number; max?: number }) {
  const pct = Math.max(0, Math.min(100, ((value - min) / (max - min)) * 100))
  const color = value > 0 ? 'bg-emerald-500' : 'bg-red-500'
  return (
    <div className="space-y-1">
      <div className="flex justify-between text-xs text-gray-500">
        <span>{label}</span>
        <span className="font-mono text-gray-300">{value.toFixed(3)}</span>
      </div>
      <div className="h-1.5 bg-gray-800 rounded-full overflow-hidden">
        <div
          className={`h-full rounded-full transition-all ${color}`}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  )
}

// ─── Page ─────────────────────────────────────────────────────────────────────

export default function RegimePage() {
  const [current, setCurrent] = useState<RegimeState | null>(null)
  const [history, setHistory] = useState<RegimeHistory[]>([])
  const [routing, setRouting] = useState<RegimeRouting | null>(null)
  const [allMethods, setAllMethods] = useState<AllMethods | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const load = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const [curRes, histRes, allRes, routeRes] = await Promise.all([
        fetch(`${API}/api/regime/current`).then(r => r.json()),
        fetch(`${API}/api/regime/history?days=90`).then(r => r.json()),
        fetch(`${API}/api/regime/all-methods`).then(r => r.json()),
        fetch(`${API}/api/factory/regime/active-strategies`).then(r => r.json()).catch(() => null),
      ])
      setCurrent(curRes)
      setHistory(histRes.history || [])
      setAllMethods(allRes)
      if (routeRes && !routeRes.error) {
        setRouting(routeRes.routing)
      }
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { load() }, [load])

  // Compute regime transition counts
  const transitionCounts = history.reduce<Record<string, number>>((acc, h) => {
    acc[h.regime] = (acc[h.regime] || 0) + 1
    return acc
  }, {})

  return (
    <div className="p-6 space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-bold text-white">Regime Detection</h1>
          <p className="text-gray-500 text-sm mt-0.5">Real-time market environment classification</p>
        </div>
        <button
          onClick={load}
          className="px-4 py-2 bg-blue-600 hover:bg-blue-500 text-white text-sm rounded-lg transition-colors"
        >
          Refresh
        </button>
      </div>

      {loading ? (
        <div className="text-center py-20 text-gray-600">Detecting regime…</div>
      ) : error ? (
        <div className="bg-red-900/20 border border-red-800/40 rounded-xl p-4 text-red-400 text-sm">{error}</div>
      ) : (
        <>
          {/* Current Regime Hero */}
          {current && (
            <div className={`rounded-xl border p-6 ${regimeStyle(current.regime_type).bg} ${regimeStyle(current.regime_type).border}`}>
              <div className="flex items-start justify-between">
                <div className="space-y-3">
                  <div className="text-gray-400 text-xs uppercase tracking-wider">Current Regime</div>
                  <div className={`text-3xl font-bold capitalize ${regimeStyle(current.regime_type).text}`}>
                    {current.regime_type.replace(/_/g, ' ')}
                  </div>
                  <div className="flex items-center gap-4 text-sm">
                    <span className="text-gray-400">
                      Confidence: <span className={`font-semibold ${regimeStyle(current.regime_type).text}`}>
                        {(current.confidence * 100).toFixed(0)}%
                      </span>
                    </span>
                    <span className="text-gray-600">·</span>
                    <span className="text-gray-500 capitalize">Method: {current.method?.replace(/_/g, ' ')}</span>
                    <span className="text-gray-600">·</span>
                    <span className="text-gray-600 text-xs">
                      {current.detected_at ? formatSydneyDateTime(current.detected_at) : '—'}
                    </span>
                  </div>
                </div>
                {/* Confidence ring */}
                <div className="flex flex-col items-center">
                  <div className="relative w-20 h-20">
                    <svg className="w-full h-full -rotate-90" viewBox="0 0 36 36">
                      <circle cx="18" cy="18" r="15.9" fill="none" stroke="#1f2937" strokeWidth="3" />
                      <circle
                        cx="18" cy="18" r="15.9" fill="none"
                        stroke="currentColor" strokeWidth="3" strokeLinecap="round"
                        className={regimeStyle(current.regime_type).text}
                        strokeDasharray={`${current.confidence * 100} 100`}
                      />
                    </svg>
                    <div className="absolute inset-0 flex items-center justify-center">
                      <span className={`text-sm font-bold ${regimeStyle(current.regime_type).text}`}>
                        {(current.confidence * 100).toFixed(0)}%
                      </span>
                    </div>
                  </div>
                  <div className="text-gray-600 text-xs mt-1">confidence</div>
                </div>
              </div>
            </div>
          )}

          <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
            {/* Multi-method comparison */}
            {allMethods && (
              <div className="bg-gray-900 border border-gray-800/60 rounded-xl p-5 space-y-4">
                <h2 className="text-sm font-semibold text-gray-300">Detection Methods</h2>
                <div className="space-y-3">
                  {Object.entries(allMethods).map(([method, result]) => (
                    <div key={method} className="flex items-center justify-between">
                      <span className="text-gray-500 text-xs capitalize">{method.replace(/_/g, ' ')}</span>
                      <div className="flex items-center gap-2">
                        <RegimeBadge regime={result.regime} confidence={result.confidence} />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Market Features */}
            {current?.features && Object.keys(current.features).length > 0 && (
              <div className="bg-gray-900 border border-gray-800/60 rounded-xl p-5 space-y-3">
                <h2 className="text-sm font-semibold text-gray-300">Market Features</h2>
                <div className="space-y-3">
                  {Object.entries(current.features).slice(0, 8).map(([k, v]) => (
                    <FeatureBar
                      key={k}
                      label={k.replace(/_/g, ' ')}
                      value={Number(v)}
                      min={-3}
                      max={3}
                    />
                  ))}
                </div>
              </div>
            )}

            {/* Regime distribution */}
            <div className="bg-gray-900 border border-gray-800/60 rounded-xl p-5 space-y-3">
              <h2 className="text-sm font-semibold text-gray-300">90-Day Regime Mix</h2>
              <div className="space-y-2">
                {Object.entries(transitionCounts)
                  .sort((a, b) => b[1] - a[1])
                  .map(([regime, count]) => {
                    const pct = history.length ? (count / history.length) * 100 : 0
                    const s = regimeStyle(regime)
                    return (
                      <div key={regime}>
                        <div className="flex justify-between text-xs mb-1">
                          <span className={`capitalize ${s.text}`}>{regime.replace(/_/g, ' ')}</span>
                          <span className="text-gray-500">{pct.toFixed(0)}% ({count})</span>
                        </div>
                        <div className="h-1.5 bg-gray-800 rounded-full overflow-hidden">
                          <div
                            className={`h-full rounded-full ${s.bg.replace('bg-', 'bg-').replace('/30', '')}`}
                            style={{ width: `${pct}%`, background: 'currentColor' }}
                          />
                        </div>
                      </div>
                    )
                  })}
              </div>
            </div>
          </div>

          {/* Strategy Routing */}
          {routing && (
            <div className="bg-gray-900 border border-gray-800/60 rounded-xl p-5 space-y-4">
              <h2 className="text-sm font-semibold text-gray-300">Strategy Routing for Current Regime</h2>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                <div>
                  <div className="text-xs text-gray-500 mb-2 uppercase tracking-wider">Preferred Strategies</div>
                  <div className="flex flex-wrap gap-2">
                    {(routing.preferred_strategy_types || []).map(s => (
                      <span key={s} className="px-2 py-1 bg-emerald-900/30 text-emerald-400 border border-emerald-800/40 rounded-lg text-xs capitalize">
                        {s.replace(/_/g, ' ')}
                      </span>
                    ))}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-gray-500 mb-2 uppercase tracking-wider">Avoid</div>
                  <div className="flex flex-wrap gap-2">
                    {(routing.avoid_strategy_types || []).map(s => (
                      <span key={s} className="px-2 py-1 bg-red-900/20 text-red-400 border border-red-800/30 rounded-lg text-xs capitalize">
                        {s.replace(/_/g, ' ')}
                      </span>
                    ))}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-gray-500 mb-2 uppercase tracking-wider">Allocation Multiplier</div>
                  <div className="text-2xl font-bold text-white">{routing.allocation_multiplier?.toFixed(1) ?? '1.0'}×</div>
                  {routing.notes && <div className="text-gray-500 text-xs mt-1">{routing.notes}</div>}
                </div>
              </div>
            </div>
          )}

          {/* History timeline */}
          {history.length > 0 && (
            <div className="bg-gray-900 border border-gray-800/60 rounded-xl p-5">
              <h2 className="text-sm font-semibold text-gray-300 mb-4">Regime History (90 days)</h2>
              <div className="space-y-2 max-h-64 overflow-y-auto">
                {history.slice(0, 90).map((h, i) => (
                  <div key={i} className="flex items-center gap-3">
                    <div className="text-gray-600 text-xs w-24 shrink-0">
                      {h.detected_at ? formatSydneyDate(h.detected_at) : '—'}
                    </div>
                    <RegimeBadge regime={h.regime} confidence={h.confidence} />
                    <span className="text-gray-600 text-xs capitalize">{h.method?.replace(/_/g, ' ')}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  )
}
