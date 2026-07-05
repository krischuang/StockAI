'use client'

import Link from 'next/link'
import { useEffect, useState } from 'react'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

interface RegimeSummary {
  regime: string
  confidence: number
  primary_strategies: string[]
}

const REGIME_TEXT: Record<string, string> = {
  bull_trend: 'text-emerald-400',
  bear_trend: 'text-red-400',
  sideways: 'text-gray-400',
  high_volatility: 'text-orange-400',
  low_volatility: 'text-blue-400',
  risk_on: 'text-purple-400',
  risk_off: 'text-yellow-400',
  crisis: 'text-red-300',
  recovery: 'text-teal-400',
  unknown: 'text-gray-500',
}

const STRATEGY_GROUP_BY_MEMBER: Record<string, string> = {
  momentum: 'Momentum', dual_momentum: 'Momentum',
  trend_following: 'Trend Following', ma_crossover: 'Trend Following',
  supertrend: 'Trend Following', multi_asset_rotation: 'Trend Following',
  rsi_mean_reversion: 'Mean Reversion', connors_rsi: 'Mean Reversion',
  donchian_breakout: 'Volatility Breakout',
  risk_parity_strategy: 'Risk Parity / Defensive',
}

export function regimeFavoredGroups(summary: RegimeSummary | null): Set<string> {
  if (!summary) return new Set()
  return new Set(summary.primary_strategies.map(s => STRATEGY_GROUP_BY_MEMBER[s]).filter(Boolean))
}

export function useRegimeSummary() {
  const [summary, setSummary] = useState<RegimeSummary | null>(null)
  useEffect(() => {
    Promise.all([
      fetch(`${API}/api/regime/current`).then(r => r.ok ? r.json() : null),
      fetch(`${API}/api/regime/routing`).then(r => r.ok ? r.json() : null),
    ])
      .then(([current, routing]) => {
        if (current?.regime && routing?.primary_strategies) {
          setSummary({
            regime: current.regime,
            confidence: current.confidence,
            primary_strategies: routing.primary_strategies,
          })
        }
      })
      .catch(() => {})
  }, [])
  return summary
}

export function RegimeStrip() {
  const summary = useRegimeSummary()
  if (!summary) return null

  const label = summary.regime.replace(/_/g, ' ')
  const favored = [...regimeFavoredGroups(summary)]

  return (
    <Link
      href="/regime"
      className="flex items-center gap-2 px-3 py-2 bg-gray-900 border border-gray-800/60 rounded-lg text-xs mb-4 hover:border-gray-700 transition-colors"
    >
      <span className="text-gray-500">Market Regime:</span>
      <span className={`font-semibold capitalize ${REGIME_TEXT[summary.regime] ?? 'text-gray-400'}`}>
        {label} ({(summary.confidence * 100).toFixed(0)}%)
      </span>
      {favored.length > 0 && (
        <>
          <span className="text-gray-700">·</span>
          <span className="text-gray-500">Favoring: <span className="text-gray-300">{favored.join(', ')}</span></span>
        </>
      )}
      <span className="text-gray-600 ml-auto">View Regime Detail →</span>
    </Link>
  )
}
