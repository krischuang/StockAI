'use client'

import Link from 'next/link'
import { useCallback, useEffect, useState } from 'react'
import { formatSydneyDate, formatSydneyDateTime } from '@/lib/datetime'
import { GroupTabs } from '@/components/GroupTabs'
import { RESEARCH_TABS } from '@/lib/navGroups'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

// ─── Types ────────────────────────────────────────────────────────────────────

interface RegimeState {
  regime: string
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
  regime: string
  primary_strategies: string[]
  secondary_strategies: string[]
  excluded_strategies: string[]
  rationale: string
}

interface AllMethods {
  [method: string]: {
    regime: string
    confidence: number
  }
}

interface PortfolioSnapshot {
  nav: number
  cash: number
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

function regimeLabel(regime: string) {
  return regime.replace(/_/g, ' ')
}

// ─── Strategy groups (maps registry strategy names → user-facing categories) ──

const STRATEGY_GROUPS: { label: string; members: string[] }[] = [
  { label: 'Momentum',                 members: ['momentum', 'dual_momentum'] },
  { label: 'Trend Following',          members: ['trend_following', 'ma_crossover', 'supertrend', 'multi_asset_rotation'] },
  { label: 'Mean Reversion',           members: ['rsi_mean_reversion', 'connors_rsi'] },
  { label: 'Volatility Breakout',      members: ['donchian_breakout'] },
  { label: 'Risk Parity / Defensive',  members: ['risk_parity_strategy'] },
]

type GroupStatus = 'Enabled' | 'Reduced' | 'Paused'

const STATUS_STYLE: Record<GroupStatus, string> = {
  Enabled: 'text-emerald-400 bg-emerald-950/20 border-emerald-800/40',
  Reduced: 'text-yellow-400 bg-yellow-950/20 border-yellow-800/40',
  Paused: 'text-red-400 bg-red-950/20 border-red-800/40',
}

function groupStatus(members: string[], routing: RegimeRouting): GroupStatus {
  if (members.some(m => routing.primary_strategies.includes(m))) return 'Enabled'
  if (members.some(m => routing.secondary_strategies.includes(m))) return 'Reduced'
  return 'Paused'
}

// ─── Portfolio guidance heuristic — regime → target exposure / cash / risk ────
// This is a deterministic guidance table, not a live optimisation — it exists
// to translate the regime into a concrete portfolio posture a user can act on.

interface PortfolioGuidance {
  targetEquity: number
  cash: number
  riskLevel: 'Aggressive' | 'Moderate' | 'Defensive'
  holdingPeriod: string
}

const PORTFOLIO_GUIDANCE: Record<string, PortfolioGuidance> = {
  bull_trend:      { targetEquity: 80, cash: 20, riskLevel: 'Moderate',   holdingPeriod: 'Medium Term (20–45 days)' },
  low_volatility:  { targetEquity: 85, cash: 15, riskLevel: 'Moderate',   holdingPeriod: 'Long Term (60–90 days)' },
  risk_on:         { targetEquity: 85, cash: 15, riskLevel: 'Aggressive', holdingPeriod: 'Medium Term (20–45 days)' },
  sideways:        { targetEquity: 50, cash: 35, riskLevel: 'Moderate',   holdingPeriod: 'Short Term (5–15 days)' },
  high_volatility: { targetEquity: 40, cash: 45, riskLevel: 'Defensive',  holdingPeriod: 'Short Term (5–15 days)' },
  bear_trend:      { targetEquity: 30, cash: 55, riskLevel: 'Defensive',  holdingPeriod: 'Short Term (5–15 days)' },
  risk_off:        { targetEquity: 35, cash: 50, riskLevel: 'Defensive',  holdingPeriod: 'Short Term (5–15 days)' },
  crisis:          { targetEquity: 20, cash: 65, riskLevel: 'Defensive',  holdingPeriod: 'Short Term (5–15 days)' },
  recovery:        { targetEquity: 60, cash: 30, riskLevel: 'Moderate',   holdingPeriod: 'Medium Term (20–45 days)' },
  unknown:         { targetEquity: 50, cash: 35, riskLevel: 'Moderate',   holdingPeriod: 'Short Term (5–15 days)' },
}

function portfolioGuidance(regime: string): PortfolioGuidance {
  return PORTFOLIO_GUIDANCE[regime] ?? PORTFOLIO_GUIDANCE.unknown
}

// ─── Recommended actions — derived from real routing data + the regime itself ─

interface Action { text: string; positive: boolean }

const BREAKOUT_FRIENDLY = new Set(['bull_trend', 'low_volatility', 'risk_on'])

function buildRecommendedActions(regime: string, routing: RegimeRouting): Action[] {
  const guidance = portfolioGuidance(regime)
  const actions: Action[] = STRATEGY_GROUPS.map(g => {
    const status = groupStatus(g.members, routing)
    if (status === 'Enabled') return { text: `Enable ${g.label} strategies`, positive: true }
    if (status === 'Reduced') return { text: `Allow ${g.label} as a secondary allocation`, positive: true }
    return { text: `Reduce ${g.label} allocation`, positive: false }
  })

  const sizingUp = guidance.riskLevel !== 'Defensive'
  actions.push({
    text: sizingUp ? 'Increase maximum position size' : 'Reduce maximum position size',
    positive: sizingUp,
  })

  const breakoutOk = BREAKOUT_FRIENDLY.has(regime)
  actions.push({
    text: breakoutOk ? 'Allow breakout entries' : 'Avoid breakout entries',
    positive: breakoutOk,
  })

  return actions
}

// ─── Reasoning — mirrors quant_platform/regime/detector.py's rule thresholds ──

function buildReasoning(current: RegimeState, allMethods: AllMethods | null): string {
  const f = current.features
  const vix = f.vix ?? 20
  const vol20 = f.vol_20d ?? 0.15
  const ret20 = f.spy_ret_20d ?? 0
  const ret60 = f.spy_ret_60d ?? 0
  const breadth = f.breadth ?? 0.5

  let clause: string
  switch (current.regime) {
    case 'high_volatility':
      clause = `VIX is elevated at ${vix.toFixed(1)} and realised volatility is running at ${(vol20 * 100).toFixed(0)}%`
      break
    case 'bear_trend':
      clause = ret20 < -0.08 && vix > 25
        ? `SPY has fallen ${(ret20 * 100).toFixed(1)}% over the last 20 days alongside a spike in VIX to ${vix.toFixed(1)}`
        : `SPY is trading below its 200-day moving average with a negative 60-day return of ${(ret60 * 100).toFixed(1)}%`
      break
    case 'low_volatility':
      clause = `VIX is subdued at ${vix.toFixed(1)} and realised volatility is just ${(vol20 * 100).toFixed(1)}%`
      break
    case 'bull_trend':
      clause = `SPY remains above its 200-day moving average, medium-term momentum is ${ret60 >= 0 ? '+' : ''}${(ret60 * 100).toFixed(1)}% over 60 days, and breadth is strong at ${(breadth * 100).toFixed(0)}% of stocks above their 50-day average`
      break
    case 'risk_on':
      clause = `market breadth is strong at ${(breadth * 100).toFixed(0)}%, indicating broad participation across sectors`
      break
    case 'risk_off':
      clause = `market breadth has narrowed to ${(breadth * 100).toFixed(0)}%, indicating participation is thinning`
      break
    default:
      clause = 'no single trend, volatility, or breadth threshold was decisively triggered, so the market is being treated as range-bound'
  }

  let sentence = `The market is classified as ${regimeLabel(current.regime)} because ${clause}.`

  if (allMethods) {
    const entries = Object.entries(allMethods).filter(([k]) => k !== 'consensus')
    const agreeing = entries.filter(([, v]) => v.regime === current.regime).length
    sentence += ` ${agreeing} of ${entries.length} detection models agree with this classification.`
  }
  return sentence
}

// ─── Components ───────────────────────────────────────────────────────────────

function RegimeBadge({ regime, confidence }: { regime: string; confidence?: number }) {
  const s = regimeStyle(regime)
  return (
    <span className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-lg border text-sm font-medium ${s.bg} ${s.text} ${s.border}`}>
      <span className="w-2 h-2 rounded-full bg-current opacity-80" />
      {regimeLabel(regime)}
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
  const [portfolio, setPortfolio] = useState<PortfolioSnapshot | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const load = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const [curRes, histRes, allRes, routeRes, portRes] = await Promise.all([
        fetch(`${API}/api/regime/current`).then(r => r.ok ? r.json() : Promise.reject(new Error(`Regime detection failed (HTTP ${r.status})`))),
        fetch(`${API}/api/regime/history?days=90`).then(r => r.json()),
        fetch(`${API}/api/regime/all-methods`).then(r => r.json()),
        fetch(`${API}/api/regime/routing`).then(r => r.ok ? r.json() : null).catch(() => null),
        fetch(`${API}/api/portfolio`).then(r => r.ok ? r.json() : null).catch(() => null),
      ])
      if (!curRes?.regime) throw new Error('Regime detection returned an unexpected response')
      setCurrent(curRes)
      setHistory(histRes.history || [])
      setAllMethods(allRes)
      if (routeRes?.regime) setRouting(routeRes)
      if (portRes) setPortfolio(portRes)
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

  const guidance = current ? portfolioGuidance(current.regime) : null
  const currentExposurePct = portfolio && portfolio.nav > 0
    ? Math.round((1 - portfolio.cash / portfolio.nav) * 100)
    : null

  return (
    <div className="p-6 space-y-6">
      <GroupTabs tabs={RESEARCH_TABS} />
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-bold text-white">Regime Detection</h1>
          <p className="text-gray-500 text-sm mt-0.5">The market intelligence layer — classifies the regime and drives strategy &amp; portfolio behavior across Quant OS</p>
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
          {/* Current Regime Hero + Reasoning */}
          {current && (
            <div className={`rounded-xl border p-6 ${regimeStyle(current.regime).bg} ${regimeStyle(current.regime).border}`}>
              <div className="flex items-start justify-between flex-wrap gap-4">
                <div className="space-y-3 max-w-2xl">
                  <div className="text-gray-400 text-xs uppercase tracking-wider">Current Regime</div>
                  <div className={`text-3xl font-bold capitalize ${regimeStyle(current.regime).text}`}>
                    {regimeLabel(current.regime)}
                  </div>
                  <div className="flex items-center gap-4 text-sm flex-wrap">
                    <span className="text-gray-400">
                      Confidence: <span className={`font-semibold ${regimeStyle(current.regime).text}`}>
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
                  <p className="text-gray-400 text-sm leading-relaxed pt-1">{buildReasoning(current, allMethods)}</p>
                </div>
                {/* Confidence ring */}
                <div className="flex flex-col items-center shrink-0">
                  <div className="relative w-20 h-20">
                    <svg className="w-full h-full -rotate-90" viewBox="0 0 36 36">
                      <circle cx="18" cy="18" r="15.9" fill="none" stroke="#1f2937" strokeWidth="3" />
                      <circle
                        cx="18" cy="18" r="15.9" fill="none"
                        stroke="currentColor" strokeWidth="3" strokeLinecap="round"
                        className={regimeStyle(current.regime).text}
                        strokeDasharray={`${current.confidence * 100} 100`}
                      />
                    </svg>
                    <div className="absolute inset-0 flex items-center justify-center">
                      <span className={`text-sm font-bold ${regimeStyle(current.regime).text}`}>
                        {(current.confidence * 100).toFixed(0)}%
                      </span>
                    </div>
                  </div>
                  <div className="text-gray-600 text-xs mt-1">confidence</div>
                </div>
              </div>
            </div>
          )}

          {/* Recommended Actions + Strategy Impact + Portfolio Impact */}
          {current && routing && guidance && (
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
              {/* Recommended Actions */}
              <div className="bg-gray-900 border border-gray-800/60 rounded-xl p-5 space-y-3">
                <h2 className="text-sm font-semibold text-gray-300">Recommended Actions</h2>
                <p className="text-xs text-gray-600">For {regimeLabel(current.regime)}</p>
                <ul className="space-y-2 pt-1">
                  {buildRecommendedActions(current.regime, routing).map(a => (
                    <li key={a.text} className="flex items-start gap-2 text-sm">
                      <span className={a.positive ? 'text-emerald-400' : 'text-red-400'}>{a.positive ? '✓' : '✗'}</span>
                      <span className="text-gray-300">{a.text}</span>
                    </li>
                  ))}
                </ul>
              </div>

              {/* Strategy Impact */}
              <div className="bg-gray-900 border border-gray-800/60 rounded-xl p-5 space-y-3">
                <h2 className="text-sm font-semibold text-gray-300">Strategy Impact</h2>
                <p className="text-xs text-gray-600">Which strategy groups are active right now</p>
                <div className="space-y-2 pt-1">
                  {STRATEGY_GROUPS.map(g => {
                    const status = groupStatus(g.members, routing)
                    return (
                      <div key={g.label} className="flex items-center justify-between">
                        <span className="text-gray-300 text-sm">{g.label}</span>
                        <span className={`text-xs font-medium px-2 py-0.5 rounded-md border ${STATUS_STYLE[status]}`}>
                          {status}
                        </span>
                      </div>
                    )
                  })}
                </div>
                <p className="text-xs text-gray-600 pt-2 border-t border-gray-800/60">{routing.rationale}</p>
              </div>

              {/* Portfolio Impact */}
              <div className="bg-gray-900 border border-gray-800/60 rounded-xl p-5 space-y-3">
                <h2 className="text-sm font-semibold text-gray-300">Portfolio Impact</h2>
                <p className="text-xs text-gray-600">Regime-based guidance, not a live optimisation</p>
                <div className="space-y-2 pt-1 text-sm">
                  <div className="flex justify-between">
                    <span className="text-gray-500">Target Equity Exposure</span>
                    <span className="text-white font-mono">{guidance.targetEquity}%</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-gray-500">Current Exposure</span>
                    <span className="text-white font-mono">{currentExposurePct != null ? `${currentExposurePct}%` : '—'}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-gray-500">Recommended Cash Allocation</span>
                    <span className="text-white font-mono">{guidance.cash}%</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-gray-500">Risk Level</span>
                    <span className="text-white">{guidance.riskLevel}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-gray-500">Expected Holding Period</span>
                    <span className="text-white text-right">{guidance.holdingPeriod}</span>
                  </div>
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
                          <span className={`capitalize ${s.text}`}>{regimeLabel(regime)}</span>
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

          {/* Workflow integration */}
          <div className="bg-gray-900 border border-gray-800/60 rounded-xl p-5">
            <h2 className="text-sm font-semibold text-gray-300 mb-1">Where This Shows Up</h2>
            <p className="text-xs text-gray-600 mb-4">The current regime is surfaced across the platform so downstream decisions stay consistent with it.</p>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
              <Link href="/scanner" className="block bg-gray-950/60 border border-gray-800/60 rounded-lg p-3 hover:border-gray-700 transition-colors">
                <div className="text-gray-300 font-medium mb-1">Scanner</div>
                <div className="text-gray-600">Shows the active regime while you screen candidates.</div>
              </Link>
              <Link href="/alpha" className="block bg-gray-950/60 border border-gray-800/60 rounded-lg p-3 hover:border-gray-700 transition-colors">
                <div className="text-gray-300 font-medium mb-1">Market Opportunities</div>
                <div className="text-gray-600">Flags whether the strategy style behind each ranking is currently favored.</div>
              </Link>
              <div className="bg-gray-950/60 border border-gray-800/60 rounded-lg p-3">
                <div className="text-gray-300 font-medium mb-1">Strategies</div>
                <div className="text-gray-600">Registry status should follow the Strategy Impact table above.</div>
              </div>
              <div className="bg-gray-950/60 border border-gray-800/60 rounded-lg p-3">
                <div className="text-gray-300 font-medium mb-1">Portfolio</div>
                <div className="text-gray-600">Target exposure &amp; cash guidance above should inform allocation.</div>
              </div>
              <div className="bg-gray-950/60 border border-gray-800/60 rounded-lg p-3">
                <div className="text-gray-300 font-medium mb-1">Paper / Live Trading</div>
                <div className="text-gray-600">Position sizing and entry rules should respect the actions above.</div>
              </div>
              <div className="bg-gray-950/60 border border-gray-800/60 rounded-lg p-3">
                <div className="text-gray-300 font-medium mb-1">Autonomous OS</div>
                <div className="text-gray-600">Automation runs should weight candidates using this regime&apos;s routing.</div>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  )
}
