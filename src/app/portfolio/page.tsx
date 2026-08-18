'use client'

import { useCallback, useState } from 'react'
import {
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
} from 'recharts'
import { formatSydneyTime } from '@/lib/datetime'
import { GroupTabs } from '@/components/GroupTabs'
import { PORTFOLIO_TABS } from '@/lib/navGroups'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

// ─── Types ────────────────────────────────────────────────────────────────────

interface Allocation {
  method: string
  weights: Record<string, number>
  metadata: Record<string, number | string>
  top_positions: [string, number][]
  computed_at: string
}

// ─── Constants ────────────────────────────────────────────────────────────────

const METHODS = [
  { id: 'equal_weight', label: 'Equal Weight', desc: '1/N — simplest, baseline' },
  { id: 'risk_parity', label: 'Risk Parity', desc: 'Equal risk contribution' },
  { id: 'volatility_target', label: 'Vol Target', desc: 'Scale to target volatility' },
  { id: 'kelly', label: 'Kelly Criterion', desc: 'Fractional Kelly sizing' },
  { id: 'mvo', label: 'Max Sharpe (MVO)', desc: 'Mean-variance optimisation' },
]

const PRESET_UNIVERSES: Record<string, string> = {
  'FAANG': 'AAPL,MSFT,GOOGL,AMZN,META,NVDA,TSLA',
  'Broad Tech': 'AAPL,MSFT,NVDA,AMD,INTC,QCOM,AVGO,TXN,MU,AMAT',
  'S&P Sectors': 'XLK,XLF,XLV,XLI,XLC,XLY,XLP,XLE,XLB,XLRE,XLU',
  'ETF Mix': 'SPY,QQQ,IWM,EEM,GLD,TLT,HYG,LQD,DBC,VNQ',
}

const PIE_COLORS = ['#34d399','#60a5fa','#a78bfa','#f97316','#f43f5e','#facc15','#4ade80','#38bdf8','#e879f9','#fb923c']

// ─── Helpers ──────────────────────────────────────────────────────────────────

const pct = (v: number | string | null | undefined) => {
  if (v == null) return '—'
  const n = typeof v === 'string' ? parseFloat(v) : v
  if (isNaN(n)) return '—'
  return `${n >= 0 ? '+' : ''}${n.toFixed(1)}%`
}

const fix2 = (v: number | string | null | undefined) => {
  if (v == null) return '—'
  const n = typeof v === 'string' ? parseFloat(v) : v
  return isNaN(n) ? '—' : n.toFixed(2)
}

// ─── Custom Tooltip ───────────────────────────────────────────────────────────

function PieTooltip({ active, payload }: { active?: boolean; payload?: Array<{ name: string; value: number }> }) {
  if (!active || !payload?.length) return null
  return (
    <div className="bg-gray-900 border border-gray-700 rounded-lg px-3 py-2 text-xs">
      <div className="font-mono font-bold text-white">{payload[0].name}</div>
      <div className="text-gray-400">{(payload[0].value * 100).toFixed(1)}%</div>
    </div>
  )
}

// ─── Main Page ────────────────────────────────────────────────────────────────

export default function PortfolioBuilderPage() {
  const [symbolsInput, setSymbolsInput] = useState('AAPL,MSFT,GOOGL,AMZN,META,NVDA')
  const [method, setMethod] = useState('risk_parity')
  const [lookbackDays, setLookbackDays] = useState(252)
  const [targetVol, setTargetVol] = useState(10)
  const [kellyFraction, setKellyFraction] = useState(25)
  const [maxPos, setMaxPos] = useState(30)
  const [minPos, setMinPos] = useState(2)
  const [allocation, setAllocation] = useState<Allocation | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const construct = useCallback(async () => {
    const symbols = symbolsInput
      .split(/[,\s\n]+/)
      .map(s => s.trim().toUpperCase())
      .filter(Boolean)

    if (symbols.length < 2) {
      setError('Enter at least 2 symbols')
      return
    }

    setLoading(true)
    setError(null)
    try {
      const res = await fetch(`${API}/api/quant/portfolio/construct`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          symbols,
          method,
          lookback_days: lookbackDays,
          target_vol: targetVol / 100,
          kelly_fraction: kellyFraction / 100,
          max_position_pct: maxPos / 100,
          min_position_pct: minPos / 100,
        }),
      })
      if (!res.ok) {
        const e = await res.json()
        throw new Error(e.detail ?? 'Construction failed')
      }
      setAllocation(await res.json())
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setLoading(false)
    }
  }, [symbolsInput, method, lookbackDays, targetVol, kellyFraction, maxPos, minPos])

  const pieData = allocation
    ? Object.entries(allocation.weights)
        .map(([name, value]) => ({ name, value }))
        .sort((a, b) => b.value - a.value)
    : []

  return (
    <div className="p-6 max-w-6xl">
      <GroupTabs tabs={PORTFOLIO_TABS} />
      {/* Header */}
      <div className="mb-6">
        <h1 className="text-2xl font-bold">Portfolio Builder</h1>
        <p className="text-gray-500 text-sm mt-1">
          Construct optimal allocations from a universe using institutional weighting methods
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-[380px_1fr] gap-6">
        {/* ── Inputs Panel ── */}
        <div className="space-y-5">
          {/* Universe */}
          <div className="bg-gray-900 border border-gray-800 rounded-xl p-5">
            <h3 className="text-sm font-medium text-gray-300 mb-3">Universe</h3>

            {/* Preset buttons */}
            <div className="flex flex-wrap gap-1.5 mb-3">
              {Object.entries(PRESET_UNIVERSES).map(([name, syms]) => (
                <button key={name}
                  onClick={() => setSymbolsInput(syms)}
                  className="px-2.5 py-1 bg-gray-800 text-gray-400 text-xs rounded-lg hover:bg-gray-700 hover:text-white transition-colors"
                >
                  {name}
                </button>
              ))}
            </div>

            <textarea
              value={symbolsInput}
              onChange={e => setSymbolsInput(e.target.value)}
              placeholder="AAPL,MSFT,GOOGL,…"
              rows={3}
              className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-sm text-white font-mono focus:outline-none focus:border-gray-500 resize-none"
            />
            <div className="text-xs text-gray-600 mt-1">
              Comma or space separated. Max 50 symbols.
            </div>
          </div>

          {/* Method */}
          <div className="bg-gray-900 border border-gray-800 rounded-xl p-5">
            <h3 className="text-sm font-medium text-gray-300 mb-3">Weighting Method</h3>
            <div className="space-y-1.5">
              {METHODS.map(m => (
                <button key={m.id}
                  onClick={() => setMethod(m.id)}
                  className={`w-full text-left px-3 py-2.5 rounded-lg transition-colors ${
                    method === m.id
                      ? 'bg-blue-900/30 border border-blue-700/50 text-white'
                      : 'bg-gray-800/50 border border-transparent text-gray-400 hover:border-gray-700'
                  }`}
                >
                  <div className="text-sm font-medium">{m.label}</div>
                  <div className="text-xs text-gray-600">{m.desc}</div>
                </button>
              ))}
            </div>
          </div>

          {/* Parameters */}
          <div className="bg-gray-900 border border-gray-800 rounded-xl p-5">
            <h3 className="text-sm font-medium text-gray-300 mb-3">Parameters</h3>
            <div className="space-y-4">
              {[
                { label: `Lookback: ${lookbackDays}d`, min: 63, max: 756, step: 21, value: lookbackDays, set: setLookbackDays, show: true },
                { label: `Target Vol: ${targetVol}%`, min: 5, max: 40, step: 1, value: targetVol, set: setTargetVol, show: method === 'volatility_target' },
                { label: `Kelly Fraction: ${kellyFraction}%`, min: 10, max: 100, step: 5, value: kellyFraction, set: setKellyFraction, show: method === 'kelly' },
                { label: `Max Position: ${maxPos}%`, min: 5, max: 50, step: 5, value: maxPos, set: setMaxPos, show: true },
                { label: `Min Position: ${minPos}%`, min: 1, max: 10, step: 1, value: minPos, set: setMinPos, show: true },
              ].filter(p => p.show).map(p => (
                <div key={p.label}>
                  <div className="text-xs text-gray-500 mb-1">{p.label}</div>
                  <input type="range" min={p.min} max={p.max} step={p.step} value={p.value}
                    onChange={e => p.set(Number(e.target.value))}
                    className="w-full accent-blue-500" />
                </div>
              ))}
            </div>
          </div>

          <button
            onClick={construct}
            disabled={loading}
            className="w-full py-3 bg-blue-600 text-white rounded-xl text-sm font-medium hover:bg-blue-700 disabled:opacity-50 transition-colors"
          >
            {loading ? 'Constructing…' : 'Construct Portfolio'}
          </button>

          {error && (
            <div className="text-sm text-red-400 bg-red-950/30 border border-red-900/50 rounded-xl px-4 py-3">
              {error}
            </div>
          )}
        </div>

        {/* ── Output Panel ── */}
        <div className="space-y-5">
          {!allocation && !loading && (
            <div className="flex flex-col items-center justify-center h-80 text-gray-700 border border-dashed border-gray-800 rounded-xl">
              <div className="text-5xl mb-4">⬡</div>
              <div className="text-base">Configure inputs and click Construct Portfolio</div>
              <div className="text-sm mt-1 text-gray-800">Supports equal weight, risk parity, MVO, and more</div>
            </div>
          )}

          {loading && (
            <div className="flex flex-col items-center justify-center h-80 text-gray-600">
              <span className="animate-spin text-3xl mb-4">⟳</span>
              <div>Fetching prices and optimising…</div>
            </div>
          )}

          {allocation && !loading && (
            <>
              {/* Metrics row */}
              <div className="grid grid-cols-3 gap-3">
                {[
                  {
                    label: 'Expected Return',
                    value: pct(allocation.metadata.expected_return_annualised),
                    accent: (Number(allocation.metadata.expected_return_annualised) ?? 0) >= 0 ? 'text-emerald-400' : 'text-red-400',
                  },
                  {
                    label: 'Portfolio Vol',
                    value: `${fix2(allocation.metadata.portfolio_vol_annualised)}%`,
                    accent: 'text-yellow-400',
                  },
                  {
                    label: 'Expected Sharpe',
                    value: fix2(allocation.metadata.expected_sharpe),
                    accent: (Number(allocation.metadata.expected_sharpe) ?? 0) >= 1 ? 'text-emerald-400' : 'text-yellow-400',
                  },
                ].map(m => (
                  <div key={m.label} className="bg-gray-900 border border-gray-800 rounded-xl p-4">
                    <div className="text-gray-500 text-xs mb-1">{m.label}</div>
                    <div className={`text-xl font-bold font-mono ${m.accent}`}>{m.value}</div>
                    <div className="text-gray-700 text-xs mt-0.5">Annualised</div>
                  </div>
                ))}
              </div>

              {/* Method + symbols info */}
              <div className="flex items-center gap-3 text-xs text-gray-600">
                <span className="px-2 py-1 bg-gray-800 rounded text-gray-400 font-medium">
                  {allocation.method.replace(/_/g, ' ').toUpperCase()}
                </span>
                <span>{allocation.metadata.symbols_used} symbols</span>
                <span>·</span>
                <span>{allocation.metadata.lookback_days}d lookback</span>
                <span>·</span>
                <span>Computed {formatSydneyTime(allocation.computed_at)}</span>
              </div>

              {/* Pie + table */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
                {/* Allocation chart */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
                  <h3 className="text-sm font-medium text-gray-300 mb-3">Allocation</h3>
                  <ResponsiveContainer width="100%" height={220}>
                    <PieChart>
                      <Pie data={pieData} cx="50%" cy="50%" innerRadius={55} outerRadius={90}
                           dataKey="value" nameKey="name">
                        {pieData.map((_, i) => (
                          <Cell key={i} fill={PIE_COLORS[i % PIE_COLORS.length]} />
                        ))}
                      </Pie>
                      <Tooltip content={<PieTooltip />} />
                      <Legend formatter={v => <span className="text-xs text-gray-400">{v}</span>} />
                    </PieChart>
                  </ResponsiveContainer>
                </div>

                {/* Weights table */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl overflow-hidden">
                  <div className="px-4 py-3 border-b border-gray-800 text-sm font-medium text-gray-300">
                    Position Weights
                  </div>
                  <div className="divide-y divide-gray-800">
                    {allocation.top_positions.map(([sym, w], i) => (
                      <div key={sym} className="flex items-center gap-3 px-4 py-2.5">
                        <div className="w-2 h-2 rounded-full shrink-0"
                             style={{ backgroundColor: PIE_COLORS[i % PIE_COLORS.length] }} />
                        <span className="font-mono font-bold text-white text-sm flex-1">{sym}</span>
                        <div className="flex items-center gap-2">
                          <div className="w-24 h-1.5 bg-gray-800 rounded-full overflow-hidden">
                            <div className="h-full rounded-full bg-blue-500"
                                 style={{ width: `${(w * 100 / (allocation.top_positions[0]?.[1] ?? 1)) * 100}%` }} />
                          </div>
                          <span className="font-mono text-sm text-white w-12 text-right">
                            {(w * 100).toFixed(1)}%
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              {/* Risk contributions (if risk_parity) */}
              {allocation.metadata.risk_contributions && (
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
                  <h3 className="text-sm font-medium text-gray-300 mb-3">Risk Contributions (target: equal)</h3>
                  <div className="space-y-2">
                    {Object.entries(allocation.metadata.risk_contributions as unknown as Record<string, number>)
                      .sort(([, a], [, b]) => b - a)
                      .map(([sym, contrib], i) => (
                        <div key={sym} className="flex items-center gap-2">
                          <span className="font-mono text-xs text-gray-400 w-16">{sym}</span>
                          <div className="flex-1 h-1.5 bg-gray-800 rounded-full overflow-hidden">
                            <div className={`h-full rounded-full ${PIE_COLORS[i % PIE_COLORS.length]}`}
                                 style={{ backgroundColor: PIE_COLORS[i % PIE_COLORS.length], width: `${(contrib * 100).toFixed(1)}%` }} />
                          </div>
                          <span className="text-xs font-mono text-gray-500 w-10 text-right">
                            {(Number(contrib) * 100).toFixed(1)}%
                          </span>
                        </div>
                      ))}
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  )
}
