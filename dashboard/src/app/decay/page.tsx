'use client'

import { useCallback, useEffect, useState } from 'react'
import { formatSydneyDate, formatSydneyDateTime } from '@/lib/datetime'
import { GroupTabs } from '@/components/GroupTabs'
import { RESEARCH_TABS } from '@/lib/navGroups'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

// ─── Types ────────────────────────────────────────────────────────────────────

interface Alpha {
  id: string
  formula_str: string
  universe: string
  status: string
  quality_score: number | null
  sharpe_ratio: number | null
  max_drawdown_pct: number | null
  win_rate: number | null
  generated_at: string
}

interface DecaySignal {
  alpha_id: string
  signal_type: string
  severity: string
  metric_name: string
  current_value: number
  threshold: number
  recommendation: string
  detected_at: string
}

interface DecayReport {
  run_at?: string
  n_signals?: number
  n_checked?: number
  n_warning?: number
  n_critical?: number
  signals: DecaySignal[]
  recommendations?: string[]
  summary?: Record<string, number>
}

interface LifecycleSummary {
  total: number
  by_state: Record<string, number>
}

// ─── Helpers ──────────────────────────────────────────────────────────────────

const f2 = (v: number | null | undefined) => v == null ? '—' : v.toFixed(2)

const SEVERITY_STYLE: Record<string, string> = {
  critical: 'bg-red-900/40 text-red-400 border-red-800/40',
  high:     'bg-orange-900/40 text-orange-400 border-orange-800/40',
  medium:   'bg-yellow-900/40 text-yellow-400 border-yellow-800/40',
  low:      'bg-blue-900/40 text-blue-400 border-blue-800/40',
}

const STATUS_STYLE: Record<string, string> = {
  watchlist: 'bg-yellow-900/40 text-yellow-400 border-yellow-800/40',
  degraded:  'bg-orange-900/40 text-orange-400 border-orange-800/40',
  paused:    'bg-blue-900/40 text-blue-400 border-blue-800/40',
  retired:   'bg-gray-800/60 text-gray-500 border-gray-700/30',
  active:    'bg-emerald-900/40 text-emerald-400 border-emerald-800/40',
}

// ─── Components ───────────────────────────────────────────────────────────────

function StatCard({
  label, value, sub, color = 'text-white',
}: {
  label: string; value: string | number; sub?: string; color?: string
}) {
  return (
    <div className="bg-gray-900 border border-gray-800/60 rounded-xl px-5 py-4">
      <div className="text-gray-500 text-xs uppercase tracking-wider mb-1">{label}</div>
      <div className={`text-2xl font-bold ${color}`}>{value}</div>
      {sub && <div className="text-gray-600 text-xs mt-0.5">{sub}</div>}
    </div>
  )
}

function AlphaRow({ alpha, onLifecycle }: { alpha: Alpha; onLifecycle: (id: string, state: string) => void }) {
  const [open, setOpen] = useState(false)
  return (
    <>
      <tr
        onClick={() => setOpen(o => !o)}
        className="hover:bg-gray-800/30 cursor-pointer transition-colors"
      >
        <td className="px-4 py-3 font-mono text-blue-400 text-xs max-w-64 truncate">{alpha.formula_str}</td>
        <td className="px-4 py-3">
          <span className={`px-2 py-0.5 rounded text-xs font-medium capitalize border ${STATUS_STYLE[alpha.status] ?? 'text-gray-500'}`}>
            {alpha.status}
          </span>
        </td>
        <td className="px-4 py-3 text-right font-mono text-xs text-gray-300">{f2(alpha.sharpe_ratio)}</td>
        <td className="px-4 py-3 text-right font-mono text-xs text-red-400">
          {alpha.max_drawdown_pct != null ? `${alpha.max_drawdown_pct.toFixed(1)}%` : '—'}
        </td>
        <td className="px-4 py-3 text-right font-mono text-xs text-gray-300">
          {alpha.win_rate != null ? `${(alpha.win_rate * 100).toFixed(1)}%` : '—'}
        </td>
        <td className="px-4 py-3 text-right text-xs text-gray-600">
          {alpha.generated_at ? formatSydneyDate(alpha.generated_at) : '—'}
        </td>
      </tr>
      {open && (
        <tr>
          <td colSpan={6} className="px-4 pb-3">
            <div className="bg-gray-950 rounded-lg p-3 flex gap-2 flex-wrap">
              {['active', 'watchlist', 'degraded', 'paused', 'retired'].map(s => (
                <button
                  key={s}
                  onClick={e => { e.stopPropagation(); onLifecycle(alpha.id, s) }}
                  className={`px-3 py-1.5 text-xs rounded-lg capitalize border transition-colors ${STATUS_STYLE[s] ?? 'border-gray-700 text-gray-400'} hover:opacity-80`}
                >
                  → {s}
                </button>
              ))}
            </div>
          </td>
        </tr>
      )}
    </>
  )
}

// ─── Page ─────────────────────────────────────────────────────────────────────

export default function DecayPage() {
  const [watchlist, setWatchlist] = useState<Alpha[]>([])
  const [degraded, setDegraded] = useState<Alpha[]>([])
  const [retired, setRetired] = useState<Alpha[]>([])
  const [paused, setPaused] = useState<Alpha[]>([])
  const [decayReport, setDecayReport] = useState<DecayReport | null>(null)
  const [lifecycle, setLifecycle] = useState<LifecycleSummary | null>(null)
  const [loading, setLoading] = useState(true)
  const [activeTab, setActiveTab] = useState<'watchlist' | 'degraded' | 'paused' | 'retired' | 'signals'>('watchlist')

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const [wlRes, dgRes, rtRes, psRes, lsRes, dcRes] = await Promise.all([
        fetch(`${API}/api/factory/decay/watchlist`).then(r => r.json()),
        fetch(`${API}/api/factory/decay/degraded`).then(r => r.json()),
        fetch(`${API}/api/factory/decay/retired`).then(r => r.json()),
        fetch(`${API}/api/factory/alphas?status=paused&limit=50`).then(r => r.json()),
        fetch(`${API}/api/factory/lifecycle/summary`).then(r => r.json()),
        fetch(`${API}/api/autonomous/decay-signals`).then(r => r.json()).catch(() => null),
      ])
      setWatchlist(wlRes.alphas || [])
      setDegraded(dgRes.alphas || [])
      setRetired(rtRes.alphas || [])
      setPaused(psRes.alphas || [])
      setLifecycle(lsRes)
      if (dcRes && !dcRes.error) setDecayReport(dcRes)
    } catch (e) {
      console.error(e)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { load() }, [load])

  const handleLifecycle = useCallback(async (alphaId: string, newState: string) => {
    await fetch(`${API}/api/factory/alphas/${alphaId}/lifecycle`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ new_state: newState, reason: 'manual override from UI' }),
    })
    load()
  }, [load])

  const tabs = [
    { id: 'watchlist',  label: 'Watchlist',  count: watchlist.length,  color: 'text-yellow-400' },
    { id: 'degraded',   label: 'Degraded',   count: degraded.length,   color: 'text-orange-400' },
    { id: 'paused',     label: 'Paused',     count: paused.length,     color: 'text-blue-400' },
    { id: 'retired',    label: 'Retired',    count: retired.length,    color: 'text-gray-500' },
    { id: 'signals',    label: 'Signals',    count: decayReport?.n_signals ?? 0, color: 'text-red-400' },
  ] as const

  const currentAlphas =
    activeTab === 'watchlist' ? watchlist :
    activeTab === 'degraded'  ? degraded  :
    activeTab === 'paused'    ? paused    :
    activeTab === 'retired'   ? retired   : []

  return (
    <div className="p-6 space-y-6">
      <GroupTabs tabs={RESEARCH_TABS} />
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-bold text-white">Alpha Decay Monitor</h1>
          <p className="text-gray-500 text-sm mt-0.5">Performance drift detection and lifecycle management</p>
        </div>
        <button
          onClick={load}
          className="px-4 py-2 bg-blue-600 hover:bg-blue-500 text-white text-sm rounded-lg transition-colors"
        >
          Refresh
        </button>
      </div>

      {/* Stats */}
      <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
        <StatCard label="Total Tracked" value={lifecycle?.total ?? '—'} />
        <StatCard label="Active" value={lifecycle?.by_state?.active ?? '—'} color="text-emerald-400" />
        <StatCard label="Watchlist" value={watchlist.length} color="text-yellow-400" sub="soft decay" />
        <StatCard label="Degraded" value={degraded.length} color="text-orange-400" sub="hard decay" />
        <StatCard label="Decay Signals" value={decayReport ? (decayReport.n_signals ?? decayReport.signals?.length ?? '—') : '—'} color="text-red-400" sub="latest scan" />
      </div>

      {/* Tabs */}
      <div className="flex gap-1 bg-gray-900 border border-gray-800/60 rounded-xl p-1.5 w-fit">
        {tabs.map(t => (
          <button
            key={t.id}
            onClick={() => setActiveTab(t.id)}
            className={`px-4 py-2 text-xs rounded-lg font-medium transition-all flex items-center gap-2 ${
              activeTab === t.id
                ? 'bg-gray-800 text-white'
                : 'text-gray-500 hover:text-gray-300 hover:bg-gray-800/50'
            }`}
          >
            {t.label}
            <span className={`text-xs ${activeTab === t.id ? t.color : 'text-gray-600'}`}>
              {t.count}
            </span>
          </button>
        ))}
      </div>

      {loading ? (
        <div className="text-center py-12 text-gray-600">Loading…</div>
      ) : activeTab === 'signals' ? (
        /* Decay signals view */
        <div className="space-y-4">
          {decayReport && (
            <div className="bg-gray-900 border border-gray-800/60 rounded-xl p-4 text-xs text-gray-500">
              {decayReport.run_at ? `Last scan: ${formatSydneyDateTime(decayReport.run_at)} · ` : ''}
              {decayReport.signals?.length ?? 0} signal{(decayReport.signals?.length ?? 0) !== 1 ? 's' : ''} detected
              {decayReport.n_checked != null && ` · ${decayReport.n_checked} alphas checked`}
            </div>
          )}
          {(!decayReport || !decayReport.signals?.length) ? (
            <div className="text-center py-12 text-gray-600">No decay signals detected.</div>
          ) : (
            <div className="bg-gray-900 border border-gray-800/60 rounded-xl overflow-hidden">
              <table className="w-full text-sm">
                <thead>
                  <tr className="text-left text-gray-600 text-xs uppercase tracking-wider border-b border-gray-800/40">
                    <th className="px-4 py-3">Alpha</th>
                    <th className="px-4 py-3">Signal</th>
                    <th className="px-4 py-3">Severity</th>
                    <th className="px-4 py-3">Metric</th>
                    <th className="px-4 py-3 text-right">Value</th>
                    <th className="px-4 py-3 text-right">Threshold</th>
                    <th className="px-4 py-3">Recommendation</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-gray-800/40">
                  {decayReport.signals.map((s, i) => (
                    <tr key={i} className="hover:bg-gray-800/20">
                      <td className="px-4 py-2 font-mono text-xs text-blue-400">{s.alpha_id.slice(0, 8)}…</td>
                      <td className="px-4 py-2 text-xs text-gray-400 capitalize">{s.signal_type.replace(/_/g, ' ')}</td>
                      <td className="px-4 py-2">
                        <span className={`px-2 py-0.5 rounded text-xs border capitalize ${SEVERITY_STYLE[s.severity] ?? 'text-gray-500'}`}>
                          {s.severity}
                        </span>
                      </td>
                      <td className="px-4 py-2 text-xs text-gray-500">{s.metric_name}</td>
                      <td className="px-4 py-2 text-right font-mono text-xs text-red-400">{s.current_value?.toFixed(3)}</td>
                      <td className="px-4 py-2 text-right font-mono text-xs text-gray-500">{s.threshold?.toFixed(3)}</td>
                      <td className="px-4 py-2 text-xs text-gray-400 max-w-48 truncate">{s.recommendation}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {decayReport?.recommendations && decayReport.recommendations.length > 0 && (
            <div className="bg-gray-900 border border-gray-800/60 rounded-xl p-5">
              <h3 className="text-sm font-semibold text-gray-300 mb-3">Recommendations</h3>
              <ul className="space-y-2">
                {decayReport.recommendations.map((r, i) => (
                  <li key={i} className="flex items-start gap-2 text-sm text-gray-400">
                    <span className="text-orange-400 mt-0.5">▸</span>
                    {r}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      ) : (
        /* Alpha list view */
        <div className="bg-gray-900 border border-gray-800/60 rounded-xl overflow-hidden">
          {currentAlphas.length === 0 ? (
            <div className="p-12 text-center text-gray-600">
              No {activeTab} alphas.
            </div>
          ) : (
            <table className="w-full text-sm">
              <thead>
                <tr className="text-left text-gray-600 text-xs uppercase tracking-wider border-b border-gray-800/40">
                  <th className="px-4 py-3">Formula</th>
                  <th className="px-4 py-3">Status</th>
                  <th className="px-4 py-3 text-right">Sharpe</th>
                  <th className="px-4 py-3 text-right">MaxDD</th>
                  <th className="px-4 py-3 text-right">WinRate</th>
                  <th className="px-4 py-3 text-right">Created</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-800/40">
                {currentAlphas.map(a => (
                  <AlphaRow key={a.id} alpha={a} onLifecycle={handleLifecycle} />
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}
    </div>
  )
}
