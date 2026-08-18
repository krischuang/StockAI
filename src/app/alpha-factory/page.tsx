'use client'

import { useCallback, useEffect, useState } from 'react'
import { formatSydneyDate } from '@/lib/datetime'
import { GroupTabs } from '@/components/GroupTabs'
import { RESEARCH_TABS } from '@/lib/navGroups'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

// ─── Types ────────────────────────────────────────────────────────────────────

interface Alpha {
  id: string
  formula_str: string
  complexity: number
  universe: string
  status: string
  quality_score: number | null
  sharpe_ratio: number | null
  sortino_ratio: number | null
  calmar_ratio: number | null
  max_drawdown_pct: number | null
  win_rate: number | null
  profit_factor: number | null
  cagr: number | null
  mc_ruin_prob: number | null
  is_sharpe: number | null
  oos_sharpe: number | null
  generated_at: string
}

interface RegistrySummary {
  n_factors: number
  n_operators: number
  categories: Record<string, string[]>
}

interface LifecycleSummary {
  total: number
  by_state: Record<string, number>
}

// ─── Helpers ──────────────────────────────────────────────────────────────────

const f2 = (v: number | null | undefined) => v == null ? '—' : v.toFixed(2)
const pct = (v: number | null | undefined) =>
  v == null ? '—' : `${v >= 0 ? '+' : ''}${v.toFixed(1)}%`
const score = (v: number | null | undefined) =>
  v == null ? '—' : (v * 100).toFixed(0)

const STATUS_STYLE: Record<string, string> = {
  active:    'bg-emerald-900/40 text-emerald-400 border border-emerald-800/40',
  watchlist: 'bg-yellow-900/40 text-yellow-400 border border-yellow-800/40',
  degraded:  'bg-orange-900/40 text-orange-400 border border-orange-800/40',
  paused:    'bg-blue-900/40 text-blue-400 border border-blue-800/40',
  retired:   'bg-gray-800/60 text-gray-500 border border-gray-700/30',
  accepted:  'bg-emerald-900/40 text-emerald-400 border border-emerald-800/40',
  rejected:  'bg-red-900/40 text-red-400 border border-red-800/40',
  pending:   'bg-gray-800/60 text-gray-400 border border-gray-700/30',
}

const STATES = ['all', 'active', 'watchlist', 'degraded', 'paused', 'retired', 'accepted', 'rejected']

// ─── Components ───────────────────────────────────────────────────────────────

function StatCard({ label, value, sub }: { label: string; value: string | number; sub?: string }) {
  return (
    <div className="bg-gray-900 border border-gray-800/60 rounded-xl px-5 py-4">
      <div className="text-gray-500 text-xs uppercase tracking-wider mb-1">{label}</div>
      <div className="text-white text-2xl font-bold">{value}</div>
      {sub && <div className="text-gray-600 text-xs mt-0.5">{sub}</div>}
    </div>
  )
}

// ─── Page ─────────────────────────────────────────────────────────────────────

export default function AlphaFactoryPage() {
  const [alphas, setAlphas] = useState<Alpha[]>([])
  const [registry, setRegistry] = useState<RegistrySummary | null>(null)
  const [lifecycle, setLifecycle] = useState<LifecycleSummary | null>(null)
  const [filter, setFilter] = useState('all')
  const [minScore, setMinScore] = useState('')
  const [search, setSearch] = useState('')
  const [loading, setLoading] = useState(true)
  const [selected, setSelected] = useState<Alpha | null>(null)

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const params = new URLSearchParams({ limit: '500' })
      if (filter !== 'all') params.set('status', filter)
      if (minScore) params.set('min_score', minScore)

      const [aRes, rRes, lRes] = await Promise.all([
        fetch(`${API}/api/factory/alphas?${params}`).then(r => r.json()),
        fetch(`${API}/api/factory/registry`).then(r => r.json()),
        fetch(`${API}/api/factory/lifecycle/summary`).then(r => r.json()),
      ])
      setAlphas(aRes.alphas || [])
      setRegistry(rRes)
      setLifecycle(lRes)
    } catch (e) {
      console.error(e)
    } finally {
      setLoading(false)
    }
  }, [filter, minScore])

  useEffect(() => { load() }, [load])

  const filtered = search
    ? alphas.filter(a =>
        a.formula_str.toLowerCase().includes(search.toLowerCase()) ||
        a.id.includes(search)
      )
    : alphas

  const sorted = [...filtered].sort((a, b) => (b.quality_score ?? 0) - (a.quality_score ?? 0))

  return (
    <div className="p-6 space-y-6">
      <GroupTabs tabs={RESEARCH_TABS} />
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-bold text-white">Alpha Factory</h1>
          <p className="text-gray-500 text-sm mt-0.5">
            {registry ? `${registry.n_factors} factors · ${registry.n_operators} operators` : 'Loading registry…'}
          </p>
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
        <StatCard label="Total Alphas" value={lifecycle?.total ?? '—'} />
        <StatCard label="Active" value={lifecycle?.by_state?.active ?? '—'} sub="generating signals" />
        <StatCard label="Watchlist" value={lifecycle?.by_state?.watchlist ?? '—'} sub="soft decay" />
        <StatCard label="Degraded" value={lifecycle?.by_state?.degraded ?? '—'} sub="hard decay" />
        <StatCard label="Retired" value={lifecycle?.by_state?.retired ?? '—'} sub="decommissioned" />
      </div>

      {/* Filters */}
      <div className="flex flex-wrap gap-3 items-center">
        <div className="flex gap-1.5 bg-gray-900 border border-gray-800/60 rounded-xl p-1.5">
          {STATES.map(s => (
            <button
              key={s}
              onClick={() => setFilter(s)}
              className={`px-3 py-1.5 text-xs rounded-lg capitalize transition-all ${
                filter === s
                  ? 'bg-blue-600 text-white'
                  : 'text-gray-500 hover:text-gray-300 hover:bg-gray-800'
              }`}
            >
              {s}
            </button>
          ))}
        </div>
        <input
          value={search}
          onChange={e => setSearch(e.target.value)}
          placeholder="Search formula or ID…"
          className="flex-1 min-w-40 bg-gray-900 border border-gray-800/60 rounded-lg px-3 py-2 text-sm text-gray-200 placeholder-gray-600 focus:outline-none focus:border-blue-600"
        />
        <div className="flex items-center gap-2">
          <span className="text-gray-500 text-xs">Min score</span>
          <input
            value={minScore}
            onChange={e => setMinScore(e.target.value)}
            placeholder="0.5"
            className="w-20 bg-gray-900 border border-gray-800/60 rounded-lg px-3 py-2 text-sm text-gray-200 placeholder-gray-600 focus:outline-none focus:border-blue-600"
          />
        </div>
      </div>

      {/* Table */}
      <div className="bg-gray-900 border border-gray-800/60 rounded-xl overflow-hidden">
        <div className="px-4 py-3 border-b border-gray-800/60 flex justify-between items-center">
          <span className="text-gray-400 text-sm font-medium">
            {sorted.length} alpha{sorted.length !== 1 ? 's' : ''}
          </span>
        </div>
        {loading ? (
          <div className="p-12 text-center text-gray-600">Loading…</div>
        ) : sorted.length === 0 ? (
          <div className="p-12 text-center text-gray-600">No alphas match the current filters.</div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="text-left text-gray-600 text-xs uppercase tracking-wider border-b border-gray-800/40">
                  <th className="px-4 py-3">Formula</th>
                  <th className="px-4 py-3">Status</th>
                  <th className="px-4 py-3 text-right">Score</th>
                  <th className="px-4 py-3 text-right">Sharpe</th>
                  <th className="px-4 py-3 text-right">Sortino</th>
                  <th className="px-4 py-3 text-right">Calmar</th>
                  <th className="px-4 py-3 text-right">MaxDD</th>
                  <th className="px-4 py-3 text-right">WinRate</th>
                  <th className="px-4 py-3 text-right">CAGR</th>
                  <th className="px-4 py-3 text-right">Universe</th>
                  <th className="px-4 py-3 text-right">Created</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-800/40">
                {sorted.map(a => (
                  <tr
                    key={a.id}
                    onClick={() => setSelected(selected?.id === a.id ? null : a)}
                    className="hover:bg-gray-800/30 cursor-pointer transition-colors"
                  >
                    <td className="px-4 py-3 font-mono text-blue-400 text-xs max-w-64 truncate">
                      {a.formula_str}
                    </td>
                    <td className="px-4 py-3">
                      <span className={`px-2 py-0.5 rounded text-xs font-medium capitalize ${STATUS_STYLE[a.status] ?? STATUS_STYLE.pending}`}>
                        {a.status}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-right">
                      <span className={`font-mono text-xs ${(a.quality_score ?? 0) >= 0.6 ? 'text-emerald-400' : (a.quality_score ?? 0) >= 0.4 ? 'text-yellow-400' : 'text-gray-400'}`}>
                        {score(a.quality_score)}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-right font-mono text-xs text-gray-300">{f2(a.sharpe_ratio)}</td>
                    <td className="px-4 py-3 text-right font-mono text-xs text-gray-300">{f2(a.sortino_ratio)}</td>
                    <td className="px-4 py-3 text-right font-mono text-xs text-gray-300">{f2(a.calmar_ratio)}</td>
                    <td className="px-4 py-3 text-right font-mono text-xs text-red-400">{pct(a.max_drawdown_pct)}</td>
                    <td className="px-4 py-3 text-right font-mono text-xs text-gray-300">
                      {a.win_rate != null ? `${(a.win_rate * 100).toFixed(1)}%` : '—'}
                    </td>
                    <td className="px-4 py-3 text-right font-mono text-xs text-gray-300">{pct(a.cagr)}</td>
                    <td className="px-4 py-3 text-right text-xs text-gray-500 capitalize">{a.universe || '—'}</td>
                    <td className="px-4 py-3 text-right text-xs text-gray-600">
                      {a.generated_at ? formatSydneyDate(a.generated_at) : '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Detail panel */}
      {selected && (
        <div className="bg-gray-900 border border-blue-800/40 rounded-xl p-5 space-y-4">
          <div className="flex justify-between items-start">
            <div>
              <div className="text-xs text-gray-500 mb-1">Alpha ID</div>
              <div className="font-mono text-xs text-gray-400">{selected.id}</div>
            </div>
            <button onClick={() => setSelected(null)} className="text-gray-600 hover:text-gray-400 text-lg leading-none">×</button>
          </div>
          <div>
            <div className="text-xs text-gray-500 mb-1">Formula</div>
            <div className="font-mono text-sm text-blue-300 bg-gray-950 rounded-lg p-3 break-all">{selected.formula_str}</div>
          </div>
          <div className="grid grid-cols-4 gap-3">
            {[
              ['Quality Score', score(selected.quality_score)],
              ['Sharpe', f2(selected.sharpe_ratio)],
              ['Sortino', f2(selected.sortino_ratio)],
              ['Calmar', f2(selected.calmar_ratio)],
              ['CAGR', pct(selected.cagr)],
              ['Max DD', pct(selected.max_drawdown_pct)],
              ['Win Rate', selected.win_rate != null ? `${(selected.win_rate * 100).toFixed(1)}%` : '—'],
              ['Profit Factor', f2(selected.profit_factor)],
              ['IS Sharpe', f2(selected.is_sharpe)],
              ['OOS Sharpe', f2(selected.oos_sharpe)],
              ['MC Ruin %', selected.mc_ruin_prob != null ? `${(selected.mc_ruin_prob * 100).toFixed(1)}%` : '—'],
              ['Complexity', selected.complexity?.toString() ?? '—'],
            ].map(([label, val]) => (
              <div key={label} className="bg-gray-950 rounded-lg p-3">
                <div className="text-gray-600 text-xs mb-1">{label}</div>
                <div className="text-white text-sm font-mono font-medium">{val}</div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
