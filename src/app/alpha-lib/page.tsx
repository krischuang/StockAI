'use client'

import { useState, useEffect, useCallback } from 'react'
import Link from 'next/link'
import { GroupTabs } from '@/components/GroupTabs'
import { RESEARCH_TABS } from '@/lib/navGroups'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

const UNIVERSES = [
  { id: '', label: 'All' },
  { id: 'nasdaq20', label: 'NASDAQ 20' },
  { id: 'faang', label: 'FAANG+' },
  { id: 'sp_sectors', label: 'S&P Sectors' },
  { id: 'etf_mix', label: 'ETF Mix' },
]

interface Alpha {
  id: string
  formula_str: string
  complexity: number
  depth: number
  universe: string
  status: string
  quality_score: number | null
  generated_at: string
  backtested_at: string | null
  warnings: string | null
  cagr: number | null
  sharpe_ratio: number | null
  max_drawdown_pct: number | null
  is_sharpe: number | null
  oos_sharpe: number | null
  annual_turnover: number | null
  stability_score: number | null
  n_rebalances: number | null
}

function QualityBar({ value }: { value: number | null }) {
  if (value == null) return <span className="text-gray-500 text-xs">—</span>
  const pct = Math.round(value * 100)
  const color = pct >= 60 ? 'bg-emerald-500' : pct >= 40 ? 'bg-yellow-500' : 'bg-red-500'
  return (
    <div className="flex items-center gap-2">
      <div className="w-20 h-2 bg-gray-700 rounded-full overflow-hidden">
        <div className={`h-full ${color} rounded-full`} style={{ width: `${pct}%` }} />
      </div>
      <span className="text-xs text-gray-300 font-mono">{value.toFixed(3)}</span>
    </div>
  )
}

function ISBadge({ is, oos }: { is: number | null; oos: number | null }) {
  if (is == null || oos == null) return <span className="text-gray-500 text-xs">—</span>
  const retention = oos / is
  const color = retention >= 0.7 ? 'text-emerald-400' : retention >= 0.4 ? 'text-yellow-400' : 'text-red-400'
  return (
    <div className="text-xs font-mono">
      <span className="text-gray-300">{is.toFixed(2)}</span>
      <span className="text-gray-500"> / </span>
      <span className={color}>{oos.toFixed(2)}</span>
    </div>
  )
}

export default function AlphaLibraryPage() {
  const [alphas, setAlphas] = useState<Alpha[]>([])
  const [filterUniverse, setFilterUniverse] = useState('')
  const [sortKey, setSortKey] = useState<keyof Alpha>('quality_score')
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('desc')
  const [loading, setLoading] = useState(true)

  const fetchLibrary = useCallback(async () => {
    setLoading(true)
    const params = new URLSearchParams({ limit: '200' })
    if (filterUniverse) params.set('universe', filterUniverse)
    const res = await fetch(`${API}/api/alpha-gen/library?${params}`)
    if (res.ok) setAlphas(await res.json())
    setLoading(false)
  }, [filterUniverse])

  useEffect(() => { fetchLibrary() }, [fetchLibrary])

  const handleSort = (key: keyof Alpha) => {
    if (sortKey === key) setSortDir(d => d === 'asc' ? 'desc' : 'asc')
    else { setSortKey(key); setSortDir('desc') }
  }

  const sorted = [...alphas].sort((a, b) => {
    const av = a[sortKey] as number | string | null ?? (sortDir === 'desc' ? -Infinity : Infinity)
    const bv = b[sortKey] as number | string | null ?? (sortDir === 'desc' ? -Infinity : Infinity)
    if (typeof av === 'number' && typeof bv === 'number') return sortDir === 'desc' ? bv - av : av - bv
    return 0
  })

  const SortIcon = ({ col }: { col: keyof Alpha }) => (
    <span className={`ml-1 text-xs ${sortKey === col ? 'text-violet-400' : 'text-gray-600'}`}>
      {sortKey === col ? (sortDir === 'desc' ? '↓' : '↑') : '⇅'}
    </span>
  )

  const avgQuality = alphas.length ? alphas.reduce((s, a) => s + (a.quality_score ?? 0), 0) / alphas.length : 0
  const avgSharpe = alphas.filter(a => a.sharpe_ratio != null).length
    ? alphas.filter(a => a.sharpe_ratio != null).reduce((s, a) => s + (a.sharpe_ratio ?? 0), 0) / alphas.filter(a => a.sharpe_ratio != null).length
    : 0

  return (
    <div className="p-6 space-y-6">
      <GroupTabs tabs={RESEARCH_TABS} />
      <div className="flex items-start justify-between">
        <div>
          <h1 className="text-2xl font-bold text-white">Alpha Library</h1>
          <p className="text-gray-400 text-sm mt-1">Accepted and promoted alpha formulas ready for deployment</p>
        </div>
        <Link href="/alpha-gen" className="px-4 py-2 bg-violet-600 hover:bg-violet-500 text-white text-sm rounded-lg font-medium transition-colors">
          + Generate More
        </Link>
      </div>

      {/* Summary stats */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <div className="bg-gray-900 rounded-xl border border-gray-800 p-4">
          <div className="text-xs text-gray-400 mb-1">Total Alphas</div>
          <div className="text-2xl font-bold text-white">{alphas.length}</div>
        </div>
        <div className="bg-gray-900 rounded-xl border border-gray-800 p-4">
          <div className="text-xs text-gray-400 mb-1">Promoted</div>
          <div className="text-2xl font-bold text-purple-400">{alphas.filter(a => a.status === 'promoted').length}</div>
        </div>
        <div className="bg-gray-900 rounded-xl border border-gray-800 p-4">
          <div className="text-xs text-gray-400 mb-1">Avg Quality</div>
          <div className="text-2xl font-bold text-emerald-400">{avgQuality.toFixed(3)}</div>
        </div>
        <div className="bg-gray-900 rounded-xl border border-gray-800 p-4">
          <div className="text-xs text-gray-400 mb-1">Avg Sharpe</div>
          <div className={`text-2xl font-bold ${avgSharpe >= 1 ? 'text-emerald-400' : 'text-yellow-400'}`}>{avgSharpe.toFixed(2)}</div>
        </div>
      </div>

      {/* Filters */}
      <div className="flex gap-3 items-center">
        <div className="flex gap-2">
          {UNIVERSES.map(u => (
            <button key={u.id} onClick={() => setFilterUniverse(u.id)}
              className={`px-3 py-1.5 rounded text-xs font-medium transition-colors ${filterUniverse === u.id ? 'bg-violet-600 text-white' : 'bg-gray-800 text-gray-400 hover:bg-gray-700'}`}>
              {u.label}
            </button>
          ))}
        </div>
        <button onClick={fetchLibrary} className="ml-auto text-xs text-gray-400 hover:text-white px-3 py-1 bg-gray-800 rounded">
          Refresh
        </button>
      </div>

      {/* Table */}
      <div className="bg-gray-900 rounded-xl border border-gray-800 overflow-hidden">
        {loading ? (
          <div className="text-center text-gray-400 py-16">Loading alpha library...</div>
        ) : sorted.length === 0 ? (
          <div className="text-center py-16 space-y-3">
            <div className="text-4xl">🔬</div>
            <div className="text-gray-400 text-sm">No accepted alphas yet.</div>
            <Link href="/alpha-gen" className="inline-block px-4 py-2 bg-violet-700 hover:bg-violet-600 text-white text-sm rounded-lg">
              Go to Alpha Generator
            </Link>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="text-xs text-gray-400 uppercase border-b border-gray-800 bg-gray-900/50">
                  <th className="text-left p-3">#</th>
                  <th className="text-left p-3">Formula</th>
                  <th className="text-left p-3 cursor-pointer hover:text-white select-none" onClick={() => handleSort('universe')}>
                    Universe <SortIcon col="universe" />
                  </th>
                  <th className="text-right p-3 cursor-pointer hover:text-white select-none" onClick={() => handleSort('quality_score')}>
                    Quality <SortIcon col="quality_score" />
                  </th>
                  <th className="text-right p-3 cursor-pointer hover:text-white select-none" onClick={() => handleSort('sharpe_ratio')}>
                    Sharpe <SortIcon col="sharpe_ratio" />
                  </th>
                  <th className="text-right p-3">IS / OOS</th>
                  <th className="text-right p-3 cursor-pointer hover:text-white select-none" onClick={() => handleSort('cagr')}>
                    CAGR% <SortIcon col="cagr" />
                  </th>
                  <th className="text-right p-3 cursor-pointer hover:text-white select-none" onClick={() => handleSort('max_drawdown_pct')}>
                    MaxDD% <SortIcon col="max_drawdown_pct" />
                  </th>
                  <th className="text-right p-3 cursor-pointer hover:text-white select-none" onClick={() => handleSort('stability_score')}>
                    Stability <SortIcon col="stability_score" />
                  </th>
                  <th className="p-3">Status</th>
                  <th className="p-3">Actions</th>
                </tr>
              </thead>
              <tbody>
                {sorted.map((a, idx) => {
                  const warnings = (() => {
                    try { return typeof a.warnings === 'string' ? JSON.parse(a.warnings) : (a.warnings ?? []) }
                    catch { return [] }
                  })()
                  return (
                    <tr key={a.id} className="border-b border-gray-800/50 hover:bg-gray-800/30 transition-colors">
                      <td className="p-3 text-gray-500 text-xs">{idx + 1}</td>
                      <td className="p-3 max-w-xs">
                        <a href={`/alpha-gen/${a.id}`} className="font-mono text-xs text-violet-400 hover:text-violet-300 truncate block max-w-[220px]" title={a.formula_str}>
                          {a.formula_str}
                        </a>
                        <div className="text-xs text-gray-500 mt-0.5">depth {a.depth} · {a.complexity} ops</div>
                        {Array.isArray(warnings) && warnings.length > 0 && (
                          <div className="flex flex-wrap gap-1 mt-1">
                            {warnings.slice(0, 2).map((w: string) => (
                              <span key={w} className="text-xs bg-yellow-900/40 text-yellow-500 px-1 rounded">{w}</span>
                            ))}
                          </div>
                        )}
                      </td>
                      <td className="p-3 text-xs text-gray-400">{a.universe}</td>
                      <td className="p-3">
                        <QualityBar value={a.quality_score} />
                      </td>
                      <td className="p-3 text-right font-mono text-xs">
                        {a.sharpe_ratio != null
                          ? <span className={a.sharpe_ratio >= 1 ? 'text-emerald-400' : a.sharpe_ratio >= 0 ? 'text-gray-300' : 'text-red-400'}>{a.sharpe_ratio.toFixed(2)}</span>
                          : <span className="text-gray-500">—</span>}
                      </td>
                      <td className="p-3 text-right">
                        <ISBadge is={a.is_sharpe} oos={a.oos_sharpe} />
                      </td>
                      <td className="p-3 text-right font-mono text-xs">
                        {a.cagr != null
                          ? <span className={a.cagr >= 0 ? 'text-emerald-400' : 'text-red-400'}>{a.cagr.toFixed(1)}%</span>
                          : <span className="text-gray-500">—</span>}
                      </td>
                      <td className="p-3 text-right font-mono text-xs">
                        {a.max_drawdown_pct != null
                          ? <span className="text-red-400">{a.max_drawdown_pct.toFixed(1)}%</span>
                          : <span className="text-gray-500">—</span>}
                      </td>
                      <td className="p-3 text-right font-mono text-xs">
                        {a.stability_score != null
                          ? <span className={a.stability_score >= 0.6 ? 'text-emerald-400' : 'text-yellow-400'}>{a.stability_score.toFixed(2)}</span>
                          : <span className="text-gray-500">—</span>}
                      </td>
                      <td className="p-3">
                        <span className={`px-2 py-0.5 rounded text-xs font-medium ${a.status === 'promoted' ? 'bg-purple-900 text-purple-300' : 'bg-emerald-900 text-emerald-300'}`}>
                          {a.status}
                        </span>
                      </td>
                      <td className="p-3">
                        <a href={`/alpha-gen/${a.id}`} className="text-xs text-violet-400 hover:text-violet-300">
                          View →
                        </a>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {sorted.length > 0 && (
        <p className="text-xs text-gray-500 text-center">
          {sorted.length} alpha{sorted.length !== 1 ? 's' : ''} in library · Click column headers to sort · Click formula to view detail
        </p>
      )}
    </div>
  )
}
