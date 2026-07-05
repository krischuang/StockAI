'use client'

import { useCallback, useEffect, useMemo, useState } from 'react'
import Link from 'next/link'
import { formatSydneyDateTime } from '@/lib/datetime'
import { GroupTabs } from '@/components/GroupTabs'
import { WATCHLIST_TABS } from '@/lib/navGroups'
import { RegimeStrip } from '@/components/RegimeStrip'

// ─── Types ────────────────────────────────────────────────────────────────────

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

interface ScanResult {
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

interface ScanRun {
  id: string
  universe_name: string
  top_n: number
  num_symbols_scanned: number
  run_at: string
}

interface LatestScan {
  run: ScanRun | null
  rankings: ScanResult[]
}

interface Filters {
  momentumMin: number
  rsMin: number
  trendMin: number
  volMin: number
  liquidityMin: number
}

const DEFAULT_FILTERS: Filters = {
  momentumMin: 0,
  rsMin: 0,
  trendMin: 0,
  volMin: 0,
  liquidityMin: 0,
}

type MatchLogic = 'all' | 'any'

// ─── Helpers ──────────────────────────────────────────────────────────────────

const fmtTime = (s: string) => {
  try { return formatSydneyDateTime(s) } catch { return s }
}

// A filter dimension left at 0 is treated as "don't care" and excluded from
// matching — only dimensions the user has actually raised are enforced.
function passesFilters(r: ScanResult, f: Filters, logic: MatchLogic): boolean {
  const active: boolean[] = []
  if (f.momentumMin > 0) active.push(r.momentum_score >= f.momentumMin)
  if (f.rsMin > 0) active.push(r.rs_score >= f.rsMin)
  if (f.trendMin > 0) active.push(r.trend_score >= f.trendMin)
  if (f.volMin > 0) active.push(r.vol_score >= f.volMin)
  if (f.liquidityMin > 0) active.push(r.liquidity_score >= f.liquidityMin)
  if (active.length === 0) return true
  return logic === 'all' ? active.every(Boolean) : active.some(Boolean)
}

function FilterSlider({
  label, hint, value, onChange,
}: { label: string; hint: string; value: number; onChange: (v: number) => void }) {
  return (
    <div>
      <div className="flex items-center justify-between mb-1">
        <label className="text-xs text-gray-400">{label}</label>
        <span className="text-xs font-mono text-gray-500">{value === 0 ? 'off' : `≥ ${value}`}</span>
      </div>
      <input
        type="range" min={0} max={100} step={5} value={value}
        onChange={e => onChange(Number(e.target.value))}
        className="w-full accent-emerald-500"
      />
      <p className="text-[11px] text-gray-600 mt-0.5">{hint}</p>
    </div>
  )
}

// ─── Main Page ────────────────────────────────────────────────────────────────

export default function ScannerPage() {
  const [universes, setUniverses] = useState<Record<string, number>>({})
  const [selectedUniverse, setSelectedUniverse] = useState('nasdaq100')
  const [scanning, setScanning] = useState(false)
  const [results, setResults] = useState<ScanResult[]>([])
  const [lastRun, setLastRun] = useState<ScanRun | null>(null)
  const [error, setError] = useState('')
  const [loadingLatest, setLoadingLatest] = useState(true)
  const [filters, setFilters] = useState<Filters>(DEFAULT_FILTERS)
  const [matchLogic, setMatchLogic] = useState<MatchLogic>('all')
  const [showScanData, setShowScanData] = useState(false)

  const setFilter = (key: keyof Filters, val: number) =>
    setFilters(prev => ({ ...prev, [key]: val }))

  const loadUniverses = useCallback(async () => {
    try {
      const res = await fetch(`${API}/api/scanner/universes`)
      if (res.ok) {
        const data = await res.json()
        setUniverses(data.universes)
      }
    } catch { /* ignore */ }
  }, [])

  const loadLatest = useCallback(async () => {
    setLoadingLatest(true)
    try {
      const res = await fetch(`${API}/api/scanner/latest`)
      if (res.ok) {
        const data: LatestScan = await res.json()
        if (data.run) {
          setLastRun(data.run)
          setResults(data.rankings)
          setSelectedUniverse(data.run.universe_name)
        }
      }
    } catch { /* ignore */ } finally {
      setLoadingLatest(false)
    }
  }, [])

  useEffect(() => {
    loadUniverses()
    loadLatest()
  }, [loadUniverses, loadLatest])

  // Scan the FULL universe (not just a "top N") — screening should consider
  // every candidate, not just whichever ones the composite score already
  // favoured. Ranking is the next page's job, not this one's.
  const runScan = async () => {
    setScanning(true)
    setError('')
    try {
      const universeSize = universes[selectedUniverse] ?? 100
      const res = await fetch(`${API}/api/scanner/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ universe_name: selectedUniverse, top_n: universeSize }),
      })
      if (!res.ok) {
        const err = await res.json()
        throw new Error(err.detail || 'Scan failed')
      }
      const data = await res.json()
      setResults(data.rankings || [])
      await loadLatest()
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setScanning(false)
    }
  }

  const matched = useMemo(
    () => results.filter(r => passesFilters(r, filters, matchLogic)),
    [results, filters, matchLogic]
  )
  const matchedSymbols = useMemo(() => matched.map(r => r.symbol).sort(), [matched])
  const anyFilterActive = Object.values(filters).some(v => v > 0)

  const opportunitiesHref = `/alpha?universe=${encodeURIComponent(selectedUniverse)}&symbols=${matchedSymbols.join(',')}`

  return (
    <div className="min-h-screen bg-gray-950 text-gray-100 p-6">
      <GroupTabs tabs={WATCHLIST_TABS} />
      <RegimeStrip />

      {/* ── Header ── */}
      <div className="flex items-center justify-between mb-6 flex-wrap gap-3">
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-2xl font-bold">Scanner</h1>
            <span className="px-2 py-0.5 rounded text-[11px] font-medium bg-gray-800 text-gray-500 border border-gray-700">Pipeline stage</span>
          </div>
          <p className="text-gray-500 text-sm mt-0.5">
            The universe screen from the latest autonomous cycle. Candidates flow automatically into Market Opportunities.
          </p>
        </div>
        <Link href="/" className="text-gray-500 hover:text-gray-300 text-sm">← Dashboard</Link>
      </div>

      {/* ── Universe + run ── */}
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-4 mb-6 flex flex-wrap items-end gap-4">
        <div>
          <label className="text-xs text-gray-400 block mb-1">Universe</label>
          <select
            value={selectedUniverse}
            onChange={e => setSelectedUniverse(e.target.value)}
            className="bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-sm focus:outline-none focus:border-blue-500"
          >
            {Object.entries(universes).map(([name, count]) => (
              <option key={name} value={name}>
                {name.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase())} ({count})
              </option>
            ))}
          </select>
        </div>
        <div className="flex-1 flex items-end justify-between gap-4">
          <div>
            {lastRun && (
              <p className="text-xs text-gray-500">
                Last scan: <span className="text-gray-300">{fmtTime(lastRun.run_at)}</span>
                {' · '}Scanned: <span className="text-gray-300">{lastRun.num_symbols_scanned} symbols</span>
              </p>
            )}
            {error && <p className="text-red-400 text-xs mt-1">{error}</p>}
          </div>
          <button
            onClick={runScan}
            disabled={scanning}
            className="px-4 py-2 bg-gray-800 hover:bg-gray-700 border border-gray-700 disabled:opacity-40 text-gray-200 rounded-lg text-sm font-medium whitespace-nowrap transition-colors"
            title="Manual override — the autonomous cycle scans on its own schedule"
          >
            {scanning ? (
              <span className="flex items-center gap-2">
                <span className="animate-spin">⟳</span> Scanning…
              </span>
            ) : 'Manual Rescan'}
          </button>
        </div>
      </div>

      {/* ── Screening criteria ── */}
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-4 mb-6">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-sm font-semibold text-gray-300">Screening Criteria</h3>
          <div className="flex items-center gap-2 text-xs">
            <span className="text-gray-500">Custom scan logic:</span>
            <button
              onClick={() => setMatchLogic('all')}
              className={`px-2.5 py-1 rounded-md ${matchLogic === 'all' ? 'bg-emerald-700 text-white' : 'bg-gray-800 text-gray-400 hover:bg-gray-700'}`}
            >
              Match ALL
            </button>
            <button
              onClick={() => setMatchLogic('any')}
              className={`px-2.5 py-1 rounded-md ${matchLogic === 'any' ? 'bg-emerald-700 text-white' : 'bg-gray-800 text-gray-400 hover:bg-gray-700'}`}
            >
              Match ANY
            </button>
            <button
              onClick={() => setFilters(DEFAULT_FILTERS)}
              className="ml-1 px-2.5 py-1 rounded-md bg-gray-800 text-gray-500 hover:bg-gray-700 hover:text-gray-300"
            >
              Reset
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-x-6 gap-y-4">
          <FilterSlider label="Momentum ≥" hint="12-1 month price momentum percentile" value={filters.momentumMin} onChange={v => setFilter('momentumMin', v)} />
          <FilterSlider label="Relative Strength ≥" hint="63-day return vs. universe" value={filters.rsMin} onChange={v => setFilter('rsMin', v)} />
          <FilterSlider label="Trend ≥" hint="% of key moving averages price is above" value={filters.trendMin} onChange={v => setFilter('trendMin', v)} />
          <FilterSlider label="Low Volatility ≥" hint="Inverse of 20-day realised volatility" value={filters.volMin} onChange={v => setFilter('volMin', v)} />
          <FilterSlider label="Liquidity ≥" hint="20-day average dollar volume percentile" value={filters.liquidityMin} onChange={v => setFilter('liquidityMin', v)} />
        </div>

        <div className="mt-4 pt-4 border-t border-gray-800/60">
          <h4 className="text-xs font-medium text-gray-600 mb-1">Fundamental Filters</h4>
          <p className="text-xs text-gray-700">Not yet available — requires a fundamentals data pipeline (P/E, ROE, revenue growth).</p>
        </div>
      </div>

      {/* ── Loading ── */}
      {loadingLatest && (
        <div className="flex items-center justify-center py-24 text-gray-600">
          <span className="animate-spin mr-3">⟳</span> Loading latest scan…
        </div>
      )}

      {/* ── Results: match count + candidate list ── */}
      {!loadingLatest && results.length > 0 && (
        <>
          <div className="bg-gray-900 border border-emerald-800/40 rounded-xl p-5 mb-6 flex items-center justify-between flex-wrap gap-4">
            <div>
              <div className="text-3xl font-bold text-emerald-400">
                {matched.length} <span className="text-base font-normal text-gray-500">of {results.length} scanned</span>
              </div>
              <p className="text-gray-500 text-xs mt-1">
                {anyFilterActive
                  ? `stocks matched (${matchLogic === 'all' ? 'all' : 'any'} criteria) in ${selectedUniverse.replace(/_/g, ' ').toUpperCase()}`
                  : `no filters set — showing everything scanned in ${selectedUniverse.replace(/_/g, ' ').toUpperCase()}`}
              </p>
            </div>
            <Link
              href={opportunitiesHref}
              className={`px-5 py-2.5 rounded-xl text-sm font-medium transition-colors ${
                matched.length > 0
                  ? 'bg-blue-600 text-white hover:bg-blue-700'
                  : 'bg-gray-800 text-gray-600 pointer-events-none'
              }`}
            >
              Evaluate in Market Opportunities →
            </Link>
          </div>

          {/* Candidate chips — no scores, no ranks, just the matches */}
          {matched.length > 0 && (
            <div className="flex flex-wrap gap-2 mb-6">
              {matched.map(r => (
                <Link
                  key={r.symbol}
                  href={`/stocks?symbol=${r.symbol}`}
                  className="px-3 py-1.5 bg-gray-800 hover:bg-gray-700 border border-gray-700 rounded-lg text-sm font-mono font-medium text-gray-200 transition-colors"
                >
                  {r.symbol}
                </Link>
              ))}
            </div>
          )}

          {matched.length === 0 && (
            <div className="text-gray-600 text-sm mb-6">No candidates match these criteria — try loosening a filter or switching to Match ANY.</div>
          )}

          {/* Raw scan data — collapsed, alphabetical, no ranking implied */}
          <div className="bg-gray-900 border border-gray-800 rounded-xl overflow-hidden">
            <button
              onClick={() => setShowScanData(v => !v)}
              className="w-full flex items-center justify-between px-4 py-3 text-left"
            >
              <span className="text-sm font-medium text-gray-300">Scan Data — raw factor percentiles for every symbol scanned</span>
              <span className="text-gray-600 text-xs">{showScanData ? '▲ collapse' : '▼ expand'}</span>
            </button>
            {showScanData && (
              <div className="overflow-x-auto border-t border-gray-800">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="text-gray-500 text-xs border-b border-gray-800 bg-gray-900/50">
                      <th className="text-left py-2 px-4">Symbol</th>
                      <th className="text-left py-2 px-2">Momentum</th>
                      <th className="text-left py-2 px-2">Rel. Strength</th>
                      <th className="text-left py-2 px-2">Trend</th>
                      <th className="text-left py-2 px-2">Low Vol</th>
                      <th className="text-left py-2 px-2">Liquidity</th>
                      <th className="text-center py-2 px-4 w-20">Match</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[...results].sort((a, b) => a.symbol.localeCompare(b.symbol)).map(r => {
                      const isMatch = passesFilters(r, filters, matchLogic)
                      return (
                        <tr key={r.symbol} className="border-b border-gray-800/50 hover:bg-gray-800/30 transition-colors">
                          <td className="py-2 px-4 font-mono font-bold text-white">{r.symbol}</td>
                          <td className="py-2 px-2 font-mono text-xs text-gray-400">{r.momentum_score.toFixed(0)}</td>
                          <td className="py-2 px-2 font-mono text-xs text-gray-400">{r.rs_score.toFixed(0)}</td>
                          <td className="py-2 px-2 font-mono text-xs text-gray-400">{r.trend_score.toFixed(0)}</td>
                          <td className="py-2 px-2 font-mono text-xs text-gray-400">{r.vol_score.toFixed(0)}</td>
                          <td className="py-2 px-2 font-mono text-xs text-gray-400">{r.liquidity_score.toFixed(0)}</td>
                          <td className="py-2 px-4 text-center">
                            {isMatch ? <span className="text-emerald-400">✓</span> : <span className="text-gray-700">—</span>}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}

      {!loadingLatest && results.length === 0 && !scanning && (
        <div className="flex flex-col items-center justify-center py-24 text-gray-600">
          <p className="text-lg mb-2">No scan results yet</p>
          <p className="text-sm mb-6">Select a universe and use Manual Rescan, or wait for the next scheduled cycle</p>
          <p className="text-xs text-gray-700">
            Note: First scan fetches {universes[selectedUniverse] ?? '?'} price series — may take 30–60 seconds
          </p>
        </div>
      )}
    </div>
  )
}
