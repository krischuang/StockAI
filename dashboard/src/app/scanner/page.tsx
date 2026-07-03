'use client'

import { useCallback, useEffect, useState } from 'react'
import Link from 'next/link'
import { formatSydneyDateTime } from '@/lib/datetime'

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

interface Universes {
  universes: Record<string, number>
}

// ─── Helpers ──────────────────────────────────────────────────────────────────

const fmtTime = (s: string) => {
  try { return formatSydneyDateTime(s) } catch { return s }
}

function ScoreBar({ value, color = '#34d399' }: { value: number; color?: string }) {
  return (
    <div className="flex items-center gap-2">
      <div className="flex-1 bg-gray-800 rounded-full h-1.5 overflow-hidden">
        <div
          className="h-full rounded-full transition-all"
          style={{ width: `${Math.max(0, Math.min(100, value))}%`, backgroundColor: color }}
        />
      </div>
      <span className="text-xs font-mono text-gray-400 w-8 text-right">{value.toFixed(0)}</span>
    </div>
  )
}

function ScoreCell({ score, label }: { score: number; label: string }) {
  const color = score >= 75 ? '#34d399' : score >= 50 ? '#fbbf24' : '#6b7280'
  return (
    <td className="py-2 px-2">
      <div className="text-xs text-gray-500 mb-0.5">{label}</div>
      <ScoreBar value={score} color={color} />
    </td>
  )
}

// ─── Main Page ────────────────────────────────────────────────────────────────

export default function ScannerPage() {
  const [universes, setUniverses] = useState<Record<string, number>>({})
  const [selectedUniverse, setSelectedUniverse] = useState('nasdaq100')
  const [topN, setTopN] = useState(20)
  const [scanning, setScanning] = useState(false)
  const [results, setResults] = useState<ScanResult[]>([])
  const [lastRun, setLastRun] = useState<ScanRun | null>(null)
  const [error, setError] = useState('')
  const [loadingLatest, setLoadingLatest] = useState(true)

  const loadUniverses = useCallback(async () => {
    try {
      const res = await fetch(`${API}/api/scanner/universes`)
      if (res.ok) {
        const data: Universes = await res.json()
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

  const runScan = async () => {
    setScanning(true)
    setError('')
    try {
      const res = await fetch(`${API}/api/scanner/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ universe_name: selectedUniverse, top_n: topN }),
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

  const topResult = results[0]

  return (
    <div className="min-h-screen bg-gray-950 text-gray-100 p-6">
      {/* ── Header ── */}
      <div className="flex items-center justify-between mb-6">
        <div>
          <h1 className="text-2xl font-bold">Daily Market Scanner</h1>
          <p className="text-gray-500 text-sm mt-0.5">Multi-factor asset ranking — momentum, trend, relative strength</p>
        </div>
        <div className="flex items-center gap-3">
          <Link href="/" className="text-gray-500 hover:text-gray-300 text-sm">← Dashboard</Link>
          <Link href="/paper" className="text-gray-500 hover:text-gray-300 text-sm">Paper Trading →</Link>
        </div>
      </div>

      {/* ── Controls ── */}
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
        <div>
          <label className="text-xs text-gray-400 block mb-1">Top N</label>
          <select
            value={topN}
            onChange={e => setTopN(Number(e.target.value))}
            className="bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-sm focus:outline-none focus:border-blue-500"
          >
            {[5, 10, 15, 20, 30].map(n => (
              <option key={n} value={n}>Top {n}</option>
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
            className="px-6 py-2 bg-emerald-700 hover:bg-emerald-600 disabled:opacity-40 rounded-lg text-sm font-medium whitespace-nowrap"
          >
            {scanning ? (
              <span className="flex items-center gap-2">
                <span className="animate-spin">⟳</span> Scanning…
              </span>
            ) : '▶ Run Scanner'}
          </button>
        </div>
      </div>

      {/* ── Factor Weight Legend ── */}
      <div className="flex gap-4 mb-4 flex-wrap">
        {[
          { label: 'Momentum', weight: '35%', color: '#34d399' },
          { label: 'Rel. Strength', weight: '25%', color: '#60a5fa' },
          { label: 'Trend', weight: '20%', color: '#a78bfa' },
          { label: 'Low Volatility', weight: '10%', color: '#fbbf24' },
          { label: 'Liquidity', weight: '10%', color: '#f87171' },
        ].map(f => (
          <div key={f.label} className="flex items-center gap-1.5 text-xs text-gray-400">
            <div className="w-2 h-2 rounded-full" style={{ backgroundColor: f.color }} />
            <span>{f.label}</span>
            <span className="text-gray-600">({f.weight})</span>
          </div>
        ))}
      </div>

      {/* ── Loading state ── */}
      {loadingLatest && (
        <div className="flex items-center justify-center py-24 text-gray-600">
          <span className="animate-spin mr-3">⟳</span> Loading latest scan…
        </div>
      )}

      {/* ── Results ── */}
      {!loadingLatest && results.length > 0 && (
        <>
          {/* Top 3 Podium */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 mb-6">
            {results.slice(0, 3).map((r, i) => {
              const medals = ['🥇', '🥈', '🥉']
              const borders = ['border-yellow-600/50', 'border-gray-500/50', 'border-amber-800/50']
              return (
                <div key={r.symbol} className={`bg-gray-900 border ${borders[i]} rounded-xl p-4`}>
                  <div className="flex items-center justify-between mb-2">
                    <div className="flex items-center gap-2">
                      <span className="text-lg">{medals[i]}</span>
                      <span className="font-bold font-mono text-lg text-white">{r.symbol}</span>
                    </div>
                    <div className="text-right">
                      <div className="text-2xl font-bold font-mono text-emerald-400">{r.score.toFixed(0)}</div>
                      <div className="text-xs text-gray-500">/ 100</div>
                    </div>
                  </div>
                  <p className="text-xs text-gray-400 mb-3">{r.reason}</p>
                  <div className="space-y-1">
                    <ScoreBar value={r.momentum_score} color="#34d399" />
                    <ScoreBar value={r.rs_score} color="#60a5fa" />
                    <ScoreBar value={r.trend_score} color="#a78bfa" />
                  </div>
                </div>
              )
            })}
          </div>

          {/* Full Rankings Table */}
          <div className="bg-gray-900 border border-gray-800 rounded-xl overflow-hidden">
            <div className="px-4 py-3 border-b border-gray-800 flex items-center justify-between">
              <h3 className="text-sm font-medium text-gray-300">
                Full Rankings — {lastRun?.universe_name?.replace(/_/g, ' ').toUpperCase() ?? ''}
              </h3>
              <span className="text-xs text-gray-500">{results.length} assets ranked</span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="text-gray-500 text-xs border-b border-gray-800 bg-gray-900/50">
                    <th className="text-left py-2 px-4 w-10">#</th>
                    <th className="text-left py-2 px-2 w-24">Symbol</th>
                    <th className="text-right py-2 px-4 w-20">Score</th>
                    <th className="text-left py-2 px-2">Momentum</th>
                    <th className="text-left py-2 px-2">Rel. Strength</th>
                    <th className="text-left py-2 px-2">Trend</th>
                    <th className="text-left py-2 px-2">Low Vol</th>
                    <th className="text-left py-2 px-2">Liquidity</th>
                    <th className="text-left py-2 px-4">Reason</th>
                  </tr>
                </thead>
                <tbody>
                  {results.map(r => (
                    <tr key={r.symbol} className="border-b border-gray-800/50 hover:bg-gray-800/30 transition-colors">
                      <td className="py-2 px-4 text-gray-500 font-mono text-xs">{r.rank}</td>
                      <td className="py-2 px-2 font-mono font-bold text-white">{r.symbol}</td>
                      <td className="py-2 px-4 text-right">
                        <span className={`font-mono font-bold text-base ${
                          r.score >= 75 ? 'text-emerald-400' :
                          r.score >= 50 ? 'text-yellow-400' : 'text-gray-400'
                        }`}>
                          {r.score.toFixed(0)}
                        </span>
                      </td>
                      <ScoreCell score={r.momentum_score} label="Mom" />
                      <ScoreCell score={r.rs_score} label="RS" />
                      <ScoreCell score={r.trend_score} label="Trend" />
                      <ScoreCell score={r.vol_score} label="Vol" />
                      <ScoreCell score={r.liquidity_score} label="Liq" />
                      <td className="py-2 px-4 text-gray-500 text-xs max-w-xs truncate">{r.reason}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Usage hint */}
          <div className="mt-4 p-4 bg-blue-950/30 border border-blue-900/50 rounded-xl">
            <p className="text-xs text-blue-300">
              <span className="font-medium">Tip:</span> Use these rankings to build your paper trading universe.{' '}
              <a href="/paper" className="text-blue-400 hover:underline">Open Paper Trading →</a> and add the top symbols as your universe.
            </p>
          </div>
        </>
      )}

      {!loadingLatest && results.length === 0 && !scanning && (
        <div className="flex flex-col items-center justify-center py-24 text-gray-600">
          <p className="text-lg mb-2">No scan results yet</p>
          <p className="text-sm mb-6">Select a universe and click Run Scanner</p>
          <p className="text-xs text-gray-700">
            Note: First scan fetches {universes[selectedUniverse] ?? '?'} price series — may take 30–60 seconds
          </p>
        </div>
      )}
    </div>
  )
}
