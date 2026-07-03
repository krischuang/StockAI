'use client'

import { useState, useEffect } from 'react'
import Link from 'next/link'
import { useParams, useRouter } from 'next/navigation'
import {
  LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer,
  BarChart, Bar, Cell,
} from 'recharts'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

interface Candidate {
  id: string
  formula_str: string
  complexity: number
  depth: number
  universe: string
  status: string
  quality_score: number | null
  warnings: string | null
  error: string | null
  generated_at: string
  // backtest fields
  cagr: number | null
  sharpe_ratio: number | null
  sortino_ratio: number | null
  max_drawdown_pct: number | null
  win_rate: number | null
  annual_volatility: number | null
  annual_turnover: number | null
  stability_score: number | null
  is_sharpe: number | null
  oos_sharpe: number | null
  is_cagr: number | null
  oos_cagr: number | null
  n_rebalances: number | null
  top_n: number | null
  rebalance_freq: string | null
  equity_curve: number[]
  dates: string[]
  yearly_returns: Record<string, number>
  monthly_returns: Record<string, number>
  top_holdings: Array<{ symbol: string; weight: number }>
}

function MetricCard({ label, value, suffix = '', color }: { label: string; value: string | number | null; suffix?: string; color?: string }) {
  return (
    <div className="bg-gray-800 rounded-lg p-4">
      <div className="text-xs text-gray-400 mb-1">{label}</div>
      <div className={`text-xl font-bold ${color ?? 'text-white'}`}>
        {value != null ? `${value}${suffix}` : '—'}
      </div>
    </div>
  )
}

export default function AlphaDetailPage() {
  const { id } = useParams<{ id: string }>()
  const router = useRouter()
  const [alpha, setAlpha] = useState<Candidate | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    if (!id) return
    fetch(`${API}/api/alpha-gen/candidates/${id}`)
      .then(r => r.ok ? r.json() : null)
      .then(d => { setAlpha(d); setLoading(false) })
  }, [id])

  const updateStatus = async (action: 'accept' | 'reject' | 'promote') => {
    const res = await fetch(`${API}/api/alpha-gen/candidates/${id}/${action}`, { method: 'POST' })
    if (action === 'promote' && res.ok) {
      // Navigate to Registry so user can see the new strategy entry
      router.push('/registry')
      return
    }
    const updated = await fetch(`${API}/api/alpha-gen/candidates/${id}`)
    if (updated.ok) setAlpha(await updated.json())
  }

  if (loading) return <div className="p-6 text-gray-400">Loading...</div>
  if (!alpha) return <div className="p-6 text-red-400">Alpha not found</div>

  // Build equity chart data
  const equityData = (alpha.equity_curve ?? []).map((v, i) => ({
    date: alpha.dates?.[i] ?? i,
    value: v,
  }))

  // Year-by-year data
  const yearData = Object.entries(alpha.yearly_returns ?? {}).map(([y, v]) => ({
    year: y,
    return: v,
  }))

  // Monthly returns heatmap data
  const monthlyEntries = Object.entries(alpha.monthly_returns ?? {})
  const years = [...new Set(monthlyEntries.map(([k]) => k.slice(0, 4)))].sort()
  const MONTHS = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']

  const getMonthlyColor = (v: number | undefined) => {
    if (v == null) return 'bg-gray-800'
    if (v >= 5) return 'bg-emerald-700'
    if (v >= 2) return 'bg-emerald-900'
    if (v >= 0) return 'bg-emerald-950'
    if (v >= -2) return 'bg-red-950'
    if (v >= -5) return 'bg-red-900'
    return 'bg-red-700'
  }

  const monthlyMap: Record<string, number> = {}
  for (const [k, v] of monthlyEntries) monthlyMap[k] = v

  const warnings = (() => {
    try { return typeof alpha.warnings === 'string' ? JSON.parse(alpha.warnings) : (alpha.warnings ?? []) }
    catch { return [] }
  })()

  return (
    <div className="p-6 space-y-6">
      {/* Header */}
      <div className="flex items-start justify-between">
        <div>
          <Link href="/alpha-gen" className="text-xs text-gray-500 hover:text-gray-300 mb-2 block">← Back to Generator</Link>
          <h1 className="text-xl font-bold text-white font-mono">{alpha.formula_str}</h1>
          <div className="flex items-center gap-3 mt-2">
            <span className="text-xs text-gray-400">depth {alpha.depth} · {alpha.complexity} ops · {alpha.universe}</span>
            {warnings.length > 0 && warnings.map((w: string) => (
              <span key={w} className="text-xs bg-yellow-900/50 text-yellow-400 px-2 py-0.5 rounded">{w}</span>
            ))}
          </div>
        </div>
        <div className="flex gap-2">
          {alpha.status === 'backtested' && (
            <>
              <button onClick={() => updateStatus('accept')} className="px-4 py-2 bg-emerald-700 hover:bg-emerald-600 text-white text-sm rounded-lg font-medium">Accept</button>
              <button onClick={() => updateStatus('reject')} className="px-4 py-2 bg-red-800 hover:bg-red-700 text-white text-sm rounded-lg font-medium">Reject</button>
            </>
          )}
          {alpha.status === 'accepted' && (
            <button onClick={() => updateStatus('promote')} className="px-4 py-2 bg-purple-700 hover:bg-purple-600 text-white text-sm rounded-lg font-medium">Promote to Registry</button>
          )}
          <span className={`my-auto px-3 py-1 rounded text-sm font-medium ${
            alpha.status === 'accepted' ? 'bg-emerald-900 text-emerald-300' :
            alpha.status === 'rejected' ? 'bg-red-900 text-red-400' :
            alpha.status === 'promoted' ? 'bg-purple-900 text-purple-300' :
            'bg-gray-700 text-gray-300'
          }`}>{alpha.status}</span>
        </div>
      </div>

      {/* Key metrics */}
      <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-3">
        <MetricCard label="Quality Score" value={alpha.quality_score?.toFixed(3) ?? null} />
        <MetricCard label="Sharpe" value={alpha.sharpe_ratio?.toFixed(2) ?? null} color={alpha.sharpe_ratio != null && alpha.sharpe_ratio >= 1 ? 'text-emerald-400' : 'text-white'} />
        <MetricCard label="CAGR" value={alpha.cagr?.toFixed(1) ?? null} suffix="%" color={alpha.cagr != null && alpha.cagr >= 0 ? 'text-emerald-400' : 'text-red-400'} />
        <MetricCard label="Max DD" value={alpha.max_drawdown_pct?.toFixed(1) ?? null} suffix="%" color="text-red-400" />
        <MetricCard label="Ann. Vol" value={alpha.annual_volatility?.toFixed(1) ?? null} suffix="%" />
        <MetricCard label="Sortino" value={alpha.sortino_ratio?.toFixed(2) ?? null} />
        <MetricCard label="Win Rate" value={alpha.win_rate != null ? (alpha.win_rate * 100).toFixed(1) : null} suffix="%" />
        <MetricCard label="Stability" value={alpha.stability_score?.toFixed(3) ?? null} />
        <MetricCard label="Ann. Turnover" value={alpha.annual_turnover?.toFixed(1) ?? null} suffix="x" />
        <MetricCard label="Rebalances" value={alpha.n_rebalances} />
        <MetricCard label="Top N" value={alpha.top_n} />
        <MetricCard label="Rebal Freq" value={alpha.rebalance_freq} />
      </div>

      {/* IS vs OOS */}
      {alpha.is_sharpe != null && (
        <div className="bg-gray-900 rounded-xl border border-gray-800 p-5">
          <h2 className="text-sm font-semibold text-gray-300 mb-4">In-Sample vs Out-of-Sample (70/30 split)</h2>
          <div className="grid grid-cols-2 gap-6">
            <div className="space-y-3">
              <div className="text-xs font-medium text-gray-400 uppercase">In-Sample (first 70%)</div>
              <div className="flex justify-between text-sm">
                <span className="text-gray-400">Sharpe</span>
                <span className="font-mono text-white">{alpha.is_sharpe?.toFixed(2)}</span>
              </div>
              <div className="flex justify-between text-sm">
                <span className="text-gray-400">CAGR</span>
                <span className="font-mono text-emerald-400">{alpha.is_cagr?.toFixed(1)}%</span>
              </div>
            </div>
            <div className="space-y-3">
              <div className="text-xs font-medium text-gray-400 uppercase">Out-of-Sample (last 30%)</div>
              <div className="flex justify-between text-sm">
                <span className="text-gray-400">Sharpe</span>
                <span className={`font-mono ${(alpha.oos_sharpe ?? 0) >= 0.5 ? 'text-emerald-400' : 'text-yellow-400'}`}>{alpha.oos_sharpe?.toFixed(2)}</span>
              </div>
              <div className="flex justify-between text-sm">
                <span className="text-gray-400">CAGR</span>
                <span className={`font-mono ${(alpha.oos_cagr ?? 0) >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>{alpha.oos_cagr?.toFixed(1)}%</span>
              </div>
            </div>
          </div>
          {alpha.is_sharpe != null && alpha.oos_sharpe != null && (
            <div className="mt-4 p-3 rounded-lg bg-gray-800 text-xs">
              {alpha.oos_sharpe >= alpha.is_sharpe * 0.5
                ? <span className="text-emerald-400">OOS Sharpe is {((alpha.oos_sharpe / alpha.is_sharpe) * 100).toFixed(0)}% of IS Sharpe — good OOS retention</span>
                : <span className="text-yellow-400">OOS Sharpe drops to {((alpha.oos_sharpe / alpha.is_sharpe) * 100).toFixed(0)}% of IS Sharpe — possible overfitting</span>
              }
            </div>
          )}
        </div>
      )}

      {/* Equity curve */}
      {equityData.length > 0 && (
        <div className="bg-gray-900 rounded-xl border border-gray-800 p-5">
          <h2 className="text-sm font-semibold text-gray-300 mb-4">Equity Curve</h2>
          <ResponsiveContainer width="100%" height={260}>
            <LineChart data={equityData}>
              <XAxis dataKey="date" tick={{ fontSize: 10, fill: '#9ca3af' }} tickLine={false}
                tickFormatter={v => String(v).slice(0, 7)}
                interval={Math.floor(equityData.length / 8)} />
              <YAxis tick={{ fontSize: 10, fill: '#9ca3af' }} tickLine={false} tickFormatter={v => v.toFixed(2)} width={60} />
              <Tooltip formatter={(v: number) => v.toFixed(4)} labelFormatter={l => String(l).slice(0, 10)}
                contentStyle={{ background: '#111827', border: '1px solid #374151', borderRadius: 8 }}
                labelStyle={{ color: '#d1d5db' }} itemStyle={{ color: '#a78bfa' }} />
              <Line type="monotone" dataKey="value" stroke="#a78bfa" strokeWidth={2} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Year-by-year */}
        {yearData.length > 0 && (
          <div className="bg-gray-900 rounded-xl border border-gray-800 p-5">
            <h2 className="text-sm font-semibold text-gray-300 mb-4">Year-by-Year Returns</h2>
            <ResponsiveContainer width="100%" height={200}>
              <BarChart data={yearData}>
                <XAxis dataKey="year" tick={{ fontSize: 10, fill: '#9ca3af' }} tickLine={false} />
                <YAxis tick={{ fontSize: 10, fill: '#9ca3af' }} tickLine={false} tickFormatter={v => `${v}%`} width={45} />
                <Tooltip formatter={(v: number) => `${v.toFixed(1)}%`}
                  contentStyle={{ background: '#111827', border: '1px solid #374151', borderRadius: 8 }}
                  labelStyle={{ color: '#d1d5db' }} />
                <Bar dataKey="return" radius={[3, 3, 0, 0]}>
                  {yearData.map((d, i) => (
                    <Cell key={i} fill={d.return >= 0 ? '#10b981' : '#ef4444'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}

        {/* Top holdings */}
        {alpha.top_holdings?.length > 0 && (
          <div className="bg-gray-900 rounded-xl border border-gray-800 p-5">
            <h2 className="text-sm font-semibold text-gray-300 mb-4">Last Rebalance Holdings</h2>
            <div className="space-y-2">
              {alpha.top_holdings.map(h => (
                <div key={h.symbol} className="flex items-center gap-3">
                  <span className="text-sm font-mono text-white w-16">{h.symbol}</span>
                  <div className="flex-1 h-2 bg-gray-700 rounded-full overflow-hidden">
                    <div className="h-full bg-violet-500" style={{ width: `${h.weight * 100}%` }} />
                  </div>
                  <span className="text-xs text-gray-400 w-12 text-right">{(h.weight * 100).toFixed(1)}%</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Monthly heatmap */}
      {years.length > 0 && (
        <div className="bg-gray-900 rounded-xl border border-gray-800 p-5">
          <h2 className="text-sm font-semibold text-gray-300 mb-4">Monthly Returns Heatmap</h2>
          <div className="overflow-x-auto">
            <table className="text-xs w-full">
              <thead>
                <tr>
                  <th className="text-left text-gray-500 pb-2 pr-3">Year</th>
                  {MONTHS.map(m => <th key={m} className="text-gray-500 pb-2 px-1 w-10">{m}</th>)}
                  <th className="text-gray-500 pb-2 pl-2">Ann.</th>
                </tr>
              </thead>
              <tbody>
                {years.map(yr => {
                  const annRet = alpha.yearly_returns?.[yr]
                  return (
                    <tr key={yr}>
                      <td className="text-gray-400 pr-3 py-0.5">{yr}</td>
                      {Array.from({ length: 12 }, (_, i) => {
                        const key = `${yr}-${String(i + 1).padStart(2, '0')}`
                        const val = monthlyMap[key]
                        return (
                          <td key={i} className="px-0.5 py-0.5">
                            <div className={`w-10 h-7 rounded flex items-center justify-center text-xs font-medium ${getMonthlyColor(val)} ${val != null ? 'text-white' : 'text-transparent'}`}
                              title={val != null ? `${val.toFixed(1)}%` : 'No data'}>
                              {val != null ? val.toFixed(0) : ''}
                            </div>
                          </td>
                        )
                      })}
                      <td className={`pl-2 font-medium ${(annRet ?? 0) >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>
                        {annRet != null ? `${annRet.toFixed(1)}%` : '—'}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}
