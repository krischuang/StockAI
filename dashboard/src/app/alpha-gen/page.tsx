'use client'

import { useState, useEffect, useCallback } from 'react'
import { useRouter } from 'next/navigation'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

const UNIVERSES = [
  { id: 'nasdaq20', label: 'NASDAQ 20' },
  { id: 'faang', label: 'FAANG+' },
  { id: 'sp_sectors', label: 'S&P Sectors' },
  { id: 'etf_mix', label: 'ETF Mix' },
]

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
  sharpe_ratio: number | null
  cagr: number | null
  max_drawdown_pct: number | null
  is_sharpe: number | null
  oos_sharpe: number | null
  annual_turnover: number | null
}

interface Job {
  id: string
  status: string
  n_alphas: number
  n_generated: number
  n_accepted: number
  universe: string
  started_at: string
  completed_at: string | null
  error: string | null
}

function ScoreBar({ value }: { value: number | null }) {
  if (value == null) return <span className="text-gray-500">—</span>
  const pct = Math.round(value * 100)
  const color = pct >= 60 ? 'bg-emerald-500' : pct >= 40 ? 'bg-yellow-500' : 'bg-red-500'
  return (
    <div className="flex items-center gap-2">
      <div className="w-16 h-2 bg-gray-700 rounded-full overflow-hidden">
        <div className={`h-full ${color}`} style={{ width: `${pct}%` }} />
      </div>
      <span className="text-xs text-gray-300">{(value).toFixed(3)}</span>
    </div>
  )
}

function StatusBadge({ status }: { status: string }) {
  const colors: Record<string, string> = {
    generated: 'bg-gray-700 text-gray-300',
    backtested: 'bg-blue-900 text-blue-300',
    accepted: 'bg-emerald-900 text-emerald-300',
    rejected: 'bg-red-900 text-red-400',
    promoted: 'bg-purple-900 text-purple-300',
  }
  return (
    <span className={`px-2 py-0.5 rounded text-xs font-medium ${colors[status] ?? 'bg-gray-700 text-gray-300'}`}>
      {status}
    </span>
  )
}

export default function AlphaGenPage() {
  const router = useRouter()
  const [universe, setUniverse] = useState('nasdaq20')
  const [nAlphas, setNAlphas] = useState(20)
  const [topN, setTopN] = useState(10)
  const [rebalFreq, setRebalFreq] = useState('W')
  const [maxDepth, setMaxDepth] = useState(4)
  const [minQuality, setMinQuality] = useState(0.35)
  const [lookback, setLookback] = useState(504)

  const [jobId, setJobId] = useState<string | null>(null)
  const [job, setJob] = useState<Job | null>(null)
  const [loading, setLoading] = useState(false)
  const [candidates, setCandidates] = useState<Candidate[]>([])
  const [filterStatus, setFilterStatus] = useState<string>('all')
  const [filterUniverse, setFilterUniverse] = useState<string>('')

  const fetchCandidates = useCallback(async () => {
    const params = new URLSearchParams({ limit: '200' })
    if (filterStatus !== 'all') params.set('status', filterStatus)
    if (filterUniverse) params.set('universe', filterUniverse)
    const res = await fetch(`${API}/api/alpha-gen/candidates?${params}`)
    if (res.ok) setCandidates(await res.json())
  }, [filterStatus, filterUniverse])

  useEffect(() => { fetchCandidates() }, [fetchCandidates])

  useEffect(() => {
    if (!jobId || job?.status === 'completed' || job?.status === 'failed') return
    const timer = setInterval(async () => {
      const res = await fetch(`${API}/api/alpha-gen/jobs/${jobId}`)
      if (res.ok) {
        const j = await res.json()
        setJob(j)
        if (j.status === 'completed' || j.status === 'failed') {
          clearInterval(timer)
          fetchCandidates()
        }
      }
    }, 2000)
    return () => clearInterval(timer)
  }, [jobId, job?.status, fetchCandidates])

  const startGeneration = async () => {
    setLoading(true)
    try {
      const res = await fetch(`${API}/api/alpha-gen/generate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          universe,
          n_alphas: nAlphas,
          top_n: topN,
          rebalance_freq: rebalFreq,
          max_depth: maxDepth,
          min_quality: minQuality,
          lookback_days: lookback,
        }),
      })
      if (res.ok) {
        const data = await res.json()
        setJobId(data.job_id)
        setJob({ id: data.job_id, status: 'running', n_alphas: nAlphas, n_generated: 0, n_accepted: 0, universe, started_at: new Date().toISOString(), completed_at: null, error: null })
      }
    } finally {
      setLoading(false)
    }
  }

  const updateStatus = async (id: string, action: 'accept' | 'reject' | 'promote') => {
    await fetch(`${API}/api/alpha-gen/candidates/${id}/${action}`, { method: 'POST' })
    if (action === 'promote') {
      router.push('/registry')
      return
    }
    fetchCandidates()
  }

  const isRunning = job?.status === 'running'
  const progress = job ? Math.round((job.n_generated / Math.max(job.n_alphas, 1)) * 100) : 0

  return (
    <div className="p-6 space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">Alpha Generator</h1>
        <p className="text-gray-400 text-sm mt-1">Automatically generate, test, and rank candidate alpha formulas</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Config panel */}
        <div className="lg:col-span-1 bg-gray-900 rounded-xl border border-gray-800 p-5 space-y-5">
          <h2 className="text-sm font-semibold text-gray-300 uppercase tracking-wider">Generator Config</h2>

          <div>
            <label className="text-xs text-gray-400 mb-1 block">Universe</label>
            <div className="grid grid-cols-2 gap-2">
              {UNIVERSES.map(u => (
                <button key={u.id}
                  onClick={() => setUniverse(u.id)}
                  className={`px-3 py-1.5 rounded text-xs font-medium transition-colors ${universe === u.id ? 'bg-violet-600 text-white' : 'bg-gray-800 text-gray-400 hover:bg-gray-700'}`}
                >
                  {u.label}
                </button>
              ))}
            </div>
          </div>

          <div>
            <label className="text-xs text-gray-400 mb-1 block">Alphas to generate: <span className="text-white">{nAlphas}</span></label>
            <input type="range" min={5} max={200} step={5} value={nAlphas} onChange={e => setNAlphas(+e.target.value)}
              className="w-full accent-violet-500" />
          </div>

          <div>
            <label className="text-xs text-gray-400 mb-1 block">Top N holdings: <span className="text-white">{topN}</span></label>
            <input type="range" min={3} max={30} step={1} value={topN} onChange={e => setTopN(+e.target.value)}
              className="w-full accent-violet-500" />
          </div>

          <div>
            <label className="text-xs text-gray-400 mb-1 block">Max formula depth: <span className="text-white">{maxDepth}</span></label>
            <input type="range" min={2} max={6} step={1} value={maxDepth} onChange={e => setMaxDepth(+e.target.value)}
              className="w-full accent-violet-500" />
          </div>

          <div>
            <label className="text-xs text-gray-400 mb-1 block">Min quality score: <span className="text-white">{minQuality.toFixed(2)}</span></label>
            <input type="range" min={0.1} max={0.8} step={0.05} value={minQuality} onChange={e => setMinQuality(+e.target.value)}
              className="w-full accent-violet-500" />
          </div>

          <div>
            <label className="text-xs text-gray-400 mb-1 block">Lookback days: <span className="text-white">{lookback}</span></label>
            <input type="range" min={100} max={1260} step={63} value={lookback} onChange={e => setLookback(+e.target.value)}
              className="w-full accent-violet-500" />
          </div>

          <div className="flex gap-2">
            <label className="text-xs text-gray-400 my-auto">Rebalance:</label>
            {[['D','Daily'],['W','Weekly'],['M','Monthly']].map(([v,l]) => (
              <button key={v} onClick={() => setRebalFreq(v)}
                className={`px-3 py-1 rounded text-xs font-medium ${rebalFreq === v ? 'bg-violet-600 text-white' : 'bg-gray-800 text-gray-400 hover:bg-gray-700'}`}
              >{l}</button>
            ))}
          </div>

          <button
            onClick={startGeneration}
            disabled={loading || isRunning}
            className="w-full py-2.5 bg-violet-600 hover:bg-violet-500 disabled:bg-gray-700 disabled:text-gray-500 text-white rounded-lg font-semibold text-sm transition-colors"
          >
            {isRunning ? 'Generating...' : loading ? 'Starting...' : 'Generate Alphas'}
          </button>
        </div>

        {/* Job status + results */}
        <div className="lg:col-span-2 space-y-4">
          {/* Job progress */}
          {job && (
            <div className="bg-gray-900 rounded-xl border border-gray-800 p-5">
              <div className="flex items-center justify-between mb-3">
                <div>
                  <span className="text-sm font-semibold text-white">Job {job.id.slice(0, 8)}…</span>
                  <span className={`ml-3 px-2 py-0.5 rounded text-xs font-medium ${job.status === 'completed' ? 'bg-emerald-900 text-emerald-300' : job.status === 'failed' ? 'bg-red-900 text-red-400' : 'bg-yellow-900 text-yellow-300'}`}>
                    {job.status}
                  </span>
                </div>
                <div className="text-sm text-gray-400">
                  {job.n_generated}/{job.n_alphas} generated · {job.n_accepted} accepted
                </div>
              </div>
              <div className="w-full h-2 bg-gray-700 rounded-full overflow-hidden">
                <div className="h-full bg-violet-500 transition-all duration-500 rounded-full" style={{ width: `${progress}%` }} />
              </div>
              {job.error && <p className="text-red-400 text-xs mt-2">{job.error}</p>}
            </div>
          )}

          {/* Filters */}
          <div className="flex gap-3 items-center">
            <div className="flex gap-2">
              {['all','backtested','accepted','rejected'].map(s => (
                <button key={s} onClick={() => setFilterStatus(s)}
                  className={`px-3 py-1 rounded text-xs font-medium transition-colors ${filterStatus === s ? 'bg-violet-600 text-white' : 'bg-gray-800 text-gray-400 hover:bg-gray-700'}`}>
                  {s === 'all' ? 'All' : s.charAt(0).toUpperCase() + s.slice(1)}
                </button>
              ))}
            </div>
            <select value={filterUniverse} onChange={e => setFilterUniverse(e.target.value)}
              className="bg-gray-800 text-gray-300 text-xs rounded px-2 py-1 border border-gray-700">
              <option value="">All universes</option>
              {UNIVERSES.map(u => <option key={u.id} value={u.id}>{u.label}</option>)}
            </select>
            <button onClick={fetchCandidates} className="ml-auto text-xs text-gray-400 hover:text-white px-3 py-1 bg-gray-800 rounded">Refresh</button>
          </div>

          {/* Candidates table */}
          <div className="bg-gray-900 rounded-xl border border-gray-800 overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="text-xs text-gray-400 uppercase border-b border-gray-800">
                    <th className="text-left p-3">Formula</th>
                    <th className="text-right p-3">Quality</th>
                    <th className="text-right p-3">Sharpe</th>
                    <th className="text-right p-3">IS/OOS</th>
                    <th className="text-right p-3">CAGR%</th>
                    <th className="text-right p-3">MaxDD%</th>
                    <th className="p-3">Status</th>
                    <th className="p-3">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {candidates.length === 0 ? (
                    <tr>
                      <td colSpan={8} className="text-center text-gray-500 py-12">
                        No candidates yet. Run the generator to start.
                      </td>
                    </tr>
                  ) : candidates.map(c => (
                    <tr key={c.id} className="border-b border-gray-800/50 hover:bg-gray-800/40 transition-colors">
                      <td className="p-3 max-w-xs">
                        <a href={`/alpha-gen/${c.id}`} className="font-mono text-xs text-violet-400 hover:text-violet-300 truncate block max-w-[200px]" title={c.formula_str}>
                          {c.formula_str}
                        </a>
                        <div className="text-xs text-gray-500 mt-0.5">depth {c.depth} · {c.complexity} ops · {c.universe}</div>
                        {c.warnings && (() => {
                          try {
                            const w = typeof c.warnings === 'string' ? JSON.parse(c.warnings) : c.warnings
                            return Array.isArray(w) && w.length > 0 ? (
                              <div className="flex flex-wrap gap-1 mt-1">
                                {w.map((warn: string) => (
                                  <span key={warn} className="text-xs bg-yellow-900/50 text-yellow-400 px-1 rounded">{warn}</span>
                                ))}
                              </div>
                            ) : null
                          } catch { return null }
                        })()}
                        {c.error && <div className="text-xs text-red-400 mt-0.5 truncate max-w-[200px]">{c.error}</div>}
                      </td>
                      <td className="p-3 text-right">
                        <ScoreBar value={c.quality_score} />
                      </td>
                      <td className="p-3 text-right font-mono text-xs">
                        {c.sharpe_ratio != null ? <span className={c.sharpe_ratio >= 1 ? 'text-emerald-400' : c.sharpe_ratio >= 0 ? 'text-gray-300' : 'text-red-400'}>{c.sharpe_ratio.toFixed(2)}</span> : '—'}
                      </td>
                      <td className="p-3 text-right font-mono text-xs">
                        {c.is_sharpe != null && c.oos_sharpe != null
                          ? <><span className="text-gray-300">{c.is_sharpe.toFixed(2)}</span><span className="text-gray-500">/</span><span className={c.oos_sharpe >= 0.5 ? 'text-emerald-400' : 'text-yellow-400'}>{c.oos_sharpe.toFixed(2)}</span></>
                          : '—'}
                      </td>
                      <td className="p-3 text-right font-mono text-xs">
                        {c.cagr != null ? <span className={c.cagr >= 0 ? 'text-emerald-400' : 'text-red-400'}>{c.cagr.toFixed(1)}%</span> : '—'}
                      </td>
                      <td className="p-3 text-right font-mono text-xs">
                        {c.max_drawdown_pct != null ? <span className="text-red-400">{c.max_drawdown_pct.toFixed(1)}%</span> : '—'}
                      </td>
                      <td className="p-3">
                        <StatusBadge status={c.status} />
                      </td>
                      <td className="p-3">
                        <div className="flex gap-1">
                          {c.status === 'backtested' && (
                            <>
                              <button onClick={() => updateStatus(c.id, 'accept')}
                                className="px-2 py-0.5 text-xs bg-emerald-900 text-emerald-300 hover:bg-emerald-800 rounded">✓</button>
                              <button onClick={() => updateStatus(c.id, 'reject')}
                                className="px-2 py-0.5 text-xs bg-red-900 text-red-400 hover:bg-red-800 rounded">✗</button>
                            </>
                          )}
                          {c.status === 'accepted' && (
                            <button onClick={() => updateStatus(c.id, 'promote')}
                              className="px-2 py-0.5 text-xs bg-purple-900 text-purple-300 hover:bg-purple-800 rounded">Promote</button>
                          )}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
