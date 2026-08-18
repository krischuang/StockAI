'use client'

import { useState, useEffect, useCallback, useMemo } from 'react'
import Link from 'next/link'
import { formatSydneyDateTime } from '@/lib/datetime'
import { GroupTabs } from '@/components/GroupTabs'
import { RESEARCH_TABS } from '@/lib/navGroups'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

const UNIVERSES = [
  { id: 'nasdaq20', label: 'NASDAQ 20' },
  { id: 'faang', label: 'FAANG+' },
  { id: 'sp_sectors', label: 'S&P Sectors' },
  { id: 'etf_mix', label: 'ETF Mix' },
]

interface Candidate {
  id: string
  job_id: string | null
  formula_str: string
  complexity: number
  depth: number
  universe: string
  status: string
  quality_score: number | null
  warnings: string | null
  error: string | null
  generated_at: string
  promoted_at: string | null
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
  n_structure_passed?: number
  n_signal_passed?: number
  n_backtest_passed?: number
  n_walkforward_passed?: number
  n_overfitting_passed?: number
  runtime_seconds?: number | null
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
    running: 'bg-yellow-900 text-yellow-300',
    completed: 'bg-emerald-900 text-emerald-300',
    failed: 'bg-red-900 text-red-400',
  }
  return (
    <span className={`px-2 py-0.5 rounded text-xs font-medium ${colors[status] ?? 'bg-gray-700 text-gray-300'}`}>
      {status}
    </span>
  )
}

function StatCard({ label, value, sub }: { label: string; value: React.ReactNode; sub?: string }) {
  return (
    <div className="bg-gray-950/60 rounded-lg px-3 py-2.5">
      <div className="text-gray-600 text-[10px] uppercase tracking-wide">{label}</div>
      <div className="text-lg font-bold text-white mt-0.5">{value}</div>
      {sub && <div className="text-gray-600 text-xs mt-0.5">{sub}</div>}
    </div>
  )
}

// ─── Pipeline stage funnel ──────────────────────────────────────────────────
// Maps the 6-stage view the dashboard shows onto the real AlphaValidationPipeline
// stage counts persisted on the job row. "Overfitting Detection" is the
// pipeline's Monte-Carlo ruin-probability check — the closest real robustness
// gate to what the label describes.

interface Stage { label: string; into: number; out: number }

function buildStages(job: Job): Stage[] {
  const gen = job.n_generated ?? 0
  const bt = job.n_backtest_passed ?? 0
  const wf = job.n_walkforward_passed ?? 0
  const of = job.n_overfitting_passed ?? 0
  const acc = job.n_accepted ?? 0
  return [
    { label: 'Generate Candidates', into: job.n_alphas, out: gen },
    { label: 'Backtest',            into: gen, out: bt },
    { label: 'Walk Forward',        into: bt,  out: wf },
    { label: 'Overfitting Detection', into: wf, out: of },
    { label: 'Quality Ranking',     into: of,  out: acc },
    { label: 'Champion Promotion',  into: acc, out: acc }, // promotion count filled in by caller
  ]
}

function StagePipeline({ job, promotedCount }: { job: Job; promotedCount: number }) {
  const stages = buildStages(job)
  stages[5].out = promotedCount
  const running = job.status === 'running'

  return (
    <div className="flex flex-col md:flex-row gap-2">
      {stages.map((s, i) => {
        const passRate = s.into > 0 ? Math.round((s.out / s.into) * 100) : null
        const reached = s.into > 0 || i === 0
        return (
          <div key={s.label} className="flex-1 flex items-center gap-2">
            <div className={`flex-1 rounded-lg border p-3 ${reached ? 'border-gray-700 bg-gray-950/60' : 'border-gray-800/50 bg-gray-950/20'}`}>
              <div className="text-xs font-medium text-gray-300">{s.label}</div>
              <div className="flex items-baseline gap-1.5 mt-1">
                <span className="text-xl font-bold text-white">{s.out}</span>
                <span className="text-gray-600 text-xs">/ {s.into} in</span>
              </div>
              <div className="text-xs mt-0.5">
                {running && i === stages.length - 1 ? (
                  <span className="text-yellow-400">running…</span>
                ) : passRate != null ? (
                  <span className={passRate >= 50 ? 'text-emerald-400' : 'text-orange-400'}>{passRate}% passed</span>
                ) : (
                  <span className="text-gray-700">—</span>
                )}
              </div>
            </div>
            {i < stages.length - 1 && <span className="text-gray-700 hidden md:block">→</span>}
          </div>
        )
      })}
    </div>
  )
}

export default function ResearchPipelinePage() {
  // Advanced / manual-run config — collapsed by default
  const [showAdvanced, setShowAdvanced] = useState(false)
  const [universe, setUniverse] = useState('nasdaq20')
  const [nAlphas, setNAlphas] = useState(20)
  const [topN, setTopN] = useState(10)
  const [rebalFreq, setRebalFreq] = useState('W')
  const [maxDepth, setMaxDepth] = useState(4)
  const [minQuality, setMinQuality] = useState(0.35)
  const [lookback, setLookback] = useState(504)

  const [jobId, setJobId] = useState<string | null>(null)
  const [job, setJob] = useState<Job | null>(null)
  const [jobHistory, setJobHistory] = useState<Job[]>([])
  const [starting, setStarting] = useState(false)
  const [candidates, setCandidates] = useState<Candidate[]>([])
  const [promoted, setPromoted] = useState<Candidate[]>([])
  const [filterStatus, setFilterStatus] = useState<string>('all')
  const [filterUniverse, setFilterUniverse] = useState<string>('')

  const fetchCandidates = useCallback(async () => {
    const params = new URLSearchParams({ limit: '200' })
    if (filterStatus !== 'all') params.set('status', filterStatus)
    if (filterUniverse) params.set('universe', filterUniverse)
    const res = await fetch(`${API}/api/alpha-gen/candidates?${params}`)
    if (res.ok) setCandidates(await res.json())
  }, [filterStatus, filterUniverse])

  const fetchPromoted = useCallback(async () => {
    const res = await fetch(`${API}/api/alpha-gen/candidates?status=promoted&limit=200`)
    if (res.ok) setPromoted(await res.json())
  }, [])

  const fetchHistory = useCallback(async () => {
    const res = await fetch(`${API}/api/alpha-gen/jobs?limit=20`)
    if (res.ok) setJobHistory(await res.json())
  }, [])

  const fetchLatestJob = useCallback(async () => {
    const res = await fetch(`${API}/api/alpha-gen/jobs/latest`)
    if (res.ok) setJob(await res.json())
  }, [])

  useEffect(() => { fetchCandidates() }, [fetchCandidates])
  useEffect(() => { fetchPromoted() }, [fetchPromoted])
  useEffect(() => { fetchHistory() }, [fetchHistory])
  useEffect(() => { if (!jobId) fetchLatestJob() }, [jobId, fetchLatestJob])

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
          fetchPromoted()
          fetchHistory()
        }
      }
    }, 2000)
    return () => clearInterval(timer)
  }, [jobId, job?.status, fetchCandidates, fetchPromoted, fetchHistory])

  const runPipeline = async () => {
    setStarting(true)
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
        setJob({
          id: data.job_id, status: 'running', n_alphas: nAlphas, n_generated: 0, n_accepted: 0,
          universe, started_at: new Date().toISOString(), completed_at: null, error: null,
        })
      }
    } finally {
      setStarting(false)
    }
  }

  const updateStatus = async (id: string, action: 'accept' | 'reject' | 'promote') => {
    await fetch(`${API}/api/alpha-gen/candidates/${id}/${action}`, { method: 'POST' })
    if (action === 'promote') {
      fetchPromoted()
      fetchCandidates()
      return
    }
    fetchCandidates()
  }

  const isRunning = job?.status === 'running'

  // Promoted-per-job counts, derived client-side from the promoted-candidates list
  const promotedByJob = useMemo(() => {
    const map = new Map<string, number>()
    for (const c of promoted) {
      if (!c.job_id) continue
      map.set(c.job_id, (map.get(c.job_id) ?? 0) + 1)
    }
    return map
  }, [promoted])

  const currentPromotedCount = job ? (promotedByJob.get(job.id) ?? 0) : 0

  const latestPromoted = useMemo(
    () => [...promoted].sort((a, b) => (b.promoted_at ?? '').localeCompare(a.promoted_at ?? '')).slice(0, 5),
    [promoted]
  )

  return (
    <div className="p-6 space-y-6">
      <GroupTabs tabs={RESEARCH_TABS} />
      <div className="flex items-start justify-between flex-wrap gap-3">
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-2xl font-bold text-white">Research Pipeline</h1>
            <span className="px-2 py-0.5 rounded text-[11px] font-medium bg-gray-800 text-gray-500 border border-gray-700">Read-only monitoring</span>
          </div>
          <p className="text-gray-400 text-sm mt-1">
            What happened during the latest autonomous research cycle — candidate alphas generated,
            validated, and promoted toward the Strategy Registry. Autonomous OS runs this on schedule;
            manual runs are available under Advanced for emergency use.
          </p>
        </div>
        {isRunning && (
          <span className="px-3 py-1.5 rounded-lg text-xs font-medium bg-yellow-900/40 text-yellow-300 border border-yellow-800/50 whitespace-nowrap">
            ⟳ Cycle running…
          </span>
        )}
      </div>

      {/* Primary dashboard */}
      {job && (
        <div className="bg-gray-900 rounded-xl border border-gray-800 p-5 space-y-5">
          <div className="flex items-center justify-between flex-wrap gap-2">
            <div className="flex items-center gap-3">
              <h2 className="text-sm font-semibold text-gray-300">Last Pipeline Run</h2>
              <StatusBadge status={job.status} />
            </div>
            <span className="text-xs text-gray-500">
              {job.started_at ? formatSydneyDateTime(job.started_at) : '—'}
            </span>
          </div>

          <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-7 gap-2">
            <StatCard label="Universe" value={job.universe} />
            <StatCard label="Candidates" value={job.n_generated} />
            <StatCard label="Passed Backtest" value={job.n_backtest_passed ?? '—'} />
            <StatCard label="Passed Walk-Forward" value={job.n_walkforward_passed ?? '—'} />
            <StatCard
              label="Rejected — Overfitting"
              value={(job.n_walkforward_passed ?? 0) - (job.n_overfitting_passed ?? 0)}
            />
            <StatCard label="Promoted" value={currentPromotedCount} />
            <StatCard
              label="Execution Time"
              value={job.runtime_seconds != null ? `${job.runtime_seconds.toFixed(0)}s` : '—'}
            />
          </div>

          <div>
            <h3 className="text-xs font-medium text-gray-500 uppercase tracking-wide mb-2">Pipeline Stages</h3>
            <StagePipeline job={job} promotedCount={currentPromotedCount} />
            <p className="text-xs text-gray-700 mt-2">
              Per-stage timing isn&apos;t instrumented yet — execution time above is for the full run.
            </p>
          </div>

          {job.error && <p className="text-red-400 text-xs">{job.error}</p>}
        </div>
      )}

      {/* Latest promoted strategies */}
      <div className="bg-gray-900 rounded-xl border border-gray-800 p-5">
        <div className="flex items-center justify-between mb-3">
          <h2 className="text-sm font-semibold text-gray-300">Latest Promoted Strategies</h2>
          <Link href="/registry" className="text-xs text-violet-400 hover:underline">View Strategy Registry →</Link>
        </div>
        {latestPromoted.length === 0 ? (
          <p className="text-gray-600 text-sm">No strategies promoted yet.</p>
        ) : (
          <div className="space-y-2">
            {latestPromoted.map(c => (
              <div key={c.id} className="flex items-center justify-between text-sm">
                <span className="font-mono text-xs text-gray-300 truncate max-w-md" title={c.formula_str}>{c.formula_str}</span>
                <div className="flex items-center gap-3 text-xs text-gray-500 shrink-0">
                  {c.quality_score != null && <span>quality {c.quality_score.toFixed(2)}</span>}
                  {c.sharpe_ratio != null && <span>Sharpe {c.sharpe_ratio.toFixed(2)}</span>}
                  <span>{c.promoted_at ? formatSydneyDateTime(c.promoted_at) : '—'}</span>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Advanced — manual run configuration */}
      <div className="bg-gray-900 rounded-xl border border-gray-800 overflow-hidden">
        <button
          onClick={() => setShowAdvanced(v => !v)}
          className="w-full flex items-center justify-between px-5 py-3 text-left"
        >
          <span className="text-sm font-medium text-gray-300">⚙ Advanced — manual run configuration</span>
          <span className="text-gray-600 text-xs">{showAdvanced ? '▲ collapse' : '▼ expand'}</span>
        </button>
        {showAdvanced && (
          <div className="px-5 pb-5 pt-1 border-t border-gray-800 space-y-4">
            <p className="text-xs text-gray-600">
              Most users never need this — Autonomous OS runs this pipeline on its own schedule.
              Use these controls to trigger an ad-hoc run with custom parameters.
            </p>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-x-8 gap-y-4">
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
                <label className="text-xs text-gray-400 mb-1 block">Rebalance frequency</label>
                <div className="flex gap-2">
                  {[['D', 'Daily'], ['W', 'Weekly'], ['M', 'Monthly']].map(([v, l]) => (
                    <button key={v} onClick={() => setRebalFreq(v)}
                      className={`px-3 py-1 rounded text-xs font-medium ${rebalFreq === v ? 'bg-violet-600 text-white' : 'bg-gray-800 text-gray-400 hover:bg-gray-700'}`}
                    >{l}</button>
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
            </div>
            <div className="pt-2 border-t border-gray-800/60 flex items-center gap-3">
              <button
                onClick={runPipeline}
                disabled={starting || isRunning}
                className="px-4 py-2 bg-gray-800 hover:bg-gray-700 border border-gray-700 disabled:opacity-50 text-gray-200 rounded-lg text-sm font-medium transition-colors whitespace-nowrap"
              >
                {isRunning ? 'Running…' : starting ? 'Starting…' : 'Manual Override: Run Now'}
              </button>
              <span className="text-xs text-gray-600">Triggers an ad-hoc cycle outside the schedule.</span>
            </div>
          </div>
        )}
      </div>

      {/* Pipeline history */}
      <div className="bg-gray-900 rounded-xl border border-gray-800 overflow-hidden">
        <div className="px-5 py-3 border-b border-gray-800">
          <h2 className="text-sm font-semibold text-gray-300">Pipeline History</h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="text-xs text-gray-400 uppercase border-b border-gray-800">
                <th className="text-left p-3">Date</th>
                <th className="text-right p-3">Duration</th>
                <th className="text-left p-3">Universe</th>
                <th className="text-right p-3">Candidates</th>
                <th className="text-right p-3">Accepted</th>
                <th className="text-right p-3">Rejected</th>
                <th className="text-right p-3">Promoted</th>
                <th className="p-3">Status</th>
              </tr>
            </thead>
            <tbody>
              {jobHistory.length === 0 ? (
                <tr><td colSpan={8} className="text-center text-gray-500 py-8">No pipeline runs yet.</td></tr>
              ) : jobHistory.map(h => (
                <tr key={h.id} className="border-b border-gray-800/50 hover:bg-gray-800/40 transition-colors">
                  <td className="p-3 text-xs text-gray-400">{h.started_at ? formatSydneyDateTime(h.started_at) : '—'}</td>
                  <td className="p-3 text-right font-mono text-xs text-gray-400">
                    {h.runtime_seconds != null ? `${h.runtime_seconds.toFixed(0)}s` : '—'}
                  </td>
                  <td className="p-3 text-xs text-gray-300">{h.universe}</td>
                  <td className="p-3 text-right font-mono text-xs text-gray-300">{h.n_generated}</td>
                  <td className="p-3 text-right font-mono text-xs text-emerald-400">{h.n_accepted}</td>
                  <td className="p-3 text-right font-mono text-xs text-red-400">{h.n_generated - h.n_accepted}</td>
                  <td className="p-3 text-right font-mono text-xs text-purple-400">{promotedByJob.get(h.id) ?? 0}</td>
                  <td className="p-3"><StatusBadge status={h.status} /></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Candidates browser */}
      <div className="space-y-3">
        <div className="flex gap-3 items-center flex-wrap">
          <h2 className="text-sm font-semibold text-gray-300">Latest Candidates</h2>
          <div className="flex gap-2 ml-2">
            {['all', 'backtested', 'accepted', 'rejected'].map(s => (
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
                      No candidates yet. Run the pipeline to start.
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

      {/* Workflow integration */}
      <div className="bg-gray-900 rounded-xl border border-gray-800 p-5">
        <h2 className="text-sm font-semibold text-gray-300 mb-1">Where This Feeds</h2>
        <p className="text-xs text-gray-600 mb-4">Promoted strategies flow into the rest of Quant OS without manual export.</p>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
          <Link href="/registry" className="block bg-gray-950/60 border border-gray-800/60 rounded-lg p-3 hover:border-gray-700 transition-colors">
            <div className="text-gray-300 font-medium mb-1">Strategy Registry</div>
            <div className="text-gray-600">Promoted candidates create a strategy entry automatically.</div>
          </Link>
          <Link href="/alpha" className="block bg-gray-950/60 border border-gray-800/60 rounded-lg p-3 hover:border-gray-700 transition-colors">
            <div className="text-gray-300 font-medium mb-1">Market Opportunities</div>
            <div className="text-gray-600">Ranks the universe using the same alpha-scoring engine.</div>
          </Link>
          <div className="bg-gray-950/60 border border-gray-800/60 rounded-lg p-3">
            <div className="text-gray-300 font-medium mb-1">Paper Trading</div>
            <div className="text-gray-600">Registry strategies become eligible for paper sessions.</div>
          </div>
          <div className="bg-gray-950/60 border border-gray-800/60 rounded-lg p-3">
            <div className="text-gray-300 font-medium mb-1">Autonomous OS</div>
            <div className="text-gray-600">Runs its own discovery pipeline on a schedule — this page is for ad-hoc runs and history.</div>
          </div>
        </div>
      </div>
    </div>
  )
}
