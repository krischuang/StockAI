'use client'

import { useCallback, useEffect, useState } from 'react'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

// ─── Types ────────────────────────────────────────────────────────────────────

interface CandidateEntry {
  id: string
  name: string
  universe: string
  status: string
  lifecycle_status: string | null
  has_warnings: boolean
  warning_reasons: string[]
  sharpe: number | null
  cagr: number | null
  max_drawdown: number | null
  ranking_score: number | null
  created_at: string
  updated_at: string | null
}

interface Strategy {
  id: string
  name: string
  type: string
  description: string
  status: string
  allocation_pct: number
  sharpe: number | null
  cagr: number | null
  max_drawdown: number | null
  total_trades: number | null
  win_rate: number | null
  created_at: string
  updated_at: string
  live_start_date: string | null
  paper_start_date: string | null
  paused_reason: string | null
  max_drawdown_pct_limit: number
  min_sharpe_limit: number
}

// ─── Constants ────────────────────────────────────────────────────────────────

const STAGES = [
  { key: 'research', label: 'Research', color: 'border-gray-700 bg-gray-900/50' },
  { key: 'backtesting', label: 'Backtesting', color: 'border-yellow-800/60 bg-yellow-950/20' },
  { key: 'paper', label: 'Paper', color: 'border-blue-800/60 bg-blue-950/20' },
  { key: 'approved', label: 'Approved', color: 'border-purple-800/60 bg-purple-950/20' },
  { key: 'live', label: 'Live', color: 'border-emerald-800/60 bg-emerald-950/20' },
  { key: 'paused', label: 'Paused', color: 'border-orange-800/60 bg-orange-950/20' },
  { key: 'retired', label: 'Retired', color: 'border-gray-800 bg-gray-900/30' },
]

const STATUS_BADGE: Record<string, string> = {
  research: 'bg-gray-800 text-gray-400',
  backtesting: 'bg-yellow-900/60 text-yellow-400',
  paper: 'bg-blue-900/60 text-blue-400',
  approved: 'bg-purple-900/60 text-purple-400',
  live: 'bg-emerald-900/60 text-emerald-400',
  paused: 'bg-orange-900/60 text-orange-400',
  retired: 'bg-gray-800 text-gray-600',
}

const NEXT_TRANSITIONS: Record<string, { to: string; label: string }[]> = {
  research: [{ to: 'backtesting', label: 'Send to Lab' }, { to: 'retired', label: 'Retire' }],
  backtesting: [{ to: 'paper', label: 'Promote to Paper' }, { to: 'research', label: 'Send Back' }, { to: 'retired', label: 'Retire' }],
  paper: [{ to: 'approved', label: 'Validate' }, { to: 'research', label: 'Send Back' }, { to: 'retired', label: 'Retire' }],
  approved: [{ to: 'live', label: 'Go Live' }, { to: 'retired', label: 'Retire' }],
  live: [{ to: 'paused', label: 'Pause' }, { to: 'retired', label: 'Retire' }],
  paused: [{ to: 'live', label: 'Reinstate' }, { to: 'retired', label: 'Retire' }],
  retired: [],
}

const TRANSITION_STYLES: Record<string, string> = {
  'Send to Lab': 'bg-yellow-900/40 text-yellow-400 hover:bg-yellow-900/60',
  'Promote to Paper': 'bg-blue-900/40 text-blue-400 hover:bg-blue-900/60',
  'Validate': 'bg-purple-900/40 text-purple-400 hover:bg-purple-900/60',
  'Go Live': 'bg-emerald-900/40 text-emerald-400 hover:bg-emerald-900/60',
  'Reinstate': 'bg-emerald-900/40 text-emerald-400 hover:bg-emerald-900/60',
  'Pause': 'bg-orange-900/40 text-orange-400 hover:bg-orange-900/60',
  'Send Back': 'bg-gray-800 text-gray-400 hover:bg-gray-700',
  'Retire': 'bg-red-950/40 text-red-500 hover:bg-red-950/60',
}

// ─── Helpers ──────────────────────────────────────────────────────────────────

const pct = (v: number | null | undefined) =>
  v == null ? '—' : `${v >= 0 ? '+' : ''}${(v * 100).toFixed(1)}%`

const fix2 = (v: number | null | undefined) =>
  v == null ? '—' : v.toFixed(2)

// ─── Autonomous candidate stages ────────────────────────────────────────────────
// A candidate carries two independent statuses on purpose: `status`
// (StrategyStatus — fine pipeline stage) and `lifecycle_status`
// (StrategyLifecycleState — coarse macro state, e.g. shadow/degraded/
// paused/retired). displayStage() picks one column to group the kanban by;
// both raw values still show on the card so nothing is hidden.

const CANDIDATE_STAGES = [
  { key: 'candidate',  label: 'Candidate',  color: 'border-gray-700 bg-gray-900/50' },
  { key: 'paper',      label: 'Paper',      color: 'border-blue-800/60 bg-blue-950/20' },
  { key: 'ibkr_paper', label: 'IBKR Paper', color: 'border-cyan-800/60 bg-cyan-950/20' },
  { key: 'shadow',     label: 'Shadow',     color: 'border-indigo-800/60 bg-indigo-950/20' },
  { key: 'live_ready', label: 'Live Ready', color: 'border-emerald-800/60 bg-emerald-950/20' },
  { key: 'degraded',   label: 'Degraded',   color: 'border-red-800/60 bg-red-950/20' },
  { key: 'paused',     label: 'Paused',     color: 'border-orange-800/60 bg-orange-950/20' },
  { key: 'retired',    label: 'Retired',    color: 'border-gray-800 bg-gray-900/30' },
]

const CANDIDATE_BADGE: Record<string, string> = {
  candidate: 'bg-gray-800 text-gray-400',
  paper: 'bg-blue-900/60 text-blue-400',
  ibkr_paper: 'bg-cyan-900/60 text-cyan-400',
  shadow: 'bg-indigo-900/60 text-indigo-400',
  live_ready: 'bg-emerald-900/60 text-emerald-400',
  degraded: 'bg-red-900/60 text-red-400',
  paused: 'bg-orange-900/60 text-orange-400',
  retired: 'bg-gray-800 text-gray-600',
}

function candidateDisplayStage(c: CandidateEntry): string {
  const lc = c.lifecycle_status
  if (lc === 'retired' || lc === 'archived') return 'retired'
  if (lc === 'degraded' || c.status === 'IB_PAPER_DEGRADED') return 'degraded'
  if (lc === 'paused' || c.status === 'IB_PAPER_PAUSED') return 'paused'
  if (c.status === 'LIVE_READY') return 'live_ready'
  if (lc === 'shadow') return 'shadow'
  if (c.status === 'IB_PAPER_ELIGIBLE' || c.status === 'IB_PAPER_ACTIVE') return 'ibkr_paper'
  if (c.status === 'PAPER_TRADING' || lc === 'paper') return 'paper'
  return 'candidate'
}

function CandidateCard({ c }: { c: CandidateEntry }) {
  const stage = candidateDisplayStage(c)
  return (
    <div className="bg-gray-900 border border-gray-800 rounded-xl p-3 space-y-2.5">
      <div>
        <div className="flex items-start justify-between gap-1 mb-0.5">
          <div className="font-medium text-white text-xs leading-tight min-w-0 break-words" title={c.name}>
            {c.name.length > 28 ? c.name.slice(0, 26) + '…' : c.name}
          </div>
          {c.has_warnings && <span className="text-yellow-400 text-xs shrink-0" title={c.warning_reasons.join('; ')}>⚠</span>}
        </div>
        <div className="text-gray-600 text-[10px]">{c.universe}</div>
      </div>

      <div className="flex flex-wrap gap-1">
        <span className={`px-1.5 py-0.5 rounded text-[10px] font-medium ${CANDIDATE_BADGE[stage]}`}>
          {c.status.replace(/_/g, ' ').toLowerCase()}
        </span>
        {c.lifecycle_status && (
          <span className="px-1.5 py-0.5 rounded text-[10px] font-medium bg-gray-800/80 text-gray-500">
            lifecycle: {c.lifecycle_status}
          </span>
        )}
      </div>

      <div className="bg-gray-800/40 rounded-lg px-2.5 py-2 space-y-1.5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-gray-500 text-[10px]">Sharpe</span>
          <span className={`font-mono font-semibold text-xs ${c.sharpe == null ? 'text-gray-600' : c.sharpe >= 1 ? 'text-emerald-400' : c.sharpe >= 0 ? 'text-yellow-400' : 'text-red-400'}`}>
            {fix2(c.sharpe)}
          </span>
        </div>
        <div className="flex items-center justify-between gap-2">
          <span className="text-gray-500 text-[10px]">CAGR</span>
          <span className={`font-mono font-semibold text-xs ${c.cagr == null ? 'text-gray-600' : c.cagr >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>
            {pct(c.cagr)}
          </span>
        </div>
        <div className="flex items-center justify-between gap-2">
          <span className="text-gray-500 text-[10px]">Max DD</span>
          <span className={`font-mono font-semibold text-xs ${c.max_drawdown == null ? 'text-gray-600' : c.max_drawdown <= -0.2 ? 'text-red-400' : 'text-yellow-400'}`}>
            {c.max_drawdown != null ? `${(c.max_drawdown * 100).toFixed(1)}%` : '—'}
          </span>
        </div>
      </div>
    </div>
  )
}

// ─── Strategy Card ────────────────────────────────────────────────────────────

function StrategyCard({
  s, onTransition,
}: {
  s: Strategy
  onTransition: (id: string, to: string, reason: string) => void
}) {
  const [reasonModal, setReasonModal] = useState<string | null>(null)
  const [reason, setReason] = useState('')
  const transitions = NEXT_TRANSITIONS[s.status] ?? []

  return (
    <div className="bg-gray-900 border border-gray-800 rounded-xl p-3 space-y-2.5">
      {/* Header — name on one line, status badge below */}
      <div>
        <div className="flex items-start justify-between gap-1 mb-0.5">
          <div
            className="font-medium text-white text-xs leading-tight min-w-0 break-words"
            title={s.name}
          >
            {s.name.length > 28 ? s.name.slice(0, 26) + '…' : s.name}
          </div>
          <span className={`px-1.5 py-0.5 rounded text-[10px] font-medium shrink-0 leading-tight ${STATUS_BADGE[s.status] ?? 'bg-gray-800 text-gray-400'}`}>
            {s.status}
          </span>
        </div>
        <div className="text-gray-600 text-[10px]">{s.type}</div>
      </div>

      {/* Metrics — vertical label/value rows, no fixed-width columns */}
      <div className="bg-gray-800/40 rounded-lg px-2.5 py-2 space-y-1.5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-gray-500 text-[10px]">Sharpe</span>
          <span className={`font-mono font-semibold text-xs ${s.sharpe == null ? 'text-gray-600' : s.sharpe >= 1 ? 'text-emerald-400' : s.sharpe >= 0 ? 'text-yellow-400' : 'text-red-400'}`}>
            {fix2(s.sharpe)}
          </span>
        </div>
        <div className="flex items-center justify-between gap-2">
          <span className="text-gray-500 text-[10px]">CAGR</span>
          <span className={`font-mono font-semibold text-xs ${s.cagr == null ? 'text-gray-600' : s.cagr >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>
            {pct(s.cagr)}
          </span>
        </div>
        <div className="flex items-center justify-between gap-2">
          <span className="text-gray-500 text-[10px]">Max DD</span>
          <span className={`font-mono font-semibold text-xs ${s.max_drawdown == null ? 'text-gray-600' : s.max_drawdown <= -0.2 ? 'text-red-400' : 'text-yellow-400'}`}>
            {s.max_drawdown != null ? `${(s.max_drawdown * 100).toFixed(1)}%` : '—'}
          </span>
        </div>
      </div>

      {/* Allocation (live / paused only) */}
      {(s.status === 'live' || s.status === 'paused') && (
        <div className="text-[10px] text-gray-500 leading-tight">
          Alloc: <span className="text-white font-mono">{(s.allocation_pct * 100).toFixed(1)}%</span>
          {s.paused_reason && (
            <span className="ml-1.5 text-orange-500">· {s.paused_reason}</span>
          )}
        </div>
      )}

      {/* Transition buttons */}
      {transitions.length > 0 && (
        <div className="flex flex-wrap gap-1">
          {transitions.map(t => (
            <button
              key={t.to}
              onClick={() => { setReasonModal(t.to); setReason('') }}
              className={`px-2 py-1 rounded text-[10px] font-medium leading-none transition-colors ${TRANSITION_STYLES[t.label] ?? 'bg-gray-800 text-gray-400'}`}
            >
              {t.label}
            </button>
          ))}
        </div>
      )}

      {/* Inline reason modal */}
      {reasonModal && (
        <div className="border border-gray-700 rounded-lg p-2.5 space-y-2">
          <div className="text-[10px] text-gray-400">
            Transition to <strong className="text-white">{reasonModal}</strong>
          </div>
          <input
            type="text"
            value={reason}
            onChange={e => setReason(e.target.value)}
            placeholder="Reason (optional)"
            className="w-full bg-gray-800 border border-gray-700 rounded px-2 py-1.5 text-xs text-white focus:outline-none focus:border-gray-500"
            onKeyDown={e => {
              if (e.key === 'Enter') { onTransition(s.id, reasonModal, reason); setReasonModal(null) }
              if (e.key === 'Escape') setReasonModal(null)
            }}
          />
          <div className="flex gap-1.5">
            <button
              onClick={() => { onTransition(s.id, reasonModal, reason); setReasonModal(null) }}
              className="px-2.5 py-1 bg-blue-600 text-white text-[10px] rounded hover:bg-blue-700"
            >
              Confirm
            </button>
            <button
              onClick={() => setReasonModal(null)}
              className="px-2.5 py-1 bg-gray-800 text-gray-400 text-[10px] rounded hover:bg-gray-700"
            >
              Cancel
            </button>
          </div>
        </div>
      )}
    </div>
  )
}

// ─── Main Page ────────────────────────────────────────────────────────────────

export default function RegistryPage() {
  const [strategies, setStrategies] = useState<Strategy[]>([])
  const [candidates, setCandidates] = useState<CandidateEntry[]>([])
  const [loading, setLoading] = useState(true)
  const [filterStatus, setFilterStatus] = useState<string>('all')
  const [viewMode, setViewMode] = useState<'autonomous' | 'pipeline' | 'table'>('autonomous')

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const [stratRes, candRes] = await Promise.all([
        fetch(`${API}/api/quant/strategies`),
        fetch(`${API}/api/quant/candidates/registry`),
      ])
      if (stratRes.ok) setStrategies((await stratRes.json()).strategies ?? [])
      if (candRes.ok) setCandidates((await candRes.json()).candidates ?? [])
    } catch { /* ignore */ } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { load() }, [load])

  const transition = useCallback(async (id: string, to: string, reason: string) => {
    const res = await fetch(`${API}/api/quant/strategies/${id}/transition`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ to_status: to, reason }),
    })
    if (res.ok) load()
  }, [load])

  const displayedStrategies = filterStatus === 'all'
    ? strategies
    : strategies.filter(s => s.status === filterStatus)

  const stratsByStage = Object.fromEntries(
    STAGES.map(st => [st.key, strategies.filter(s => s.status === st.key)])
  )

  return (
    <div className="p-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 mb-6">
        <div>
          <h1 className="text-2xl font-bold">Strategy Registry</h1>
          <p className="text-gray-500 text-sm mt-0.5">
            {viewMode === 'autonomous'
              ? 'Autonomous candidates — Candidate → Paper → IBKR Paper → Shadow → Live Ready → Degraded / Paused / Retired'
              : 'Manually promoted strategies — research to live deployment'}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <div className="flex bg-gray-900 border border-gray-800 rounded-lg p-0.5">
            <button
              onClick={() => setViewMode('autonomous')}
              className={`px-3 py-1.5 rounded text-xs transition-colors ${viewMode === 'autonomous' ? 'bg-blue-600 text-white' : 'text-gray-500 hover:text-white'}`}
            >
              Autonomous ({candidates.length})
            </button>
            <button
              onClick={() => setViewMode('pipeline')}
              className={`px-3 py-1.5 rounded text-xs transition-colors ${viewMode === 'pipeline' ? 'bg-blue-600 text-white' : 'text-gray-500 hover:text-white'}`}
            >
              Manual — Pipeline
            </button>
            <button
              onClick={() => setViewMode('table')}
              className={`px-3 py-1.5 rounded text-xs transition-colors ${viewMode === 'table' ? 'bg-blue-600 text-white' : 'text-gray-500 hover:text-white'}`}
            >
              Manual — Table
            </button>
          </div>
        </div>
      </div>

      {loading && (
        <div className="flex items-center gap-2 text-gray-600 py-16">
          <span className="animate-spin">⟳</span> Loading strategies…
        </div>
      )}

      {!loading && viewMode === 'autonomous' && (
        <div className="overflow-x-auto pb-2">
          <div className="grid gap-3" style={{ gridTemplateColumns: 'repeat(8, minmax(168px, 1fr))', minWidth: '1344px' }}>
            {CANDIDATE_STAGES.map(stage => {
              const inStage = candidates.filter(c => candidateDisplayStage(c) === stage.key)
              return (
                <div key={stage.key} className={`border rounded-xl p-3 ${stage.color}`}>
                  <div className="flex items-center justify-between mb-3">
                    <span className="text-xs font-medium text-gray-400 uppercase tracking-wide">{stage.label}</span>
                    <span className="bg-gray-800 text-gray-400 text-xs rounded-full px-1.5 py-0.5 font-mono">{inStage.length}</span>
                  </div>
                  <div className="space-y-2">
                    {inStage.map(c => <CandidateCard key={c.id} c={c} />)}
                    {inStage.length === 0 && <div className="text-gray-700 text-xs text-center py-4">Empty</div>}
                  </div>
                </div>
              )
            })}
          </div>
        </div>
      )}

      {!loading && viewMode === 'pipeline' && (
        <div className="overflow-x-auto pb-2">
        <div className="grid gap-3" style={{ gridTemplateColumns: 'repeat(7, minmax(168px, 1fr))', minWidth: '1176px' }}>
          {STAGES.map(stage => {
            const strats = stratsByStage[stage.key] ?? []
            return (
              <div key={stage.key} className={`border rounded-xl p-3 ${stage.color}`}>
                <div className="flex items-center justify-between mb-3">
                  <span className="text-xs font-medium text-gray-400 uppercase tracking-wide">
                    {stage.label}
                  </span>
                  <span className="bg-gray-800 text-gray-400 text-xs rounded-full px-1.5 py-0.5 font-mono">
                    {strats.length}
                  </span>
                </div>
                <div className="space-y-2">
                  {strats.map(s => (
                    <StrategyCard key={s.id} s={s} onTransition={transition} />
                  ))}
                  {strats.length === 0 && (
                    <div className="text-gray-700 text-xs text-center py-4">Empty</div>
                  )}
                </div>
              </div>
            )
          })}
        </div>
        </div>
      )}

      {!loading && viewMode === 'table' && (
        <>
          {/* Filter tabs */}
          <div className="flex flex-wrap gap-1.5 mb-4">
            <button
              onClick={() => setFilterStatus('all')}
              className={`px-3 py-1.5 rounded-lg text-xs transition-colors ${filterStatus === 'all' ? 'bg-blue-600 text-white' : 'bg-gray-900 border border-gray-800 text-gray-400 hover:border-gray-600'}`}
            >
              All ({strategies.length})
            </button>
            {STAGES.map(st => (
              <button key={st.key}
                onClick={() => setFilterStatus(st.key)}
                className={`px-3 py-1.5 rounded-lg text-xs transition-colors ${filterStatus === st.key ? 'bg-blue-600 text-white' : 'bg-gray-900 border border-gray-800 text-gray-400 hover:border-gray-600'}`}
              >
                {st.label} ({stratsByStage[st.key]?.length ?? 0})
              </button>
            ))}
          </div>

          <div className="bg-gray-900 border border-gray-800 rounded-xl overflow-hidden">
            <table className="w-full text-sm">
              <thead>
                <tr className="text-gray-500 text-xs border-b border-gray-800">
                  <th className="text-left py-3 px-4">Strategy</th>
                  <th className="text-left py-3 px-3">Status</th>
                  <th className="text-right py-3 px-3">Sharpe</th>
                  <th className="text-right py-3 px-3">CAGR</th>
                  <th className="text-right py-3 px-3">Max DD</th>
                  <th className="text-right py-3 px-3">Trades</th>
                  <th className="text-right py-3 px-3">Alloc</th>
                  <th className="text-right py-3 px-4">Actions</th>
                </tr>
              </thead>
              <tbody>
                {displayedStrategies.map(s => {
                  const transitions = NEXT_TRANSITIONS[s.status] ?? []
                  return (
                    <tr key={s.id} className="border-b border-gray-800/50 hover:bg-gray-800/20 transition-colors">
                      <td className="py-3 px-4">
                        <div className="font-medium text-white">{s.name}</div>
                        <div className="text-gray-600 text-xs">{s.type}</div>
                      </td>
                      <td className="py-3 px-3">
                        <span className={`px-2 py-0.5 rounded text-xs font-medium ${STATUS_BADGE[s.status] ?? ''}`}>
                          {s.status}
                        </span>
                      </td>
                      <td className={`py-3 px-3 text-right font-mono text-sm ${s.sharpe == null ? 'text-gray-600' : s.sharpe >= 1 ? 'text-emerald-400' : s.sharpe >= 0 ? 'text-yellow-400' : 'text-red-400'}`}>
                        {fix2(s.sharpe)}
                      </td>
                      <td className={`py-3 px-3 text-right font-mono text-sm ${s.cagr == null ? 'text-gray-600' : s.cagr >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>
                        {pct(s.cagr)}
                      </td>
                      <td className={`py-3 px-3 text-right font-mono text-sm ${s.max_drawdown == null ? 'text-gray-600' : s.max_drawdown <= -0.2 ? 'text-red-400' : 'text-yellow-400'}`}>
                        {s.max_drawdown != null ? `${(s.max_drawdown * 100).toFixed(1)}%` : '—'}
                      </td>
                      <td className="py-3 px-3 text-right font-mono text-sm text-gray-400">
                        {s.total_trades ?? '—'}
                      </td>
                      <td className="py-3 px-3 text-right font-mono text-sm text-gray-300">
                        {(s.allocation_pct * 100).toFixed(1)}%
                      </td>
                      <td className="py-3 px-4">
                        <div className="flex justify-end gap-1.5 flex-wrap">
                          {transitions.slice(0, 2).map(t => (
                            <button
                              key={t.to}
                              onClick={() => transition(s.id, t.to, t.label)}
                              className={`px-2 py-1 rounded text-xs transition-colors ${TRANSITION_STYLES[t.label] ?? 'bg-gray-800 text-gray-400'}`}
                            >
                              {t.label}
                            </button>
                          ))}
                        </div>
                      </td>
                    </tr>
                  )
                })}
                {displayedStrategies.length === 0 && (
                  <tr>
                    <td colSpan={8} className="py-12 text-center text-gray-600 text-sm">
                      No strategies in this stage
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  )
}
