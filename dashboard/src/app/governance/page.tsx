'use client'

import { useEffect, useState, useCallback } from 'react'
import { formatSydneyDate, formatSydneyDateTime } from '@/lib/datetime'
import { GroupTabs } from '@/components/GroupTabs'
import { PORTFOLIO_TABS } from '@/lib/navGroups'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

interface ApprovalItem {
  item_id: string
  action_type: string
  status: string
  payload: Record<string, unknown>
  requested_by: string
  requested_at: string
  reviewed_by: string
  reviewed_at: string
  review_notes: string
}

interface LifecycleRecord {
  strategy_id: string
  status: string
  days_in_state: number
  pipeline_score?: number
  updated_at: string
}

const STATUS_STYLE: Record<string, string> = {
  pending:  'bg-yellow-900 text-yellow-200 border border-yellow-600',
  approved: 'bg-emerald-900 text-emerald-200 border border-emerald-600',
  rejected: 'bg-red-900 text-red-300 border border-red-700',
  expired:  'bg-gray-800 text-gray-400 border border-gray-600',
  auto:     'bg-blue-900 text-blue-200 border border-blue-600',
}

const STATE_STYLE: Record<string, string> = {
  candidate:  'bg-gray-700 text-gray-200',
  validating: 'bg-blue-800 text-blue-200',
  paper:      'bg-purple-800 text-purple-200',
  shadow:     'bg-cyan-800 text-cyan-200',
  active:     'bg-emerald-800 text-emerald-200',
  watchlist:  'bg-yellow-800 text-yellow-200',
  degraded:   'bg-orange-800 text-orange-200',
  paused:     'bg-slate-700 text-slate-200',
  retired:    'bg-red-900 text-red-300',
  archived:   'bg-gray-800 text-gray-500',
}

const MODE_STYLE: Record<string, string> = {
  manual:           'bg-blue-800 text-blue-200',
  semi_autonomous:  'bg-yellow-800 text-yellow-200',
  fully_autonomous: 'bg-emerald-800 text-emerald-200',
}

export default function GovernancePage() {
  const [mode, setMode] = useState<string>('manual')
  const [pending, setPending] = useState<ApprovalItem[]>([])
  const [recent, setRecent] = useState<ApprovalItem[]>([])
  const [lifecycles, setLifecycles] = useState<LifecycleRecord[]>([])
  const [tab, setTab] = useState<'queue' | 'recent' | 'lifecycle'>('queue')
  const [loading, setLoading] = useState(true)
  const [reviewModal, setReviewModal] = useState<{ item: ApprovalItem; action: 'approve' | 'reject' } | null>(null)
  const [reviewNotes, setReviewNotes] = useState('')
  const [reviewBy, setReviewBy] = useState('operator')
  const [transitioning, setTransitioning] = useState<string | null>(null)

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const [modeRes, queueRes, recentRes, lcRes] = await Promise.all([
        fetch(`${API}/api/governance/mode`).then(r => r.json()),
        fetch(`${API}/api/governance/queue`).then(r => r.json()),
        fetch(`${API}/api/governance/queue/recent?limit=50`).then(r => r.json()),
        fetch(`${API}/api/governance/lifecycle`).then(r => r.json()),
      ])
      setMode(modeRes?.mode ?? 'manual')
      setPending(Array.isArray(queueRes) ? queueRes : [])
      setRecent(Array.isArray(recentRes) ? recentRes : [])
      setLifecycles(Array.isArray(lcRes) ? lcRes : [])
    } catch (e) {
      console.error(e)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { load() }, [load])

  async function changeMode(newMode: string) {
    await fetch(`${API}/api/governance/mode`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode: newMode, changed_by: 'operator' }),
    })
    setMode(newMode)
  }

  async function submitReview() {
    if (!reviewModal) return
    const endpoint = reviewModal.action === 'approve'
      ? `${API}/api/governance/queue/${reviewModal.item.item_id}/approve`
      : `${API}/api/governance/queue/${reviewModal.item.item_id}/reject`
    await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ reviewed_by: reviewBy, notes: reviewNotes }),
    })
    setReviewModal(null)
    setReviewNotes('')
    load()
  }

  async function evaluateAll() {
    setTransitioning('evaluating')
    await fetch(`${API}/api/governance/lifecycle/evaluate-all`, { method: 'POST' })
    setTransitioning(null)
    load()
  }

  if (loading) return <div className="p-8 text-gray-400 text-sm">Loading governance…</div>

  return (
    <div className="p-6 space-y-6 max-w-7xl">
      <GroupTabs tabs={PORTFOLIO_TABS} />
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-white">Governance & Approvals</h1>
          <p className="text-gray-400 text-sm mt-0.5">
            {pending.length} pending approval{pending.length !== 1 ? 's' : ''}
          </p>
        </div>
        <button
          onClick={load}
          className="text-xs px-3 py-1.5 bg-gray-700 hover:bg-gray-600 text-gray-200 rounded-lg"
        >
          Refresh
        </button>
      </div>

      {/* Mode selector */}
      <div className="bg-gray-800 rounded-xl p-5 border border-gray-700">
        <h2 className="text-sm font-semibold text-gray-300 mb-3">Governance Mode</h2>
        <div className="flex gap-3">
          {(['manual', 'semi_autonomous', 'fully_autonomous'] as const).map(m => (
            <button
              key={m}
              onClick={() => changeMode(m)}
              className={`px-4 py-2 rounded-lg text-sm font-medium transition-colors ${
                mode === m
                  ? MODE_STYLE[m]
                  : 'bg-gray-700 text-gray-400 hover:bg-gray-600'
              }`}
            >
              {m.replace(/_/g, ' ')}
            </button>
          ))}
        </div>
        <div className="mt-3 text-xs text-gray-500">
          {mode === 'manual' && 'Every action requires human approval.'}
          {mode === 'semi_autonomous' && 'Routine operations run automatically; major changes require approval.'}
          {mode === 'fully_autonomous' && 'All actions within risk limits execute without human approval.'}
        </div>
      </div>

      {/* Tabs */}
      <div className="flex gap-1 border-b border-gray-700">
        {[
          { id: 'queue', label: `Pending (${pending.length})` },
          { id: 'recent', label: 'Recent Actions' },
          { id: 'lifecycle', label: `Strategy Lifecycle (${lifecycles.length})` },
        ].map(t => (
          <button
            key={t.id}
            onClick={() => setTab(t.id as typeof tab)}
            className={`px-4 py-2 text-sm font-medium -mb-px border-b-2 transition-colors ${
              tab === t.id
                ? 'border-indigo-400 text-indigo-300'
                : 'border-transparent text-gray-500 hover:text-gray-300'
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {/* Pending queue */}
      {tab === 'queue' && (
        <div className="space-y-3">
          {pending.length === 0 ? (
            <div className="bg-gray-800 rounded-xl p-8 text-center border border-gray-700">
              <p className="text-gray-400">No pending approvals</p>
              <p className="text-gray-600 text-xs mt-1">All governance items are resolved</p>
            </div>
          ) : pending.map(item => (
            <div key={item.item_id} className="bg-gray-800 rounded-xl p-4 border border-yellow-700/50">
              <div className="flex items-start justify-between gap-4">
                <div className="flex-1">
                  <div className="flex items-center gap-2 mb-1">
                    <span className="text-white font-medium text-sm">
                      {item.action_type.replace(/_/g, ' ')}
                    </span>
                    <span className={`text-xs px-2 py-0.5 rounded-full ${STATUS_STYLE[item.status] ?? ''}`}>
                      {item.status}
                    </span>
                  </div>
                  <p className="text-gray-500 text-xs">
                    Requested by <span className="text-gray-300">{item.requested_by}</span>
                    {' · '}{formatSydneyDateTime(item.requested_at)}
                  </p>
                  {Object.keys(item.payload ?? {}).length > 0 && (
                    <details className="mt-2">
                      <summary className="text-gray-500 text-xs cursor-pointer hover:text-gray-300">
                        Payload
                      </summary>
                      <pre className="mt-1 text-xs text-gray-400 bg-gray-900 rounded p-2 overflow-auto max-h-32">
                        {JSON.stringify(item.payload, null, 2)}
                      </pre>
                    </details>
                  )}
                </div>
                <div className="flex gap-2 flex-shrink-0">
                  <button
                    onClick={() => setReviewModal({ item, action: 'approve' })}
                    className="px-3 py-1.5 bg-emerald-700 hover:bg-emerald-600 text-white text-xs rounded-lg font-medium"
                  >
                    Approve
                  </button>
                  <button
                    onClick={() => setReviewModal({ item, action: 'reject' })}
                    className="px-3 py-1.5 bg-red-800 hover:bg-red-700 text-white text-xs rounded-lg font-medium"
                  >
                    Reject
                  </button>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Recent actions */}
      {tab === 'recent' && (
        <div className="bg-gray-800 rounded-xl border border-gray-700 overflow-hidden">
          <table className="w-full text-xs">
            <thead className="border-b border-gray-700">
              <tr className="text-gray-500">
                <th className="text-left p-3 font-medium">Action</th>
                <th className="text-left p-3 font-medium">Status</th>
                <th className="text-left p-3 font-medium">Requested By</th>
                <th className="text-left p-3 font-medium">Requested At</th>
                <th className="text-left p-3 font-medium">Reviewed By</th>
                <th className="text-left p-3 font-medium">Notes</th>
              </tr>
            </thead>
            <tbody>
              {recent.map(item => (
                <tr key={item.item_id} className="border-b border-gray-700/50 hover:bg-gray-700/30">
                  <td className="p-3 text-gray-200 font-medium">
                    {item.action_type.replace(/_/g, ' ')}
                  </td>
                  <td className="p-3">
                    <span className={`px-2 py-0.5 rounded-full text-xs ${STATUS_STYLE[item.status] ?? ''}`}>
                      {item.status}
                    </span>
                  </td>
                  <td className="p-3 text-gray-400">{item.requested_by}</td>
                  <td className="p-3 text-gray-500">
                    {formatSydneyDateTime(item.requested_at)}
                  </td>
                  <td className="p-3 text-gray-400">{item.reviewed_by || '—'}</td>
                  <td className="p-3 text-gray-500 truncate max-w-xs">{item.review_notes || '—'}</td>
                </tr>
              ))}
              {recent.length === 0 && (
                <tr>
                  <td colSpan={6} className="p-8 text-center text-gray-500">
                    No governance actions yet
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      )}

      {/* Lifecycle */}
      {tab === 'lifecycle' && (
        <div className="space-y-4">
          <div className="flex justify-end">
            <button
              onClick={evaluateAll}
              disabled={transitioning === 'evaluating'}
              className="px-4 py-2 bg-indigo-700 hover:bg-indigo-600 disabled:opacity-50 text-white text-sm rounded-lg font-medium"
            >
              {transitioning === 'evaluating' ? 'Evaluating…' : 'Evaluate All Strategies'}
            </button>
          </div>

          <div className="bg-gray-800 rounded-xl border border-gray-700 overflow-hidden">
            <table className="w-full text-xs">
              <thead className="border-b border-gray-700">
                <tr className="text-gray-500">
                  <th className="text-left p-3 font-medium">Strategy ID</th>
                  <th className="text-left p-3 font-medium">State</th>
                  <th className="text-right p-3 font-medium">Days in State</th>
                  <th className="text-right p-3 font-medium">Pipeline Score</th>
                  <th className="text-left p-3 font-medium">Updated</th>
                </tr>
              </thead>
              <tbody>
                {lifecycles.map(lc => (
                  <tr key={lc.strategy_id} className="border-b border-gray-700/50 hover:bg-gray-700/30">
                    <td className="p-3 font-mono text-gray-300">{lc.strategy_id.slice(0, 16)}…</td>
                    <td className="p-3">
                      <span className={`px-2 py-0.5 rounded-full text-xs font-medium ${STATE_STYLE[lc.status] ?? 'bg-gray-700 text-gray-300'}`}>
                        {lc.status}
                      </span>
                    </td>
                    <td className="p-3 text-right text-gray-300">{lc.days_in_state}</td>
                    <td className="p-3 text-right text-gray-300">
                      {lc.pipeline_score != null ? lc.pipeline_score.toFixed(2) : '—'}
                    </td>
                    <td className="p-3 text-gray-500">
                      {lc.updated_at ? formatSydneyDate(lc.updated_at) : '—'}
                    </td>
                  </tr>
                ))}
                {lifecycles.length === 0 && (
                  <tr>
                    <td colSpan={5} className="p-8 text-center text-gray-500">
                      No strategy lifecycle records
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Review modal */}
      {reviewModal && (
        <div className="fixed inset-0 bg-black/70 flex items-center justify-center z-50">
          <div className="bg-gray-800 rounded-2xl p-6 w-full max-w-md border border-gray-600 shadow-2xl">
            <h3 className={`text-lg font-bold mb-1 ${reviewModal.action === 'approve' ? 'text-emerald-400' : 'text-red-400'}`}>
              {reviewModal.action === 'approve' ? 'Approve' : 'Reject'} Action
            </h3>
            <p className="text-gray-400 text-sm mb-4">
              {reviewModal.item.action_type.replace(/_/g, ' ')}
            </p>
            <div className="space-y-3">
              <div>
                <label className="text-gray-400 text-xs mb-1 block">Your name</label>
                <input
                  type="text"
                  value={reviewBy}
                  onChange={e => setReviewBy(e.target.value)}
                  className="w-full bg-gray-700 text-white text-sm rounded-lg px-3 py-2 border border-gray-600 focus:outline-none focus:border-indigo-500"
                  placeholder="operator"
                />
              </div>
              <div>
                <label className="text-gray-400 text-xs mb-1 block">Notes (optional)</label>
                <textarea
                  value={reviewNotes}
                  onChange={e => setReviewNotes(e.target.value)}
                  rows={3}
                  className="w-full bg-gray-700 text-white text-sm rounded-lg px-3 py-2 border border-gray-600 focus:outline-none focus:border-indigo-500 resize-none"
                  placeholder="Reason for decision…"
                />
              </div>
            </div>
            <div className="flex gap-3 mt-5">
              <button
                onClick={submitReview}
                className={`flex-1 py-2 rounded-lg text-sm font-medium text-white ${
                  reviewModal.action === 'approve'
                    ? 'bg-emerald-700 hover:bg-emerald-600'
                    : 'bg-red-700 hover:bg-red-600'
                }`}
              >
                {reviewModal.action === 'approve' ? 'Confirm Approve' : 'Confirm Reject'}
              </button>
              <button
                onClick={() => { setReviewModal(null); setReviewNotes('') }}
                className="flex-1 py-2 bg-gray-700 hover:bg-gray-600 text-gray-200 rounded-lg text-sm font-medium"
              >
                Cancel
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
