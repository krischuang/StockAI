'use client'

import Link from 'next/link'
import { Suspense, useCallback, useEffect, useState } from 'react'
import { useSearchParams } from 'next/navigation'
import { GroupTabs } from '@/components/GroupTabs'
import { RESEARCH_TABS } from '@/lib/navGroups'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

// ─── Types ────────────────────────────────────────────────────────────────────

interface Strategy {
  id: string
  name: string
  type: string
  description: string
  status: string
  sharpe: number | null
  cagr: number | null
  max_drawdown: number | null
  total_trades: number | null
  win_rate: number | null
  created_at: string
  updated_at: string
}

// ─── Constants ────────────────────────────────────────────────────────────────

const ALPHA_TYPES = [
  { id: 'momentum', label: 'Momentum', desc: 'Trend-following, cross-sectional or time-series' },
  { id: 'mean_reversion', label: 'Mean Reversion', desc: 'RSI, Bollinger Bands, pairs' },
  { id: 'multi_factor', label: 'Multi-Factor', desc: 'Composite of momentum, value, quality…' },
  { id: 'volatility', label: 'Volatility', desc: 'Vol surface, VRP, GARCH signals' },
  { id: 'volume', label: 'Volume Factor', desc: 'Order flow, VWAP, volume momentum' },
  { id: 'quality', label: 'Quality Factor', desc: 'ROE, earnings quality, profitability' },
  { id: 'custom', label: 'Custom', desc: 'Define your own strategy logic' },
]

const UNIVERSES = [
  { id: 'nasdaq100', label: 'NASDAQ 100' },
  { id: 'sp500_largecap', label: 'S&P 500' },
  { id: 'etfs', label: 'ETFs' },
  { id: 'crypto_top', label: 'Crypto' },
  { id: 'custom', label: 'Custom' },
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

// ─── Helpers ──────────────────────────────────────────────────────────────────

const fix2 = (v: number | null | undefined) => v == null ? '—' : v.toFixed(2)
const pct = (v: number | null | undefined) =>
  v == null ? '—' : `${v >= 0 ? '+' : ''}${(v * 100).toFixed(1)}%`

// ─── Main Page ────────────────────────────────────────────────────────────────

function ResearchLabPageInner() {
  const searchParams = useSearchParams()
  const [strategies, setStrategies] = useState<Strategy[]>([])
  const [loading, setLoading] = useState(true)
  const [showCreate, setShowCreate] = useState(false)
  const [creating, setCreating] = useState(false)
  const [createError, setCreateError] = useState<string | null>(null)

  // Form state
  const [form, setForm] = useState({
    name: '',
    type: 'momentum',
    universe: 'nasdaq100',
    description: '',
  })

  // Deep-link support: /research?new=1 opens the create-strategy form
  useEffect(() => {
    if (searchParams.get('new') === '1') setShowCreate(true)
  }, [searchParams])

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const res = await fetch(`${API}/api/quant/strategies`)
      if (res.ok) {
        const d = await res.json()
        setStrategies(
          (d.strategies ?? []).filter(
            (s: Strategy) => !['live', 'retired'].includes(s.status)
          )
        )
      }
    } catch { /* ignore */ } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { load() }, [load])

  const createStrategy = useCallback(async () => {
    if (!form.name.trim()) { setCreateError('Name is required'); return }
    setCreating(true)
    setCreateError(null)
    try {
      const res = await fetch(`${API}/api/quant/strategies`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: form.name.trim(),
          type: form.type,
          description: form.description,
          universe: [form.universe],
        }),
      })
      if (!res.ok) {
        const e = await res.json()
        throw new Error(e.detail ?? 'Failed to create')
      }
      setShowCreate(false)
      setForm({ name: '', type: 'momentum', universe: 'nasdaq100', description: '' })
      load()
    } catch (e) {
      setCreateError((e as Error).message)
    } finally {
      setCreating(false)
    }
  }, [form, load])

  const promote = useCallback(async (id: string, to: string) => {
    await fetch(`${API}/api/quant/strategies/${id}/transition`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ to_status: to, reason: 'Promoted from Research Lab' }),
    })
    load()
  }, [load])

  // Group by status
  const byStatus = {
    research: strategies.filter(s => s.status === 'research'),
    backtesting: strategies.filter(s => s.status === 'backtesting'),
    paper: strategies.filter(s => s.status === 'paper'),
    approved: strategies.filter(s => s.status === 'approved'),
  }

  return (
    <div className="p-6 max-w-6xl">
      <GroupTabs tabs={RESEARCH_TABS} />
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 mb-6">
        <div>
          <h1 className="text-2xl font-bold">Research Lab</h1>
          <p className="text-gray-500 text-sm mt-1">
            Define alpha ideas, validate with backtests, promote through the pipeline
          </p>
        </div>
        <button
          onClick={() => setShowCreate(!showCreate)}
          className="px-4 py-2 bg-blue-600 text-white rounded-xl text-sm font-medium hover:bg-blue-700 transition-colors"
        >
          + New Alpha Idea
        </button>
      </div>

      {/* Create form */}
      {showCreate && (
        <div className="bg-gray-900 border border-blue-800/50 rounded-xl p-5 mb-6">
          <h3 className="text-sm font-semibold text-white mb-4">Define New Alpha</h3>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div>
              <label className="block text-xs text-gray-500 mb-1.5">Strategy Name</label>
              <input
                type="text"
                value={form.name}
                onChange={e => setForm(p => ({ ...p, name: e.target.value }))}
                placeholder="e.g. Momentum Rotation"
                className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
              />
            </div>

            <div>
              <label className="block text-xs text-gray-500 mb-1.5">Alpha Type</label>
              <select
                value={form.type}
                onChange={e => setForm(p => ({ ...p, type: e.target.value }))}
                className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
              >
                {ALPHA_TYPES.map(t => (
                  <option key={t.id} value={t.id}>{t.label} — {t.desc}</option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs text-gray-500 mb-1.5">Target Universe</label>
              <div className="flex flex-wrap gap-1.5">
                {UNIVERSES.map(u => (
                  <button key={u.id}
                    onClick={() => setForm(p => ({ ...p, universe: u.id }))}
                    className={`px-3 py-1.5 rounded-lg text-xs transition-colors ${form.universe === u.id ? 'bg-blue-600 text-white' : 'bg-gray-800 text-gray-400 hover:bg-gray-700'}`}
                  >
                    {u.label}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <label className="block text-xs text-gray-500 mb-1.5">Description / Hypothesis</label>
              <textarea
                value={form.description}
                onChange={e => setForm(p => ({ ...p, description: e.target.value }))}
                placeholder="What is the alpha thesis? What market inefficiency does this exploit?"
                rows={2}
                className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500 resize-none"
              />
            </div>
          </div>

          {createError && (
            <div className="mt-3 text-sm text-red-400">{createError}</div>
          )}

          <div className="flex gap-2 mt-4">
            <button
              onClick={createStrategy}
              disabled={creating}
              className="px-4 py-2 bg-blue-600 text-white text-sm rounded-lg hover:bg-blue-700 disabled:opacity-50 transition-colors"
            >
              {creating ? 'Creating…' : 'Create Alpha'}
            </button>
            <button
              onClick={() => setShowCreate(false)}
              className="px-4 py-2 bg-gray-800 text-gray-400 text-sm rounded-lg hover:bg-gray-700 transition-colors"
            >
              Cancel
            </button>
          </div>
        </div>
      )}

      {loading && (
        <div className="flex items-center gap-2 text-gray-600 py-12">
          <span className="animate-spin">⟳</span> Loading…
        </div>
      )}

      {!loading && strategies.length === 0 && !showCreate && (
        <div className="flex flex-col items-center justify-center py-24 border border-dashed border-gray-800 rounded-xl text-gray-600">
          <div className="text-5xl mb-4">⚗</div>
          <div className="text-base mb-2">Research Lab is empty</div>
          <div className="text-sm mb-4">Create your first alpha idea to get started</div>
          <button
            onClick={() => setShowCreate(true)}
            className="px-4 py-2 bg-blue-600 text-white text-sm rounded-lg hover:bg-blue-700"
          >
            + New Alpha Idea
          </button>
        </div>
      )}

      {!loading && strategies.length > 0 && (
        <div className="space-y-6">
          {/* Workflow explanation */}
          <div className="flex items-center gap-2 text-xs text-gray-600 overflow-x-auto pb-2">
            {[
              { s: 'research', label: 'Idea Created' },
              { s: 'backtesting', label: 'Backtest Running' },
              { s: 'paper', label: 'Paper Trading' },
              { s: 'approved', label: 'Validated — Ready for Live' },
            ].map((step, i) => (
              <div key={step.s} className="flex items-center gap-2 shrink-0">
                {i > 0 && <span className="text-gray-700">→</span>}
                <div className="flex items-center gap-1.5">
                  <span className={`px-2 py-0.5 rounded text-xs font-medium ${STATUS_BADGE[step.s]}`}>
                    {step.label}
                  </span>
                  <span className="text-gray-700">({byStatus[step.s as keyof typeof byStatus]?.length ?? 0})</span>
                </div>
              </div>
            ))}
          </div>

          {/* Strategy table */}
          <div className="bg-gray-900 border border-gray-800 rounded-xl overflow-hidden">
            <div className="flex items-center justify-between px-4 py-3 border-b border-gray-800">
              <h3 className="text-sm font-medium text-gray-300">Active Research Pipeline</h3>
              <Link href="/registry" className="text-xs text-gray-600 hover:text-gray-400">
                Full Registry →
              </Link>
            </div>
            <table className="w-full text-sm">
              <thead>
                <tr className="text-gray-600 text-xs border-b border-gray-800">
                  <th className="text-left py-3 px-4">Alpha</th>
                  <th className="text-left py-3 px-3">Stage</th>
                  <th className="text-right py-3 px-3">Sharpe</th>
                  <th className="text-right py-3 px-3">CAGR</th>
                  <th className="text-right py-3 px-3">Max DD</th>
                  <th className="text-right py-3 px-3">Trades</th>
                  <th className="text-right py-3 px-4">Next Step</th>
                </tr>
              </thead>
              <tbody>
                {strategies.map(s => {
                  const nextMap: Record<string, { to: string; label: string }> = {
                    research: { to: 'backtesting', label: 'Send to Lab' },
                    backtesting: { to: 'paper', label: '→ Paper' },
                    paper: { to: 'approved', label: '→ Approve' },
                    approved: { to: 'live', label: '→ Go Live' },
                  }
                  const next = nextMap[s.status]

                  return (
                    <tr key={s.id} className="border-b border-gray-800/50 hover:bg-gray-800/20 transition-colors">
                      <td className="py-3 px-4">
                        <div className="font-medium text-white">{s.name}</div>
                        <div className="text-gray-600 text-xs">{s.type} · {s.description?.slice(0, 60) || 'No description'}</div>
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
                      <td className="py-3 px-3 text-right font-mono text-sm text-gray-500">
                        {s.total_trades ?? '—'}
                      </td>
                      <td className="py-3 px-4 text-right">
                        <div className="flex justify-end gap-1.5">
                          {next && (
                            <button
                              onClick={() => promote(s.id, next.to)}
                              className="px-2.5 py-1 bg-blue-900/40 text-blue-400 rounded text-xs hover:bg-blue-900/60 transition-colors"
                            >
                              {next.label}
                            </button>
                          )}
                          <Link href={`/backtest?strategy=${s.id}`}
                            className="px-2.5 py-1 bg-gray-800 text-gray-400 rounded text-xs hover:bg-gray-700 transition-colors">
                            Backtest
                          </Link>
                        </div>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>

          {/* Backtest tool link */}
          <div className="bg-gray-900/50 border border-gray-800 rounded-xl p-4 flex items-center justify-between">
            <div>
              <div className="text-sm font-medium text-white">Backtest Engine</div>
              <div className="text-xs text-gray-600 mt-0.5">
                Run historical simulations, walk-forward analysis, and Monte Carlo stress tests
              </div>
            </div>
            <Link href="/backtest"
              className="px-4 py-2 bg-gray-800 text-gray-300 text-sm rounded-lg hover:bg-gray-700 transition-colors shrink-0">
              Open Backtest →
            </Link>
          </div>
        </div>
      )}
    </div>
  )
}

export default function ResearchLabPage() {
  return (
    <Suspense fallback={<div className="p-6 text-gray-500">Loading…</div>}>
      <ResearchLabPageInner />
    </Suspense>
  )
}
