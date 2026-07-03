'use client'

import Link from 'next/link'
import { useEffect, useState } from 'react'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

// ─── Types ────────────────────────────────────────────────────────────────────

interface Pipeline {
  research: number
  backtesting: number
  paper: number
  approved: number
  live: number
  paused: number
  retired: number
}

interface Transition {
  id: string
  strategy_id: string
  strategy_name: string | null
  from_status: string
  to_status: string
  reason: string | null
  transitioned_by: string
  transitioned_at: string
}

interface LiveStrategy {
  id: string
  name: string
  type: string
  allocation_pct: number
  sharpe_30d: number | null
  drawdown_pct: number
}

interface Overview {
  pipeline: Pipeline
  total_strategies: number
  live_allocation_pct: number
  recent_transitions: Transition[]
  live_strategies: LiveStrategy[]
}

// ─── Helpers ──────────────────────────────────────────────────────────────────

const STATUS_COLORS: Record<string, string> = {
  research: 'bg-gray-700 text-gray-300',
  backtesting: 'bg-yellow-900/60 text-yellow-400',
  paper: 'bg-blue-900/60 text-blue-400',
  approved: 'bg-purple-900/60 text-purple-400',
  live: 'bg-emerald-900/60 text-emerald-400',
  paused: 'bg-orange-900/60 text-orange-400',
  retired: 'bg-gray-800 text-gray-600',
}

const STATUS_LABELS: Record<string, string> = {
  research: 'Research',
  backtesting: 'Backtesting',
  paper: 'Paper',
  approved: 'Approved',
  live: 'Live',
  paused: 'Paused',
  retired: 'Retired',
}

function StatusBadge({ status }: { status: string }) {
  return (
    <span className={`px-2 py-0.5 rounded text-xs font-medium ${STATUS_COLORS[status] ?? 'bg-gray-700 text-gray-300'}`}>
      {STATUS_LABELS[status] ?? status}
    </span>
  )
}

function timeAgo(iso: string) {
  const diff = Date.now() - new Date(iso).getTime()
  const h = diff / 3600000
  if (h < 1) return `${Math.round(h * 60)}m ago`
  if (h < 24) return `${Math.round(h)}h ago`
  return `${Math.round(h / 24)}d ago`
}

// ─── Sub-components ───────────────────────────────────────────────────────────

function PipelineStage({
  label, count, href, accent,
}: {
  label: string; count: number; href: string; accent: string
}) {
  return (
    <Link href={href} className="group">
      <div className={`bg-gray-900 border rounded-xl p-5 hover:border-gray-600 transition-colors cursor-pointer ${accent}`}>
        <div className="text-3xl font-bold font-mono text-white mb-1">{count}</div>
        <div className="text-gray-400 text-sm">{label}</div>
      </div>
    </Link>
  )
}

function LiveStrategyRow({ s }: { s: LiveStrategy }) {
  const dd = s.drawdown_pct
  return (
    <tr className="border-b border-gray-800/50 hover:bg-gray-800/30 transition-colors">
      <td className="py-2.5 px-4">
        <div className="font-medium text-white text-sm">{s.name}</div>
        <div className="text-gray-600 text-xs">{s.type}</div>
      </td>
      <td className="py-2.5 px-3 text-right font-mono text-sm text-white">
        {(s.allocation_pct * 100).toFixed(1)}%
      </td>
      <td className={`py-2.5 px-3 text-right font-mono text-sm ${
        s.sharpe_30d == null ? 'text-gray-600'
        : s.sharpe_30d >= 1 ? 'text-emerald-400' : s.sharpe_30d >= 0 ? 'text-yellow-400' : 'text-red-400'
      }`}>
        {s.sharpe_30d != null ? s.sharpe_30d.toFixed(2) : '—'}
      </td>
      <td className={`py-2.5 px-4 text-right font-mono text-sm ${dd < -5 ? 'text-red-400' : dd < -2 ? 'text-yellow-400' : 'text-emerald-400'}`}>
        {dd.toFixed(1)}%
      </td>
    </tr>
  )
}

// ─── Main Page ────────────────────────────────────────────────────────────────

export default function ResearchDashboard() {
  const [data, setData] = useState<Overview | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    fetch(`${API}/api/quant/overview`)
      .then(r => r.ok ? r.json() : null)
      .then(d => { if (d) setData(d) })
      .catch(() => {})
      .finally(() => setLoading(false))
  }, [])

  const p = data?.pipeline

  return (
    <div className="p-6 max-w-6xl">
      {/* Header */}
      <div className="mb-8">
        <h1 className="text-2xl font-bold text-white">Research Dashboard</h1>
        <p className="text-gray-500 text-sm mt-1">
          Alpha lifecycle — Research → Validation → Paper → Live
        </p>
      </div>

      {loading && (
        <div className="flex items-center gap-2 text-gray-600 py-16">
          <span className="animate-spin">⟳</span> Loading…
        </div>
      )}

      {!loading && (
        <>
          {/* Pipeline overview */}
          <section className="mb-8">
            <h2 className="text-sm font-medium text-gray-400 uppercase tracking-wider mb-3">
              Alpha Pipeline
            </h2>
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
              <PipelineStage label="Research" count={p?.research ?? 0}
                href="/research" accent="border-gray-800" />
              <PipelineStage label="Backtesting" count={p?.backtesting ?? 0}
                href="/research" accent="border-yellow-900/40" />
              <PipelineStage label="Paper" count={p?.paper ?? 0}
                href="/paper" accent="border-blue-900/40" />
              <PipelineStage label="Approved" count={p?.approved ?? 0}
                href="/registry" accent="border-purple-900/40" />
              <PipelineStage label="Live" count={p?.live ?? 0}
                href="/registry" accent="border-emerald-900/40" />
              <PipelineStage label="Retired" count={p?.retired ?? 0}
                href="/registry" accent="border-gray-800" />
            </div>

            {/* Funnel arrow */}
            {data && data.total_strategies > 0 && (
              <div className="mt-3 flex items-center gap-1 text-gray-700 text-xs">
                <span>Total {data.total_strategies} strategies</span>
                <span className="mx-1">·</span>
                <span>{(data.live_allocation_pct * 100).toFixed(0)}% capital deployed</span>
              </div>
            )}
          </section>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-8">
            {/* Recent Promotions */}
            <section>
              <div className="flex items-center justify-between mb-3">
                <h2 className="text-sm font-medium text-gray-400 uppercase tracking-wider">
                  Recent Promotions
                </h2>
                <Link href="/registry" className="text-xs text-gray-600 hover:text-gray-400">
                  Registry →
                </Link>
              </div>
              <div className="bg-gray-900 border border-gray-800 rounded-xl divide-y divide-gray-800">
                {(!data?.recent_transitions?.length) ? (
                  <div className="px-4 py-6 text-gray-600 text-sm text-center">
                    No transitions yet — create your first strategy in{' '}
                    <Link href="/research" className="text-blue-500 hover:underline">Research Lab</Link>
                  </div>
                ) : (
                  data.recent_transitions.slice(0, 8).map(t => (
                    <div key={t.id} className="flex items-center gap-3 px-4 py-3">
                      <div className="flex-1 min-w-0">
                        <div className="text-sm text-white font-medium truncate">
                          {t.strategy_name ?? t.strategy_id.slice(0, 8)}
                        </div>
                        {t.reason && (
                          <div className="text-xs text-gray-600 truncate">{t.reason}</div>
                        )}
                      </div>
                      <div className="flex items-center gap-1.5 shrink-0">
                        <StatusBadge status={t.from_status} />
                        <span className="text-gray-600 text-xs">→</span>
                        <StatusBadge status={t.to_status} />
                      </div>
                      <div className="text-xs text-gray-700 w-12 text-right shrink-0">
                        {timeAgo(t.transitioned_at)}
                      </div>
                    </div>
                  ))
                )}
              </div>
            </section>

            {/* Live Strategy Monitor */}
            <section>
              <div className="flex items-center justify-between mb-3">
                <h2 className="text-sm font-medium text-gray-400 uppercase tracking-wider">
                  Live Strategies
                </h2>
                <Link href="/registry" className="text-xs text-gray-600 hover:text-gray-400">
                  Manage →
                </Link>
              </div>
              <div className="bg-gray-900 border border-gray-800 rounded-xl overflow-hidden">
                {(!data?.live_strategies?.length) ? (
                  <div className="px-4 py-6 text-gray-600 text-sm text-center">
                    No live strategies — promote an approved strategy to go live
                  </div>
                ) : (
                  <table className="w-full text-sm">
                    <thead>
                      <tr className="text-gray-600 text-xs border-b border-gray-800">
                        <th className="text-left py-2 px-4">Strategy</th>
                        <th className="text-right py-2 px-3">Alloc</th>
                        <th className="text-right py-2 px-3">Sharpe 30d</th>
                        <th className="text-right py-2 px-4">Drawdown</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.live_strategies.map(s => (
                        <LiveStrategyRow key={s.id} s={s} />
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            </section>
          </div>

          {/* Quick Actions */}
          <section>
            <h2 className="text-sm font-medium text-gray-400 uppercase tracking-wider mb-3">
              Quick Actions
            </h2>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
              {[
                { href: '/research', label: 'New Alpha Idea', desc: 'Create and backtest a strategy', color: 'hover:border-yellow-700' },
                { href: '/alpha', label: 'Alpha Rankings', desc: 'Run cross-sectional factor scoring', color: 'hover:border-blue-700' },
                { href: '/portfolio', label: 'Build Portfolio', desc: 'Construct optimal allocation', color: 'hover:border-purple-700' },
                { href: '/paper', label: 'Paper Trading', desc: 'Simulate live execution', color: 'hover:border-emerald-700' },
              ].map(a => (
                <Link key={a.href} href={a.href}
                  className={`bg-gray-900 border border-gray-800 rounded-xl p-4 ${a.color} transition-colors`}>
                  <div className="text-white text-sm font-medium mb-1">{a.label}</div>
                  <div className="text-gray-600 text-xs">{a.desc}</div>
                </Link>
              ))}
            </div>
          </section>
        </>
      )}
    </div>
  )
}
