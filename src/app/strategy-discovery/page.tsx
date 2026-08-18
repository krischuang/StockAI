'use client'

import { useState, useEffect, useCallback } from 'react'
import { GroupTabs } from '@/components/GroupTabs'
import { RESEARCH_TABS } from '@/lib/navGroups'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

// ── Types ──────────────────────────────────────────────────────────────────────

interface Run {
  id: string
  status: string
  n_generated: number
  n_passed: number
  started_at: string
  completed_at: string | null
  error: string | null
}

interface FilterRuleResult {
  rule_name: string
  actual_value: number | null
  required_value: number
  margin_to_pass: number
  passed: boolean
  severity: 'low' | 'medium' | 'high' | 'critical'
  is_warning?: boolean
}

interface Candidate {
  id: string
  name: string
  universe: string
  template: string
  status: string
  filter_passed: number
  rejection_reasons: string[]
  pass_reasons: string[]
  filter_failure_reasons: FilterRuleResult[]
  ranking_score: number | null
  score_breakdown: Record<string, number> | null
  rank: number | null
  sharpe: number | null
  cagr: number | null
  max_drawdown: number | null
  profit_factor: number | null
  win_rate: number | null
  num_trades: number | null
  recent_3m_return: number | null
  n_stocks_tested: number
  passing_stocks: string[]
  equity_curve: { date: string; value: number }[]
  train_metrics: PeriodMetrics | null
  val_metrics: PeriodMetrics | null
  oos_metrics: PeriodMetrics | null
  factors: string[]
  rules: { entry: string[]; exit: string[]; risk: Record<string, number> }
  candidate_classification?: string
  filter_warnings?: string[] | string
  has_warnings?: number
}

interface RejectionSummary {
  failed_by_min_trades: number
  failed_by_max_drawdown: number
  failed_by_min_oos_sharpe: number
  failed_by_min_sharpe?: number        // legacy — pre-Phase 4.6 runs
  failed_by_min_profit_factor: number
  failed_by_oos_return: number
  failed_by_multi_stock: number
  failed_by_recent_3m: number
  failed_by_oos_sharpe_stability: number
  warning_counts?: Record<string, number>
  total_generated: number
  total_passed: number
  total_passed_clean?: number
  total_passed_with_warnings?: number
  total_failed: number
  avg_failed_rules_per_candidate: number
}

interface ClosestCandidate {
  candidate_id: string
  strategy_name: string
  universe: string
  score: number
  failed_rule_count: number
  primary_failure_reason: string | null
  margin_to_pass: number | null
  sharpe: number | null
  profit_factor: number | null
  trade_count: number | null
  max_drawdown: number | null
  oos_return: number | null
  oos_sharpe: number | null
  train_sharpe: number | null
}

interface ScenarioResult {
  scenario: string
  config_changes: Record<string, number>
  would_pass_count: number
  newly_passing_candidate_ids: string[]
  remaining_top_failure_reasons: { rule_name: string; count: number }[]
}

interface FilterDiagnostics {
  run_id: string
  rejection_summary: RejectionSummary
  closest_to_passing: ClosestCandidate[]
  relaxed_threshold_preview: Record<string, ScenarioResult>
  failure_reasons_by_candidate: {
    candidate_id: string
    name: string
    filter_failure_reasons: FilterRuleResult[]
  }[]
}

interface PeriodMetrics {
  period: string
  start: string
  end: string
  total_return: number
  cagr: number
  sharpe: number
  max_drawdown: number
  num_trades: number
  win_rate: number
  profit_factor: number
}

interface Stats {
  total: number
  passed: number
  failed: number
  avg_sharpe: number | null
  avg_cagr: number | null
  top_score: number | null
  run?: Run
}

// ── Utility components ─────────────────────────────────────────────────────────

function fmt(v: number | null | undefined, decimals = 2): string {
  if (v == null) return '—'
  return v.toFixed(decimals)
}
function fmtPct(v: number | null | undefined): string {
  if (v == null) return '—'
  return (v >= 0 ? '+' : '') + (v * 100).toFixed(1) + '%'
}
function fmtPF(v: number | null | undefined): string {
  if (v == null) return '—'
  if (v > 99.9) return '>99.9'
  return v.toFixed(2)
}

// ── Severity helpers ──────────────────────────────────────────────────────────

const SEVERITY_COLOR: Record<string, string> = {
  critical: 'text-red-400 bg-red-900/20',
  high:     'text-orange-400 bg-orange-900/20',
  medium:   'text-yellow-400 bg-yellow-900/20',
  low:      'text-emerald-400 bg-emerald-900/10',
}

const RULE_LABEL: Record<string, string> = {
  min_oos_sharpe:                        'OOS Sharpe',
  min_sharpe:                            'Min Sharpe (legacy)',
  max_drawdown:                          'Max Drawdown',
  min_profit_factor:                     'Min Profit Factor',
  min_trades:                            'Min Trades',
  oos_return:                            'OOS Return',
  min_stocks:                            'Min Stocks',
  recent_3m:                             'Recent 3M',
  oos_sharpe_stability:                  'OOS Sharpe Stability',
  min_full_period_sharpe_warning:        'Full-Period Sharpe (warn)',
  min_train_sharpe_warning:              'Train Sharpe (warn)',
  regime_sensitivity:                    'Regime Sensitivity (warn)',
  require_positive_full_period_sharpe:   'Require +ve Full-Period Sharpe',
  require_positive_train_sharpe:         'Require +ve Train Sharpe',
}

function PrimaryFailureBadge({ reason }: { reason: string | null | undefined }) {
  if (!reason) return <span className="text-gray-600 text-xs">—</span>
  return (
    <span className="text-xs px-1.5 py-0.5 rounded bg-red-900/30 text-red-400 font-mono">
      {RULE_LABEL[reason] ?? reason}
    </span>
  )
}

function StatusBadge({ status }: { status: string }) {
  const map: Record<string, string> = {
    GENERATED:               'bg-gray-700 text-gray-300',
    BACKTESTING:             'bg-blue-900/60 text-blue-300',
    FAILED_FILTER:           'bg-red-900/60 text-red-400',
    PASSED_BACKTEST:         'bg-emerald-900/60 text-emerald-300',
    PASSED_WITH_WARNINGS:    'bg-amber-900/60 text-amber-300',
    PAPER_TRADING_CANDIDATE: 'bg-purple-900/60 text-purple-300',
    PAPER_TRADING:           'bg-violet-900/60 text-violet-300',
    LIVE_READY:              'bg-yellow-900/60 text-yellow-300',
    running:                 'bg-blue-900/60 text-blue-300',
    completed:               'bg-emerald-900/60 text-emerald-300',
    failed:                  'bg-red-900/60 text-red-400',
    pending:                 'bg-gray-700 text-gray-400',
  }
  return (
    <span className={`px-2 py-0.5 rounded text-xs font-medium ${map[status] ?? 'bg-gray-700 text-gray-300'}`}>
      {status.replace(/_/g, ' ')}
    </span>
  )
}

function ScoreBar({ value, max = 1 }: { value: number | null; max?: number }) {
  if (value == null) return <span className="text-gray-500 text-xs">—</span>
  const pct = Math.min(100, (value / max) * 100)
  const color = pct >= 60 ? 'bg-emerald-500' : pct >= 35 ? 'bg-yellow-500' : 'bg-red-500'
  return (
    <div className="flex items-center gap-2">
      <div className="w-20 h-1.5 bg-gray-700 rounded-full overflow-hidden">
        <div className={`h-full rounded-full ${color}`} style={{ width: `${pct}%` }} />
      </div>
      <span className="text-xs text-gray-300 font-mono">{value.toFixed(3)}</span>
    </div>
  )
}

function MiniSparkline({ data, width = 120, height = 32 }: {
  data: { date: string; value: number }[]
  width?: number
  height?: number
}) {
  if (!data || data.length < 2) return <div className="text-gray-600 text-xs">no data</div>
  const vals = data.map(d => d.value)
  const min  = Math.min(...vals)
  const max  = Math.max(...vals)
  const range = max - min || 1
  const pts = vals
    .map((v, i) => `${(i / (vals.length - 1)) * width},${height - ((v - min) / range) * height}`)
    .join(' ')
  const isUp = vals[vals.length - 1] >= vals[0]
  return (
    <svg width={width} height={height} className="overflow-visible">
      <polyline points={pts} fill="none" stroke={isUp ? '#10b981' : '#ef4444'} strokeWidth="1.5" />
    </svg>
  )
}

function LargeEquityCurve({ data }: { data: { date: string; value: number }[] }) {
  if (!data || data.length < 2) return <div className="text-gray-500 text-sm">No equity data</div>
  const vals  = data.map(d => d.value)
  const min   = Math.min(...vals)
  const max   = Math.max(...vals)
  const range = max - min || 1
  const W     = 600
  const H     = 160
  const pts   = vals
    .map((v, i) => `${(i / (vals.length - 1)) * W},${H - ((v - min) / range) * H}`)
    .join(' ')
  const isUp = vals[vals.length - 1] >= vals[0]
  const totalRet = (vals[vals.length - 1] / vals[0] - 1) * 100
  return (
    <div>
      <div className="flex items-center gap-3 mb-2">
        <span className="text-xs text-gray-400">Equity curve</span>
        <span className={`text-sm font-mono font-bold ${totalRet >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>
          {totalRet >= 0 ? '+' : ''}{totalRet.toFixed(1)}%
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-40 overflow-visible">
        <defs>
          <linearGradient id="eq-grad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={isUp ? '#10b981' : '#ef4444'} stopOpacity="0.15" />
            <stop offset="100%" stopColor={isUp ? '#10b981' : '#ef4444'} stopOpacity="0" />
          </linearGradient>
        </defs>
        <polyline
          points={pts + ` ${W},${H} 0,${H}`}
          fill="url(#eq-grad)"
          stroke="none"
        />
        <polyline
          points={pts}
          fill="none"
          stroke={isUp ? '#10b981' : '#ef4444'}
          strokeWidth="1.5"
        />
      </svg>
    </div>
  )
}

function PeriodTable({ train, val, oos }: {
  train: PeriodMetrics | null
  val:   PeriodMetrics | null
  oos:   PeriodMetrics | null
}) {
  const rows = [
    { label: 'Period',       fn: (m: PeriodMetrics) => m.period.charAt(0).toUpperCase() + m.period.slice(1) },
    { label: 'Return',       fn: (m: PeriodMetrics) => fmtPct(m.total_return) },
    { label: 'CAGR',         fn: (m: PeriodMetrics) => fmtPct(m.cagr) },
    { label: 'Sharpe',       fn: (m: PeriodMetrics) => fmt(m.sharpe) },
    { label: 'Max DD',       fn: (m: PeriodMetrics) => fmtPct(m.max_drawdown) },
    { label: 'Trades',       fn: (m: PeriodMetrics) => String(m.num_trades) },
    { label: 'Win Rate',     fn: (m: PeriodMetrics) => fmtPct(m.win_rate) },
    { label: 'Profit Factor',fn: (m: PeriodMetrics) => fmtPF(m.profit_factor) },
  ]
  const periods = [train, val, oos].filter(Boolean) as PeriodMetrics[]
  if (!periods.length) return <div className="text-gray-500 text-xs">No period data</div>
  return (
    <div className="overflow-x-auto">
      <table className="text-xs w-full">
        <thead>
          <tr className="text-gray-500 border-b border-gray-800">
            <th className="text-left py-1 pr-4 font-medium">Metric</th>
            {periods.map(p => (
              <th key={p.period} className="text-right py-1 px-3 font-medium capitalize">
                {p.period === 'oos' ? 'OOS' : p.period.charAt(0).toUpperCase() + p.period.slice(1)}
                <div className="font-normal text-gray-600">{p.start.slice(0,4)}–{p.end.slice(0,4)}</div>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.slice(1).map(row => (
            <tr key={row.label} className="border-b border-gray-800/40">
              <td className="py-1 pr-4 text-gray-400">{row.label}</td>
              {periods.map(p => {
                const val = row.fn(p)
                const isNeg = val.startsWith('-')
                const isPos = val.startsWith('+')
                return (
                  <td key={p.period} className={`py-1 px-3 text-right font-mono ${
                    isNeg ? 'text-red-400' : isPos ? 'text-emerald-400' : 'text-gray-300'
                  }`}>
                    {val}
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

// ── Filter rule diagnostics table ─────────────────────────────────────────────

function FilterRulesTable({ rules }: { rules: FilterRuleResult[] }) {
  if (!rules || rules.length === 0) return null
  const hardRules = rules.filter(r => !r.is_warning)
  const warnRules = rules.filter(r => r.is_warning)
  const RuleRows = ({ rows }: { rows: FilterRuleResult[] }) => (
    <>
      {rows.map(r => {
        const isWarnFailed = r.is_warning && !r.passed
        return (
          <tr key={r.rule_name} className={`border-b border-gray-800/40 ${isWarnFailed ? 'bg-amber-950/20' : ''}`}>
            <td className="py-1 pr-3 font-medium">
              <span className={r.is_warning ? 'text-amber-300/80' : 'text-gray-300'}>
                {RULE_LABEL[r.rule_name] ?? r.rule_name}
              </span>
              {r.is_warning && (
                <span className="ml-1.5 text-xs px-1 py-0.5 rounded bg-amber-900/30 text-amber-400">warn</span>
              )}
            </td>
            <td className={`py-1 px-2 text-right font-mono ${
              r.passed ? 'text-gray-300' : r.is_warning ? 'text-amber-300' : 'text-red-300'
            }`}>
              {r.actual_value != null ? r.actual_value.toFixed(3) : '—'}
            </td>
            <td className="py-1 px-2 text-right font-mono text-gray-400">
              {r.required_value.toFixed(3)}
            </td>
            <td className={`py-1 px-2 text-right font-mono ${
              r.margin_to_pass >= 0 ? 'text-emerald-400' : r.is_warning ? 'text-amber-400' : 'text-red-400'
            }`}>
              {r.margin_to_pass >= 0 ? '+' : ''}{r.margin_to_pass.toFixed(3)}
            </td>
            <td className="py-1 px-2 text-right">
              {!r.passed && (
                <span className={`px-1.5 py-0.5 rounded text-xs ${
                  r.is_warning ? 'text-amber-400 bg-amber-900/20' : (SEVERITY_COLOR[r.severity] ?? 'text-gray-400')
                }`}>
                  {r.severity}
                </span>
              )}
            </td>
            <td className="py-1 pl-2 text-right">
              {r.passed
                ? <span className="text-emerald-400">✓</span>
                : r.is_warning
                ? <span className="text-amber-400">⚠</span>
                : <span className="text-red-400">✗</span>
              }
            </td>
          </tr>
        )
      })}
    </>
  )
  return (
    <div>
      <div className="text-xs text-gray-500 mb-2">Filter Rule Details</div>
      <table className="w-full text-xs">
        <thead>
          <tr className="text-gray-500 border-b border-gray-800">
            <th className="text-left py-1 pr-3 font-medium">Rule</th>
            <th className="text-right py-1 px-2 font-medium">Actual</th>
            <th className="text-right py-1 px-2 font-medium">Required</th>
            <th className="text-right py-1 px-2 font-medium">Gap</th>
            <th className="text-right py-1 px-2 font-medium">Severity</th>
            <th className="text-right py-1 pl-2 font-medium">Result</th>
          </tr>
        </thead>
        <tbody>
          <RuleRows rows={hardRules} />
          {warnRules.length > 0 && (
            <>
              <tr>
                <td colSpan={6} className="pt-2 pb-1 text-xs text-amber-500/70 font-medium">
                  — Soft warnings (never hard-fail) —
                </td>
              </tr>
              <RuleRows rows={warnRules} />
            </>
          )}
        </tbody>
      </table>
    </div>
  )
}

// ── Failure Breakdown panel ────────────────────────────────────────────────────

function FailureBreakdownPanel({ summary }: { summary: RejectionSummary }) {
  const rows = [
    { key: 'failed_by_min_oos_sharpe',       label: 'OOS Sharpe (primary gate)' },
    { key: 'failed_by_min_profit_factor',    label: 'Min Profit Factor' },
    { key: 'failed_by_min_trades',           label: 'Min Trades' },
    { key: 'failed_by_oos_return',           label: 'OOS Return' },
    { key: 'failed_by_oos_sharpe_stability', label: 'OOS Sharpe Stability' },
    { key: 'failed_by_max_drawdown',         label: 'Max Drawdown' },
    { key: 'failed_by_recent_3m',            label: 'Recent 3M' },
    { key: 'failed_by_multi_stock',          label: 'Multi-Stock' },
  ] as const

  const summaryMap = summary as unknown as Record<string, number>
  const maxCount = Math.max(...rows.map(r => summaryMap[r.key] ?? 0), 1)

  return (
    <div className="bg-gray-900 border border-gray-800 rounded-lg p-4">
      <div className="flex items-center justify-between mb-3">
        <div className="flex items-center gap-3">
          <div className="text-xs text-gray-400 font-medium uppercase tracking-wide">
            Failure Breakdown
          </div>
          {(summary.total_passed_with_warnings ?? 0) > 0 && (
            <span className="text-xs px-2 py-0.5 rounded bg-amber-900/30 text-amber-300 border border-amber-800/40">
              {summary.total_passed_with_warnings} passed with warnings
            </span>
          )}
          {(summary.total_passed_clean ?? 0) > 0 && (
            <span className="text-xs px-2 py-0.5 rounded bg-emerald-900/30 text-emerald-300 border border-emerald-800/40">
              {summary.total_passed_clean} clean passes
            </span>
          )}
        </div>
        <div className="text-xs text-gray-500">
          avg {summary.avg_failed_rules_per_candidate.toFixed(1)} rules failed / candidate
        </div>
      </div>
      <div className="space-y-2">
        {rows.map(({ key, label }) => {
          const count = summaryMap[key] ?? 0
          const pct   = Math.round((count / Math.max(summary.total_failed, 1)) * 100)
          const barW  = Math.round((count / maxCount) * 100)
          return (
            <div key={key} className="flex items-center gap-3">
              <div className="w-36 text-xs text-gray-400 shrink-0">{label}</div>
              <div className="flex-1 h-1.5 bg-gray-800 rounded-full overflow-hidden">
                <div
                  className="h-full bg-red-600/70 rounded-full"
                  style={{ width: `${barW}%` }}
                />
              </div>
              <div className="text-xs font-mono text-gray-300 w-8 text-right">{count}</div>
              <div className="text-xs text-gray-600 w-10 text-right">{pct}%</div>
            </div>
          )
        })}
      </div>
    </div>
  )
}

// ── Closest-to-passing section ─────────────────────────────────────────────────

function ClosestToPassingSection({ items }: { items: ClosestCandidate[] }) {
  if (!items || items.length === 0) return null
  return (
    <div className="mt-6">
      <div className="text-xs text-gray-500 uppercase tracking-widest mb-3">
        Closest-to-Passing Candidates (top {items.length})
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-xs">
          <thead>
            <tr className="text-gray-500 border-b border-gray-800">
              <th className="text-left py-1.5 pr-3 font-medium">Strategy</th>
              <th className="text-left py-1.5 px-2 font-medium">Universe</th>
              <th className="text-center py-1.5 px-2 font-medium">Failed Rules</th>
              <th className="text-left py-1.5 px-2 font-medium">Primary Failure</th>
              <th className="text-right py-1.5 px-2 font-medium">Gap</th>
              <th className="text-right py-1.5 px-2 font-medium">Sharpe</th>
              <th className="text-right py-1.5 px-2 font-medium">PF</th>
              <th className="text-right py-1.5 px-2 font-medium">OOS Ret</th>
              <th className="text-right py-1.5 pl-2 font-medium">Train→OOS Sharpe</th>
            </tr>
          </thead>
          <tbody>
            {items.map((item, i) => (
              <tr key={item.candidate_id} className="border-b border-gray-800/40 hover:bg-gray-900/50">
                <td className="py-1.5 pr-3">
                  <div className="text-gray-200 font-medium">{item.strategy_name}</div>
                  <div className="text-gray-600 font-mono">{item.candidate_id.slice(0, 8)}…</div>
                </td>
                <td className="py-1.5 px-2 text-gray-400">{item.universe}</td>
                <td className="py-1.5 px-2 text-center">
                  <span className={`px-1.5 py-0.5 rounded font-mono font-medium ${
                    item.failed_rule_count === 1 ? 'bg-yellow-900/40 text-yellow-300' :
                    item.failed_rule_count <= 2  ? 'bg-orange-900/40 text-orange-300' :
                    'bg-red-900/40 text-red-300'
                  }`}>
                    {item.failed_rule_count}
                  </span>
                </td>
                <td className="py-1.5 px-2">
                  <PrimaryFailureBadge reason={item.primary_failure_reason} />
                </td>
                <td className={`py-1.5 px-2 text-right font-mono ${
                  (item.margin_to_pass ?? 0) >= 0 ? 'text-emerald-400' : 'text-red-400'
                }`}>
                  {item.margin_to_pass != null
                    ? `${item.margin_to_pass >= 0 ? '+' : ''}${item.margin_to_pass.toFixed(3)}`
                    : '—'}
                </td>
                <td className="py-1.5 px-2 text-right font-mono text-gray-300">
                  {item.sharpe != null ? item.sharpe.toFixed(2) : '—'}
                </td>
                <td className="py-1.5 px-2 text-right font-mono text-gray-300">
                  {item.profit_factor != null ? item.profit_factor.toFixed(2) : '—'}
                </td>
                <td className={`py-1.5 px-2 text-right font-mono ${
                  (item.oos_return ?? 0) >= 0 ? 'text-emerald-400' : 'text-red-400'
                }`}>
                  {item.oos_return != null ? fmtPct(item.oos_return) : '—'}
                </td>
                <td className="py-1.5 pl-2 text-right font-mono text-gray-400">
                  {item.train_sharpe != null ? item.train_sharpe.toFixed(2) : '—'}
                  {' → '}
                  {item.oos_sharpe != null ? item.oos_sharpe.toFixed(2) : '—'}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

// ── Relaxed threshold preview section ─────────────────────────────────────────

const SCENARIO_DESCRIPTION: Record<string, string> = {
  A: 'Min OOS Sharpe → 0.7',
  B: 'OOS Stability ratio → 0.3',
  C: 'Min Profit Factor → 1.1',
  D: 'Min Trades → 20',
  E: 'Min OOS Sharpe → 0.7 + OOS Stability → 0.3 + Min PF → 1.1',
}

function RelaxedPreviewSection({
  preview,
  totalFailed,
}: {
  preview: Record<string, ScenarioResult>
  totalFailed: number
}) {
  const [expanded, setExpanded] = useState<string | null>(null)
  const scenarios = Object.values(preview)
  if (!scenarios.length) return null

  return (
    <div className="mt-6">
      <div className="flex items-center gap-3 mb-3">
        <div className="text-xs text-gray-500 uppercase tracking-widest">
          Relaxed Threshold Preview
        </div>
        <span className="text-xs text-gray-600 italic">
          (read-only — thresholds are not changed)
        </span>
      </div>
      <div className="grid grid-cols-5 gap-2 mb-4">
        {scenarios.map(s => {
          const pct = totalFailed > 0 ? Math.round((s.would_pass_count / totalFailed) * 100) : 0
          const isSelected = expanded === s.scenario
          return (
            <button
              key={s.scenario}
              onClick={() => setExpanded(isSelected ? null : s.scenario)}
              className={`p-3 rounded-lg border text-left transition ${
                isSelected
                  ? 'bg-blue-900/30 border-blue-700'
                  : 'bg-gray-900 border-gray-800 hover:border-gray-700'
              }`}
            >
              <div className="text-lg font-bold text-white font-mono">{s.would_pass_count}</div>
              <div className="text-xs text-gray-400 mt-0.5">newly pass</div>
              <div className="text-xs text-gray-600 mt-1">{pct}% of failed</div>
              <div className="mt-2 font-semibold text-blue-400 text-xs">Scenario {s.scenario}</div>
              <div className="text-xs text-gray-500 mt-0.5 leading-tight">
                {SCENARIO_DESCRIPTION[s.scenario]}
              </div>
            </button>
          )
        })}
      </div>

      {expanded && preview[expanded] && (
        <div className="bg-gray-900/50 border border-gray-800 rounded-lg p-4">
          <div className="flex items-center gap-2 mb-3">
            <span className="text-sm font-medium text-white">Scenario {expanded}</span>
            <span className="text-xs text-gray-500">— {SCENARIO_DESCRIPTION[expanded]}</span>
          </div>
          <div className="text-xs text-gray-400 mb-3">
            {preview[expanded].would_pass_count} candidates would newly pass
          </div>
          {preview[expanded].remaining_top_failure_reasons.length > 0 && (
            <div>
              <div className="text-xs text-gray-500 mb-2">Remaining top failure reasons:</div>
              <div className="space-y-1">
                {preview[expanded].remaining_top_failure_reasons.map(r => (
                  <div key={r.rule_name} className="flex items-center gap-2 text-xs">
                    <span className="text-gray-400 w-40">{RULE_LABEL[r.rule_name] ?? r.rule_name}</span>
                    <div className="flex-1 h-1 bg-gray-800 rounded-full overflow-hidden">
                      <div
                        className="h-full bg-orange-600/60 rounded-full"
                        style={{
                          width: `${Math.round(
                            (r.count / Math.max(...preview[expanded].remaining_top_failure_reasons.map(x => x.count), 1)) * 100
                          )}%`,
                        }}
                      />
                    </div>
                    <span className="text-gray-300 font-mono w-8 text-right">{r.count}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

// ── Candidate detail card (expandable row) ─────────────────────────────────────

function CandidateDetail({ c }: { c: Candidate }) {
  const isWarning  = c.candidate_classification === 'PASSED_WITH_WARNINGS'
  const warnList: string[] = Array.isArray(c.filter_warnings)
    ? c.filter_warnings as string[]
    : typeof c.filter_warnings === 'string' && c.filter_warnings
      ? (() => { try { return JSON.parse(c.filter_warnings as string) } catch { return [] } })()
      : []

  const hasRegimeSensitivity = (c.filter_failure_reasons ?? []).some(
    r => r.rule_name === 'regime_sensitivity' && !r.passed
  )

  return (
    <div className="bg-gray-900 border border-gray-800 rounded-lg p-4 space-y-4">

      {/* PASSED_WITH_WARNINGS alert */}
      {isWarning && (
        <div className="flex gap-3 p-3 bg-amber-950/40 border border-amber-800/50 rounded-lg">
          <div className="text-amber-400 text-lg leading-none pt-0.5">⚠</div>
          <div className="flex-1">
            <div className="text-xs font-semibold text-amber-300 mb-1">
              Passed with warnings — human review required before promotion
            </div>
            <div className="text-xs text-amber-400/80 mb-2">
              All hard filter rules passed, but soft warnings were triggered.
              This candidate will NOT be auto-promoted by the Autonomous OS.
            </div>
            {warnList.length > 0 && (
              <ul className="space-y-0.5">
                {warnList.map((w, i) => (
                  <li key={i} className="text-xs text-amber-300/70 flex gap-1.5">
                    <span className="shrink-0">•</span>{w}
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      )}

      {/* Regime sensitivity call-out */}
      {hasRegimeSensitivity && (
        <div className="flex gap-3 p-3 bg-orange-950/30 border border-orange-800/40 rounded-lg">
          <div className="text-orange-400 text-lg leading-none pt-0.5">⚑</div>
          <div>
            <div className="text-xs font-semibold text-orange-300 mb-0.5">Regime sensitivity detected</div>
            <div className="text-xs text-orange-400/70">
              OOS Sharpe is strong but train Sharpe is weak. This strategy may only work in
              the post-2024 market regime. Performance during 2020–2023 (COVID / bear market)
              was poor. Consider whether regime is likely to persist before promoting.
            </div>
          </div>
        </div>
      )}

      {/* Strategy definition */}
      <div className="grid grid-cols-2 gap-4">
        <div>
          <div className="text-xs text-gray-500 mb-1">Entry Rules</div>
          {(c.rules?.entry ?? []).map((r, i) => (
            <div key={i} className="font-mono text-xs text-emerald-400 bg-emerald-900/10 rounded px-2 py-0.5 mb-1">
              {r}
            </div>
          ))}
        </div>
        <div>
          <div className="text-xs text-gray-500 mb-1">Exit Rules</div>
          {(c.rules?.exit ?? []).map((r, i) => (
            <div key={i} className="font-mono text-xs text-orange-400 bg-orange-900/10 rounded px-2 py-0.5 mb-1">
              {r}
            </div>
          ))}
        </div>
      </div>

      {/* Risk params */}
      {c.rules?.risk && (
        <div className="flex gap-4 text-xs">
          <span className="text-gray-500">Stop Loss: <span className="text-white">{c.rules.risk.stopLossATR}×ATR</span></span>
          <span className="text-gray-500">Take Profit: <span className="text-white">{c.rules.risk.takeProfitATR}×ATR</span></span>
          <span className="text-gray-500">Max Hold: <span className="text-white">{c.rules.risk.maxHoldDays}d</span></span>
        </div>
      )}

      {/* Equity curve */}
      <LargeEquityCurve data={c.equity_curve ?? []} />

      {/* Period table */}
      <div>
        <div className="text-xs text-gray-500 mb-2">Performance by Period</div>
        <PeriodTable train={c.train_metrics} val={c.val_metrics} oos={c.oos_metrics} />
      </div>

      {/* Stocks */}
      <div>
        <div className="text-xs text-gray-500 mb-1">Stocks with trades ({c.n_stocks_tested})</div>
        <div className="flex flex-wrap gap-1">
          {(c.passing_stocks ?? []).map(s => (
            <span key={s} className="text-xs bg-gray-800 text-gray-300 px-2 py-0.5 rounded">{s}</span>
          ))}
        </div>
      </div>

      {/* Structured filter rule diagnostics */}
      {c.filter_failure_reasons?.length > 0 && (
        <FilterRulesTable rules={c.filter_failure_reasons} />
      )}

      {/* Legacy text reasons (shown only when no structured data) */}
      {(!c.filter_failure_reasons?.length) && (
        <div className="grid grid-cols-2 gap-3">
          {c.rejection_reasons?.length > 0 && (
            <div>
              <div className="text-xs text-red-500 mb-1">Rejection reasons</div>
              {c.rejection_reasons.map((r, i) => (
                <div key={i} className="text-xs text-red-400 bg-red-900/10 rounded px-2 py-0.5 mb-1">✗ {r}</div>
              ))}
            </div>
          )}
          {c.pass_reasons?.length > 0 && (
            <div>
              <div className="text-xs text-emerald-500 mb-1">Pass reasons</div>
              {c.pass_reasons.map((r, i) => (
                <div key={i} className="text-xs text-emerald-400 bg-emerald-900/10 rounded px-2 py-0.5 mb-1">✓ {r}</div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Paper Trading CTA */}
      {(c.status === 'PAPER_TRADING_CANDIDATE' || c.status === 'PAPER_TRADING') && (
        <div className="flex items-center gap-3 p-3 bg-purple-900/20 border border-purple-800/40 rounded-lg">
          <div className="flex-1">
            <div className="text-xs text-purple-300 font-medium">Ready for Paper Trading</div>
            <div className="text-xs text-gray-500 mt-0.5">Simulate this strategy forward without any broker connection</div>
          </div>
          <a
            href={`/paper-trading?candidate=${c.id}`}
            className="px-3 py-1.5 bg-purple-700 hover:bg-purple-600 text-white rounded text-xs font-medium whitespace-nowrap"
          >
            ▷ Start Paper Trading
          </a>
        </div>
      )}

      {/* Score breakdown */}
      {c.score_breakdown && (
        <div>
          <div className="text-xs text-gray-500 mb-2">Score breakdown (total: {fmt(c.ranking_score, 3)})</div>
          <div className="grid grid-cols-5 gap-2">
            {[
              { key: 'sharpe_score',    label: 'Sharpe',    w: '30%' },
              { key: 'return_score',    label: 'Return',    w: '25%' },
              { key: 'drawdown_score',  label: 'Drawdown',  w: '20%' },
              { key: 'stability_score', label: 'Stability', w: '15%' },
              { key: 'recent_score',    label: 'Recent',    w: '10%' },
            ].map(({ key, label, w }) => (
              <div key={key} className="text-center">
                <div className="text-gray-500 text-xs mb-1">{label} ({w})</div>
                <div className="font-mono text-xs text-gray-200">
                  {((c.score_breakdown as Record<string, number>)[key] ?? 0).toFixed(3)}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

// ── Config modal ───────────────────────────────────────────────────────────────

function RunModal({ onClose, onStart }: {
  onClose: () => void
  onStart: (cfg: Record<string, unknown>) => void
}) {
  const [nStrategies, setN] = useState(100)
  const [universes, setUniverses] = useState<string[]>(['NASDAQ20'])
  const [minOosSharpe, setMinOosSharpe] = useState(0.8)
  const [maxDD, setMaxDD] = useState(0.25)
  const [minTrades, setMinTrades] = useState(30)
  const [minPF, setMinPF] = useState(1.2)

  const allUniverses = ['NASDAQ20', 'FAANG', 'SP500_LARGE', 'ETF_DIVERSIFIED']

  const toggle = (u: string) =>
    setUniverses(prev => prev.includes(u) ? prev.filter(x => x !== u) : [...prev, u])

  return (
    <div className="fixed inset-0 bg-black/70 z-50 flex items-center justify-center" onClick={onClose}>
      <div
        className="bg-gray-900 border border-gray-700 rounded-xl p-6 w-[480px] space-y-5"
        onClick={e => e.stopPropagation()}
      >
        <div className="text-white font-semibold text-sm">Configure Discovery Run</div>

        <div>
          <label className="text-xs text-gray-400 block mb-1">Max strategies to generate</label>
          <input
            type="number" min={10} max={1000} value={nStrategies}
            onChange={e => setN(Number(e.target.value))}
            className="bg-gray-800 border border-gray-700 rounded px-3 py-1.5 text-sm text-white w-full"
          />
        </div>

        <div>
          <label className="text-xs text-gray-400 block mb-2">Universes to test</label>
          <div className="flex flex-wrap gap-2">
            {allUniverses.map(u => (
              <button
                key={u}
                onClick={() => toggle(u)}
                className={`px-3 py-1 rounded text-xs border ${
                  universes.includes(u)
                    ? 'bg-blue-600/20 border-blue-500 text-blue-300'
                    : 'bg-gray-800 border-gray-700 text-gray-400'
                }`}
              >
                {u}
              </button>
            ))}
          </div>
        </div>

        <div className="text-xs text-gray-500 font-medium uppercase tracking-wide">Filter Thresholds</div>
        <div className="grid grid-cols-2 gap-3">
          {[
            { label: 'Min OOS Sharpe',  val: minOosSharpe, set: setMinOosSharpe, step: 0.1 },
            { label: 'Max Drawdown',    val: maxDD,     set: setMaxDD,     step: 0.01 },
            { label: 'Min Trades',      val: minTrades, set: setMinTrades, step: 5 },
            { label: 'Min Profit Factor', val: minPF,   set: setMinPF,     step: 0.1 },
          ].map(({ label, val, set, step }) => (
            <div key={label}>
              <label className="text-xs text-gray-400 block mb-1">{label}</label>
              <input
                type="number" step={step} value={val}
                onChange={e => set(Number(e.target.value))}
                className="bg-gray-800 border border-gray-700 rounded px-3 py-1.5 text-xs text-white w-full"
              />
            </div>
          ))}
        </div>

        <div className="flex gap-3 pt-2">
          <button
            onClick={() => onStart({
              n_strategies: nStrategies,
              universes,
              filter_config: {
                min_oos_sharpe: minOosSharpe,
                max_drawdown: maxDD,
                min_trades: minTrades,
                min_profit_factor: minPF,
                min_oos_return: 0,
                min_stocks: 2,
                max_recent_3m_loss: -0.10,
              },
            })}
            className="flex-1 bg-blue-600 hover:bg-blue-700 text-white rounded-lg py-2 text-sm font-medium transition"
          >
            Start Discovery
          </button>
          <button
            onClick={onClose}
            className="px-4 py-2 text-sm text-gray-400 hover:text-white rounded-lg border border-gray-700 transition"
          >
            Cancel
          </button>
        </div>
      </div>
    </div>
  )
}

// ── Main page ──────────────────────────────────────────────────────────────────

type Tab = 'all' | 'passed' | 'failed' | 'top10' | 'closest'

export default function StrategyDiscoveryPage() {
  const [runs, setRuns]             = useState<Run[]>([])
  const [candidates, setCandidates] = useState<Candidate[]>([])
  const [stats, setStats]           = useState<Stats | null>(null)
  const [diagnostics, setDiagnostics] = useState<FilterDiagnostics | null>(null)
  const [activeRunId, setActiveRunId] = useState<string | null>(null)
  const [tab, setTab]               = useState<Tab>('all')
  const [expanded, setExpanded]     = useState<string | null>(null)
  const [showModal, setShowModal]   = useState(false)
  const [loading, setLoading]       = useState(false)
  const [polling, setPolling]       = useState(false)

  const fetchAll = useCallback(async (runId?: string) => {
    try {
      const [runsRes, statsRes] = await Promise.all([
        fetch(`${API}/api/strategy-discovery/runs`),
        fetch(`${API}/api/strategy-discovery/stats${runId ? `?run_id=${runId}` : ''}`),
      ])
      const runsData  = await runsRes.json()
      const statsData = await statsRes.json()
      setRuns(runsData)
      setStats(statsData)

      const latestRunId = runId ?? runsData[0]?.id
      if (!latestRunId) return

      setActiveRunId(latestRunId)
      const [cRes, diagRes] = await Promise.all([
        fetch(`${API}/api/strategy-discovery/candidates?run_id=${latestRunId}&limit=500`),
        fetch(`${API}/api/strategy-discovery/runs/${latestRunId}/filter-diagnostics`),
      ])
      setCandidates(await cRes.json())
      if (diagRes.ok) setDiagnostics(await diagRes.json())
    } catch {
      // silently ignore fetch errors
    }
  }, [])

  useEffect(() => { fetchAll() }, [fetchAll])

  // Poll while a run is in progress
  useEffect(() => {
    const latestRun = runs[0]
    if (!latestRun || !['running', 'pending'].includes(latestRun.status)) {
      setPolling(false)
      return
    }
    setPolling(true)
    const id = setInterval(() => fetchAll(latestRun.id), 4000)
    return () => clearInterval(id)
  }, [runs, fetchAll])

  const startRun = async (cfg: Record<string, unknown>) => {
    setShowModal(false)
    setLoading(true)
    try {
      const res  = await fetch(`${API}/api/strategy-discovery/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(cfg),
      })
      const data = await res.json()
      await fetchAll(data.run_id)
    } finally {
      setLoading(false)
    }
  }

  // Filter candidates by tab
  const filtered = candidates.filter(c => {
    if (tab === 'passed')  return c.filter_passed === 1
    if (tab === 'failed')  return c.filter_passed === 0
    if (tab === 'top10')   return c.filter_passed === 1 && c.rank != null && c.rank <= 10
    if (tab === 'closest') return c.filter_passed === 0
    return true
  }).sort((a, b) => {
    if (tab === 'top10' || tab === 'passed') {
      return (b.ranking_score ?? 0) - (a.ranking_score ?? 0)
    }
    return 0
  })

  const latestRun = runs[0]
  const isRunning = latestRun?.status === 'running' || latestRun?.status === 'pending'

  return (
    <div className="min-h-screen bg-gray-950 text-white p-6">
      <GroupTabs tabs={RESEARCH_TABS} />
      {showModal && <RunModal onClose={() => setShowModal(false)} onStart={startRun} />}

      {/* Header */}
      <div className="flex items-start justify-between mb-6">
        <div>
          <h1 className="text-xl font-bold text-white">Strategy Discovery</h1>
          <p className="text-gray-500 text-sm mt-0.5">
            Automated strategy generation, backtesting, filtering, and ranking
          </p>
        </div>
        <button
          onClick={() => setShowModal(true)}
          disabled={loading || isRunning}
          className="bg-blue-600 hover:bg-blue-700 disabled:opacity-50 text-white rounded-lg px-4 py-2 text-sm font-medium transition"
        >
          {isRunning ? '⟳ Running…' : '+ New Discovery Run'}
        </button>
      </div>

      {/* Stats row */}
      {stats && (
        <div className="grid grid-cols-6 gap-3 mb-6">
          {[
            { label: 'Total Generated', value: String(stats.total ?? 0) },
            { label: 'Passed Filter',   value: String(stats.passed ?? 0), color: 'text-emerald-400' },
            { label: 'Failed Filter',   value: String(stats.failed ?? 0), color: 'text-red-400' },
            { label: 'Avg Sharpe',      value: fmt(stats.avg_sharpe) },
            { label: 'Avg CAGR',        value: fmtPct(stats.avg_cagr) },
            { label: 'Top Score',       value: fmt(stats.top_score, 3) },
          ].map(({ label, value, color }) => (
            <div key={label} className="bg-gray-900 rounded-lg p-3 border border-gray-800">
              <div className="text-gray-500 text-xs">{label}</div>
              <div className={`text-lg font-bold font-mono mt-0.5 ${color ?? 'text-white'}`}>{value}</div>
            </div>
          ))}
        </div>
      )}

      {/* Run status */}
      {latestRun && (
        <div className={`mb-4 rounded-lg px-4 py-2 flex items-center gap-3 text-sm border ${
          isRunning
            ? 'bg-blue-900/20 border-blue-800 text-blue-300'
            : latestRun.status === 'completed'
            ? 'bg-emerald-900/20 border-emerald-800 text-emerald-300'
            : 'bg-red-900/20 border-red-800 text-red-300'
        }`}>
          <span className={isRunning ? 'animate-spin' : ''}>
            {isRunning ? '⟳' : latestRun.status === 'completed' ? '✓' : '✗'}
          </span>
          <span>
            Run {latestRun.id.slice(0, 8)}… —{' '}
            <StatusBadge status={latestRun.status} />
            {isRunning && ` — ${latestRun.n_generated} generated, ${latestRun.n_passed} passed`}
            {latestRun.status === 'completed' && ` — ${latestRun.n_generated} generated, ${latestRun.n_passed} passed`}
          </span>
          {polling && <span className="ml-auto text-xs text-gray-500">polling…</span>}
        </div>
      )}

      {/* Failure Breakdown panel — shown when we have diagnostics and there are failures */}
      {diagnostics && diagnostics.rejection_summary.total_failed > 0 && (
        <div className="mb-4">
          <FailureBreakdownPanel summary={diagnostics.rejection_summary} />
        </div>
      )}

      {/* Tabs */}
      <div className="flex gap-1 mb-4 bg-gray-900 rounded-lg p-1 w-fit border border-gray-800">
        {[
          { id: 'all',     label: `All (${candidates.length})` },
          {
            id: 'passed',
            label: (() => {
              const clean = candidates.filter(c => c.candidate_classification === 'PASSED_FILTER').length
              const warn  = candidates.filter(c => c.candidate_classification === 'PASSED_WITH_WARNINGS').length
              const total = candidates.filter(c => c.filter_passed).length
              if (warn > 0) return `Passed (${clean} clean + ${warn} ⚠)`
              return `Passed (${total})`
            })(),
          },
          { id: 'failed',  label: `Failed (${candidates.filter(c => !c.filter_passed).length})` },
          { id: 'top10',   label: 'Top 10' },
          { id: 'closest', label: `Closest to Passing` },
        ].map(({ id, label }) => (
          <button
            key={id}
            onClick={() => setTab(id as Tab)}
            className={`px-3 py-1.5 rounded text-xs font-medium transition ${
              tab === id
                ? 'bg-blue-600 text-white'
                : 'text-gray-400 hover:text-gray-200'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {/* Closest-to-passing tab content */}
      {tab === 'closest' && diagnostics && (
        <ClosestToPassingSection items={diagnostics.closest_to_passing} />
      )}

      {/* Candidate table — hidden on closest tab */}
      {tab !== 'closest' && (filtered.length === 0 ? (
        <div className="text-center py-16 text-gray-500">
          {candidates.length === 0
            ? 'No strategies yet — start a discovery run to generate candidates.'
            : 'No candidates match the current filter.'}
        </div>
      ) : (
        <div className="space-y-1">
          {/* Column headers */}
          <div className="grid grid-cols-[28px_2fr_100px_90px_70px_70px_70px_70px_70px_140px_110px_80px] gap-2 px-3 py-1 text-xs text-gray-500 font-medium border-b border-gray-800">
            <span>#</span>
            <span>Strategy</span>
            <span>Universe</span>
            <span>Status</span>
            <span className="text-right">Sharpe</span>
            <span className="text-right">CAGR</span>
            <span className="text-right">Max DD</span>
            <span className="text-right">Trades</span>
            <span className="text-right">3M</span>
            <span>Primary Failure</span>
            <span>Score</span>
            <span className="text-right">Curve</span>
          </div>

          {filtered.map((c, idx) => {
            const primaryFailure = c.filter_failure_reasons
              ? c.filter_failure_reasons.find(r => !r.passed)?.rule_name
              : undefined
            const isOpen = expanded === c.id
            return (
              <div key={c.id}>
                <div
                  onClick={() => setExpanded(isOpen ? null : c.id)}
                  className={`grid grid-cols-[28px_2fr_100px_90px_70px_70px_70px_70px_70px_140px_110px_80px] gap-2 px-3 py-2 rounded-lg cursor-pointer text-sm transition ${
                    isOpen
                      ? 'bg-gray-800 border border-gray-700'
                      : 'hover:bg-gray-900 border border-transparent'
                  }`}
                >
                  <span className="text-gray-600 text-xs self-center">{c.rank ?? idx + 1}</span>

                  <div className="self-center min-w-0">
                    <div className="text-white text-xs font-medium truncate">{c.name}</div>
                    <div className="text-gray-500 text-xs">{c.template}</div>
                  </div>

                  <span className="text-gray-400 text-xs self-center">{c.universe}</span>

                  <span className="self-center">
                    <StatusBadge status={c.status} />
                  </span>

                  <span className={`text-xs font-mono text-right self-center ${
                    (c.sharpe ?? 0) >= 1 ? 'text-emerald-400' : 'text-red-400'
                  }`}>
                    {fmt(c.sharpe)}
                  </span>

                  <span className={`text-xs font-mono text-right self-center ${
                    (c.cagr ?? 0) >= 0 ? 'text-emerald-400' : 'text-red-400'
                  }`}>
                    {fmtPct(c.cagr)}
                  </span>

                  <span className="text-xs font-mono text-right self-center text-red-400">
                    {fmtPct(c.max_drawdown)}
                  </span>

                  <span className="text-xs font-mono text-right self-center text-gray-300">
                    {c.num_trades ?? '—'}
                  </span>

                  <span className={`text-xs font-mono text-right self-center ${
                    (c.recent_3m_return ?? 0) >= 0 ? 'text-emerald-400' : 'text-red-400'
                  }`}>
                    {fmtPct(c.recent_3m_return)}
                  </span>

                  <div className="self-center">
                    <PrimaryFailureBadge reason={primaryFailure} />
                  </div>

                  <div className="self-center">
                    <ScoreBar value={c.ranking_score} />
                  </div>

                  <div className="self-center flex justify-end">
                    <MiniSparkline data={c.equity_curve ?? []} width={80} height={28} />
                  </div>
                </div>

                {isOpen && (
                  <div className="mx-2 mb-2">
                    <CandidateDetail c={c} />
                  </div>
                )}
              </div>
            )
          })}
        </div>
      ))}

      {/* Top-10 leaderboard (always visible below) */}
      {tab !== 'top10' && tab !== 'closest' && candidates.filter(c => c.filter_passed && c.rank != null && c.rank <= 10).length > 0 && (
        <div className="mt-8">
          <div className="text-xs text-gray-500 uppercase tracking-widest mb-3">Top 10 Ranked Strategies</div>
          <div className="grid grid-cols-2 gap-3">
            {candidates
              .filter(c => c.filter_passed && c.rank != null && c.rank <= 10)
              .sort((a, b) => (a.rank ?? 99) - (b.rank ?? 99))
              .map(c => (
                <div key={c.id} className="bg-gray-900 border border-gray-800 rounded-lg p-3">
                  <div className="flex items-start justify-between mb-2">
                    <div>
                      <div className="flex items-center gap-2">
                        <span className="text-blue-400 font-bold text-sm">#{c.rank}</span>
                        <span className="text-white text-xs font-medium">{c.name}</span>
                      </div>
                      <div className="text-gray-500 text-xs mt-0.5">{c.universe} · {c.template}</div>
                    </div>
                    <StatusBadge status={c.status} />
                  </div>
                  <div className="grid grid-cols-4 gap-2 text-xs mb-3">
                    <div>
                      <div className="text-gray-500">Sharpe</div>
                      <div className="text-emerald-400 font-mono">{fmt(c.sharpe)}</div>
                    </div>
                    <div>
                      <div className="text-gray-500">CAGR</div>
                      <div className="text-emerald-400 font-mono">{fmtPct(c.cagr)}</div>
                    </div>
                    <div>
                      <div className="text-gray-500">Max DD</div>
                      <div className="text-red-400 font-mono">{fmtPct(c.max_drawdown)}</div>
                    </div>
                    <div>
                      <div className="text-gray-500">Score</div>
                      <div className="text-blue-400 font-mono">{fmt(c.ranking_score, 3)}</div>
                    </div>
                  </div>
                  <MiniSparkline data={c.equity_curve ?? []} width={200} height={40} />
                </div>
              ))}
          </div>
        </div>
      )}

      {/* Relaxed threshold preview — always shown when diagnostics available */}
      {diagnostics && diagnostics.relaxed_threshold_preview && (
        <RelaxedPreviewSection
          preview={diagnostics.relaxed_threshold_preview}
          totalFailed={diagnostics.rejection_summary.total_failed}
        />
      )}
    </div>
  )
}
