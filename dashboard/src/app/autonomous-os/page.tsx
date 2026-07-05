'use client'

import { useState, useEffect, useCallback, useRef, Fragment } from 'react'
import { formatSydneyDateTime, formatSydneyDateTimeShort } from '@/lib/datetime'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

// ── Types ──────────────────────────────────────────────────────────────────────

interface JobStep {
  id: string
  step_name: string
  step_index: number
  status: 'pending' | 'running' | 'completed' | 'failed' | 'skipped'
  started_at: string | null
  completed_at: string | null
  result: Record<string, unknown> | null
  error: string | null
}

interface Job {
  id: string
  status: 'pending' | 'running' | 'completed' | 'failed' | 'partial' | 'timeout' | 'stale'
  current_step: string | null
  completed_steps: number
  total_steps: number
  started_at: string
  completed_at: string | null
  error: string | null
  config: Record<string, unknown> | null
  dry_run?: number
  last_heartbeat?: string | null
  steps?: JobStep[]
}

interface Report {
  id: string
  job_id: string | null
  report_date: string
  generated_at: string
  candidates_tested: number
  candidates_promoted: number
  paper_sessions_updated: number
  degraded_strategies: number
  scanner_symbols_found: number
  recommendations_created: number
  dry_run?: number
  runtime_seconds?: number | null
  status?: string
  summary: Record<string, unknown> | null
  error_log: string[]
  gate_failure_breakdown?: GateFailureEntry[] | null
  gate_failure_summary?: GateFailureCategory[] | null
}

interface GateFailureCheck {
  metric: string
  label: string
  value: unknown
  threshold: unknown
  comparator: string
  reason: string
  suggested_action: string
}

interface GateFailureEntry {
  strategy_name: string
  strategy_id: string
  stage: string
  reason: string
  checks: GateFailureCheck[]
  suggested_action: string
}

interface GateFailureCategory {
  category: string
  count: number
}

interface Recommendation {
  id: string
  job_id: string | null
  created_at: string
  recommendation_type: string
  candidate_id: string | null
  session_id: string | null
  title: string
  reason: string
  data: Record<string, unknown> | null
  status: 'pending' | 'approved' | 'rejected' | 'auto_executed'
  reviewed_at: string | null
  reviewed_by: string | null
  suspicion_score: number | null
  auto_executed: number
  dry_run?: number
  candidate?: {
    id: string; name: string; status: string
    sharpe: number | null; ranking_score: number | null
  } | null
  session?: {
    id: string; status: string; total_return: number | null
    sharpe: number | null; degradation: string | null
  } | null
}

interface IbkrGatewayHealth {
  snapshot_at: string
  transport: string
  reachable: boolean
  authenticated: boolean
  reconnect_attempts: number | null
  order_submission_available: boolean
  error: string
}

interface PipelineStatus {
  is_running: boolean
  running_job_id: string | null
  latest_job: Job | null
  latest_report: Report | null
  ibkr_gateway: IbkrGatewayHealth | null
  pending_recommendations_count: number
  cycle_status_summary: string
}

interface ScheduleConfig {
  enabled: boolean
  schedule_time: string
  allow_weekends: boolean
  dry_run_default: boolean
  max_runtime_minutes: number
  next_run_at: string | null
  last_scheduled_run_at: string | null
  last_skipped_at: string | null
  last_skip_reason: string | null
}

interface ThresholdConfig {
  current_thresholds: Record<string, number>
  default_thresholds: Record<string, number>
  pipeline_steps?: string[]
}

interface ThresholdHistoryEntry {
  changed_at: string
  changed_by: string
  reason: string
  old_thresholds: Record<string, number>
  new_thresholds: Record<string, number>
}

interface CandidateTimelineEvent {
  event_type: string
  reason: string | null
  from_status: string | null
  to_status: string | null
  created_at: string
  dry_run: number | null
  metadata: Record<string, unknown> | null
}

// Phase 4.9 — profitability validation (after-cost + walk-forward + overfitting gate)
interface ProfitabilityValidation {
  id: string
  strategy_id: string
  trading_date: string
  source_data_type: 'IBKR_PAPER' | 'SHADOW' | 'INTERNAL_PAPER' | 'NONE' | string
  passed: number
  fail_reasons: string[]
  gross_metrics: Record<string, unknown>
  after_cost_metrics: Record<string, unknown>
  walk_forward_metrics: Record<string, unknown>
  overfitting_metrics: Record<string, unknown>
  created_at: string
}

// ── Formatting helpers ─────────────────────────────────────────────────────────

function fmt(v: number | null | undefined, d = 2): string {
  if (v == null) return '—'
  return v.toFixed(d)
}
function fmtPct(v: number | null | undefined): string {
  if (v == null) return '—'
  return (v >= 0 ? '+' : '') + (v * 100).toFixed(1) + '%'
}
function fmtTime(s: string | null | undefined): string {
  if (!s) return '—'
  try { return formatSydneyDateTime(s) } catch { return s }
}
function fmtTimeShort(s: string | null | undefined): string {
  if (!s) return '—'
  try {
    return formatSydneyDateTimeShort(s)
  } catch { return s }
}
function elapsed(start: string | null, end: string | null): string {
  if (!start) return '—'
  const s = new Date(start).getTime()
  const e = end ? new Date(end).getTime() : Date.now()
  const secs = Math.round((e - s) / 1000)
  if (secs < 60) return `${secs}s`
  if (secs < 3600) return `${Math.floor(secs / 60)}m ${secs % 60}s`
  return `${Math.floor(secs / 3600)}h ${Math.floor((secs % 3600) / 60)}m`
}
function summaryNum(summary: Record<string, unknown> | null | undefined, key: string): number {
  const v = summary?.[key]
  return typeof v === 'number' ? v : 0
}
function secondsAgo(ts: string | null | undefined): string {
  if (!ts) return '—'
  const secs = Math.round((Date.now() - new Date(ts).getTime()) / 1000)
  if (secs < 60) return `${secs}s ago`
  return `${Math.floor(secs / 60)}m ${secs % 60}s ago`
}

// ── Badge components ───────────────────────────────────────────────────────────

function StatusBadge({ status }: { status: string }) {
  const map: Record<string, string> = {
    pending:       'bg-gray-700 text-gray-300',
    running:       'bg-blue-900/70 text-blue-300 animate-pulse',
    completed:     'bg-emerald-900/60 text-emerald-300',
    partial:       'bg-yellow-900/60 text-yellow-300',
    failed:        'bg-red-900/60 text-red-400',
    skipped:       'bg-gray-700/60 text-gray-500',
    timeout:       'bg-red-900/80 text-red-300',
    stale:         'bg-orange-900/60 text-orange-300',
    auto_executed: 'bg-violet-900/60 text-violet-300',
    approved:      'bg-emerald-900/60 text-emerald-300',
    rejected:      'bg-red-900/60 text-red-400',
  }
  return (
    <span className={`text-xs px-2 py-0.5 rounded font-mono ${map[status] ?? 'bg-gray-800 text-gray-400'}`}>
      {status}
    </span>
  )
}

function SuspicionBadge({ score }: { score: number | null }) {
  if (score == null) return <span className="text-gray-600 text-xs">—</span>
  const cls = score > 60 ? 'text-red-400' : score > 35 ? 'text-yellow-400' : 'text-emerald-400'
  return <span className={`text-xs font-mono ${cls}`}>{score.toFixed(0)}/100</span>
}

function DryRunBadge() {
  return (
    <span className="text-xs px-1.5 py-0.5 rounded bg-yellow-900/40 text-yellow-400 font-mono border border-yellow-800/40">
      dry-run
    </span>
  )
}

function RecommendationCard({
  rec, onReview, onOpenTimeline,
}: {
  rec: Recommendation
  onReview: (recId: string, action: 'approve' | 'reject') => void
  onOpenTimeline: (candidate: { id: string; name: string }) => void
}) {
  return (
    <div className="bg-gray-900 border border-gray-800/60 rounded p-3">
      <div className="flex items-start justify-between gap-3">
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2 mb-1 flex-wrap">
            <StatusBadge status={rec.status} />
            {rec.dry_run === 1 && <DryRunBadge />}
            <span className="text-gray-500 text-xs">{rec.recommendation_type.replace(/_/g, ' ')}</span>
            <SuspicionBadge score={rec.suspicion_score} />
          </div>
          <div className="text-gray-200 text-sm font-medium">{rec.title}</div>
          <div className="text-gray-500 text-xs mt-0.5 leading-relaxed">{rec.reason}</div>
          {rec.candidate && (
            <div className="mt-1.5 flex items-center gap-2 text-xs text-gray-600">
              <span>
                Candidate: <span className="text-gray-400">{rec.candidate.name}</span>
                {rec.candidate.sharpe != null && ` · Sharpe ${rec.candidate.sharpe.toFixed(2)}`}
              </span>
              <button
                onClick={() => onOpenTimeline({ id: rec.candidate!.id, name: rec.candidate!.name })}
                className="text-blue-500 hover:text-blue-400 underline text-xs"
              >
                Timeline
              </button>
            </div>
          )}
          {rec.session && (
            <div className="mt-0.5 text-xs text-gray-600">
              Session: <span className="text-gray-400">{rec.session.id.slice(0, 8)}</span>
              {' '}· <span className={
                rec.session.degradation === 'DEGRADED' ? 'text-red-400'
                  : rec.session.degradation === 'WATCH' ? 'text-yellow-400'
                  : 'text-gray-400'
              }>{rec.session.degradation}</span>
              {rec.session.total_return != null && ` · Return ${fmtPct(rec.session.total_return)}`}
            </div>
          )}
          <div className="text-gray-700 text-xs mt-1">{fmtTime(rec.created_at)}</div>
        </div>
        <div className="flex flex-col gap-1 items-end shrink-0">
          {rec.status === 'pending' && (
            <div className="flex gap-1">
              <button
                onClick={() => onReview(rec.id, 'approve')}
                className="text-xs px-2 py-1 rounded bg-emerald-900/40 text-emerald-400 hover:bg-emerald-900/60 transition-colors"
              >
                Approve
              </button>
              <button
                onClick={() => onReview(rec.id, 'reject')}
                className="text-xs px-2 py-1 rounded bg-red-900/40 text-red-400 hover:bg-red-900/60 transition-colors"
              >
                Reject
              </button>
            </div>
          )}
          {rec.reviewed_at && (
            <div className="text-gray-600 text-xs text-right">
              by {rec.reviewed_by}<br />{fmtTime(rec.reviewed_at)}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

function StepIcon({ status }: { status: string }) {
  if (status === 'completed') return <span className="text-emerald-400">✓</span>
  if (status === 'running')   return <span className="text-blue-400 animate-spin inline-block">◌</span>
  if (status === 'failed')    return <span className="text-red-400">✗</span>
  if (status === 'skipped')   return <span className="text-gray-600">—</span>
  return <span className="text-gray-700">○</span>
}

// ── Stat card ──────────────────────────────────────────────────────────────────

function StatCard({ label, value, sub, color = 'text-white' }: {
  label: string; value: string | number; sub?: string; color?: string
}) {
  return (
    <div className="bg-gray-900 border border-gray-800/60 rounded p-3">
      <div className="text-gray-500 text-xs mb-1">{label}</div>
      <div className={`text-xl font-mono font-bold ${color}`}>{value}</div>
      {sub && <div className="text-gray-600 text-xs mt-0.5">{sub}</div>}
    </div>
  )
}

// ── Section header ─────────────────────────────────────────────────────────────

function SectionHeader({ title, badge }: { title: string; badge?: string | number }) {
  return (
    <div className="flex items-center gap-2 mb-3">
      <h2 className="text-xs font-medium text-gray-400 uppercase tracking-widest">{title}</h2>
      {badge != null && (
        <span className="text-xs bg-gray-800 text-gray-400 px-1.5 py-0.5 rounded font-mono">{badge}</span>
      )}
    </div>
  )
}

// ── Stale/timeout warning banner ───────────────────────────────────────────────

function StaleWarningBanner({ jobs }: { jobs: Job[] }) {
  const bad = jobs.filter(j => j.status === 'timeout' || j.status === 'stale')
  if (bad.length === 0) return null
  return (
    <div className="mb-4 p-3 bg-red-900/30 border border-red-700/50 rounded flex items-start gap-2">
      <span className="text-red-400 text-sm shrink-0">⚠</span>
      <div className="text-red-300 text-xs space-y-0.5">
        {bad.map(j => (
          <div key={j.id}>
            Job <span className="font-mono">{j.id.slice(0, 8)}</span> {j.status === 'timeout' ? 'timed out' : 'went stale'}. Pipeline may need attention.
          </div>
        ))}
      </div>
    </div>
  )
}

function LiveReadyWarningBanner() {
  return (
    <div className="mb-4 p-3 bg-yellow-900/20 border border-yellow-700/50 rounded flex items-start gap-2">
      <span className="text-yellow-400 text-sm shrink-0">🛈</span>
      <div className="text-yellow-300 text-xs leading-relaxed">
        <span className="font-medium">Live-ready means the strategy passed automated checks.</span>{' '}
        Real-money execution is still disabled until operator approval and live broker implementation.
      </div>
    </div>
  )
}

// ── Scheduler card ─────────────────────────────────────────────────────────────

function SchedulerCard({
  config, onToggle, onTrigger, onTimeChange, loading,
}: {
  config: ScheduleConfig | null
  onToggle: (enable: boolean) => void
  onTrigger: (dryRun: boolean) => void
  onTimeChange: (time: string) => void
  loading: boolean
}) {
  const [editingTime, setEditingTime] = useState(false)
  const [timeValue, setTimeValue]     = useState('')
  const [triggerDryRun, setTriggerDryRun] = useState(false)

  useEffect(() => {
    if (config) setTimeValue(config.schedule_time)
  }, [config])

  if (!config) {
    return (
      <div className="bg-gray-900 border border-gray-800/60 rounded p-4 animate-pulse">
        <div className="h-4 bg-gray-800 rounded w-1/3 mb-2" />
        <div className="h-3 bg-gray-800 rounded w-1/2" />
      </div>
    )
  }

  return (
    <div className="bg-gray-900 border border-gray-800/60 rounded p-4">
      <div className="flex items-start justify-between gap-3 mb-3">
        <div>
          <div className="flex items-center gap-2">
            <span className={`w-2 h-2 rounded-full ${config.enabled ? 'bg-emerald-400' : 'bg-gray-600'}`} />
            <span className="text-gray-300 text-sm font-medium">Scheduler</span>
            {config.dry_run_default && <DryRunBadge />}
          </div>
          <div className="text-gray-600 text-xs mt-0.5">
            {config.enabled ? 'Enabled' : 'Disabled'}
            {' · '}
            {editingTime ? (
              <span className="inline-flex items-center gap-1">
                <input
                  value={timeValue}
                  onChange={e => setTimeValue(e.target.value)}
                  onBlur={() => { onTimeChange(timeValue); setEditingTime(false) }}
                  onKeyDown={e => { if (e.key === 'Enter') { onTimeChange(timeValue); setEditingTime(false) } if (e.key === 'Escape') setEditingTime(false) }}
                  className="bg-gray-800 text-gray-200 text-xs rounded px-1.5 py-0.5 border border-gray-700 w-20 font-mono"
                  autoFocus
                />
                <span className="text-gray-500">UTC</span>
              </span>
            ) : (
              <button onClick={() => setEditingTime(true)} className="text-blue-400 hover:text-blue-300 underline font-mono">
                {config.schedule_time} UTC
              </button>
            )}
          </div>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          <button
            onClick={() => onToggle(!config.enabled)}
            disabled={loading}
            className={`text-xs px-3 py-1.5 rounded font-medium transition-colors disabled:opacity-40 ${
              config.enabled
                ? 'bg-red-900/40 text-red-400 hover:bg-red-900/60'
                : 'bg-emerald-900/40 text-emerald-400 hover:bg-emerald-900/60'
            }`}
          >
            {config.enabled ? 'Disable' : 'Enable'}
          </button>
          <label className="flex items-center gap-1 text-xs text-gray-500 cursor-pointer">
            <input
              type="checkbox"
              checked={triggerDryRun}
              onChange={e => setTriggerDryRun(e.target.checked)}
              className="rounded accent-yellow-500"
            />
            dry-run
          </label>
          <button
            onClick={() => onTrigger(triggerDryRun)}
            disabled={loading}
            className="text-xs px-3 py-1.5 rounded bg-blue-700 text-white hover:bg-blue-600 font-medium transition-colors disabled:opacity-40"
          >
            Trigger Now
          </button>
        </div>
      </div>
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-xs">
        <div>
          <div className="text-gray-600 mb-0.5">Next Run</div>
          <div className="text-gray-300 font-mono">
            {config.enabled && config.next_run_at ? fmtTimeShort(config.next_run_at) : 'Disabled'}
          </div>
        </div>
        <div>
          <div className="text-gray-600 mb-0.5">Last Scheduled Run</div>
          <div className="text-gray-400 font-mono">{fmtTimeShort(config.last_scheduled_run_at)}</div>
        </div>
        <div>
          <div className="text-gray-600 mb-0.5">Last Skipped</div>
          <div className="text-gray-400 font-mono">{fmtTimeShort(config.last_skipped_at)}</div>
        </div>
        <div>
          <div className="text-gray-600 mb-0.5">Skip Reason</div>
          <div className="text-gray-500">{config.last_skip_reason ?? '—'}</div>
        </div>
      </div>
    </div>
  )
}

// ── Pipeline progress visualizer ───────────────────────────────────────────────

const PIPELINE_STEPS = [
  'scanner', 'strategy_discovery', 'candidate_selection', 'suspicion_scoring',
  'paper_session_creation', 'paper_trading_step', 'paper_performance_gate',
  'shadow_session_creation', 'shadow_trading_step', 'profitability_validation',
  'live_readiness_evaluation', 'lifecycle_transition', 'decay_check', 'report_generation',
]
const STEP_LABELS: Record<string, string> = {
  scanner:                    'Scanner',
  strategy_discovery:         'Strategy Discovery',
  candidate_selection:        'Candidate Selection',
  suspicion_scoring:          'Suspicion Scoring',
  paper_session_creation:     'Session Creation',
  paper_trading_step:         'Paper Trade Step',
  paper_performance_gate:     'Paper Gate',
  shadow_session_creation:    'Shadow Creation',
  profitability_validation:   'Profitability Gate',
  shadow_trading_step:        'Shadow Trade Step',
  live_readiness_evaluation:  'Live Readiness',
  lifecycle_transition:       'Lifecycle',
  decay_check:                'Decay Check',
  report_generation:          'Report',
}

function PipelineProgress({ job, isRunning }: { job: Job | null; isRunning: boolean }) {
  const jobSteps = job?.steps ?? []
  const stepMap  = Object.fromEntries(jobSteps.map(s => [s.step_name, s]))

  return (
    <div className="bg-gray-900 border border-gray-800/60 rounded p-4">
      {!job && (
        <div className="text-gray-600 text-sm text-center py-4">
          No pipeline run yet — wait for the scheduled cycle, or use &quot;Run Now (Manual)&quot; above.
        </div>
      )}
      {job && (
        <>
          <div className="flex items-center gap-2 mb-4">
            <StatusBadge status={isRunning ? 'running' : job.status} />
            {job.dry_run === 1 && <DryRunBadge />}
            <span className="text-gray-400 text-xs">
              {job.completed_steps} / {job.total_steps} steps
            </span>
            <div className="flex-1 bg-gray-800 rounded-full h-1 ml-2">
              <div
                className={`h-1 rounded-full transition-all ${
                  job.status === 'completed' ? 'bg-emerald-500'
                    : job.status === 'failed' ? 'bg-red-500'
                    : 'bg-blue-500'
                }`}
                style={{ width: `${(job.completed_steps / job.total_steps) * 100}%` }}
              />
            </div>
            <span className="text-gray-600 text-xs">{(job.completed_steps * 100 / job.total_steps) | 0}%</span>
            {isRunning && job.last_heartbeat && (
              <span className="text-gray-600 text-xs">
                Heartbeat: {secondsAgo(job.last_heartbeat)}
              </span>
            )}
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-2">
            {PIPELINE_STEPS.map((step, i) => {
              const rec      = stepMap[step]
              const st       = rec?.status ?? 'pending'
              const isActive = job.current_step === step
              return (
                <div key={step} className={`p-2 rounded border text-xs transition-colors ${
                  isActive && isRunning ? 'border-blue-700/60 bg-blue-900/20'
                    : st === 'completed'  ? 'border-emerald-800/40 bg-emerald-900/10'
                    : st === 'failed'     ? 'border-red-800/40 bg-red-900/10'
                    : 'border-gray-800 bg-gray-900/50'
                }`}>
                  <div className="flex items-center gap-1 mb-1">
                    <StepIcon status={st} />
                    <span className="text-gray-500 font-mono">{i + 1}</span>
                  </div>
                  <div className={`font-medium ${
                    isActive && isRunning ? 'text-blue-300'
                      : st === 'completed'  ? 'text-gray-300'
                      : st === 'failed'     ? 'text-red-400'
                      : 'text-gray-600'
                  }`}>
                    {STEP_LABELS[step]}
                  </div>
                  {rec?.result && (() => {
                    try {
                      const r = typeof rec.result === 'string' ? JSON.parse(rec.result) : rec.result
                      const key = Object.keys(r)[0]
                      if (key) return (
                        <div className="text-gray-600 mt-0.5 truncate">
                          {key.replace(/_/g, ' ')}: {JSON.stringify(r[key])}
                        </div>
                      )
                    } catch { return null }
                    return null
                  })()}
                  {rec?.error && (
                    <div className="text-red-500 mt-0.5 truncate" title={rec.error}>
                      {rec.error.slice(0, 40)}…
                    </div>
                  )}
                </div>
              )
            })}
          </div>
        </>
      )}
    </div>
  )
}

// ── Report card ────────────────────────────────────────────────────────────────

function ReportCard({ report }: { report: Report }) {
  const summary = report.summary as Record<string, unknown> | null
  return (
    <div className="bg-gray-900 border border-gray-800/60 rounded p-4">
      <div className="flex items-center gap-3 mb-4">
        <div className="text-gray-300 text-sm font-medium">{report.report_date}</div>
        <div className="text-gray-600 text-xs">{fmtTime(report.generated_at)}</div>
        {report.dry_run === 1 && <DryRunBadge />}
        {report.runtime_seconds != null && (
          <div className="text-gray-600 text-xs">{report.runtime_seconds.toFixed(0)}s runtime</div>
        )}
      </div>
      <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3">
        {[
          { label: 'Candidates Tested', value: report.candidates_tested },
          { label: 'Promoted',          value: report.candidates_promoted, color: 'text-emerald-400' },
          { label: 'Sessions Stepped',  value: report.paper_sessions_updated },
          { label: 'Degraded',          value: report.degraded_strategies, color: report.degraded_strategies > 0 ? 'text-red-400' : undefined },
          { label: 'Scanner Symbols',   value: report.scanner_symbols_found },
          { label: 'Recommendations',   value: report.recommendations_created },
        ].map(({ label, value, color }) => (
          <div key={label} className="text-center">
            <div className={`text-2xl font-bold font-mono ${color ?? 'text-white'}`}>{value}</div>
            <div className="text-gray-600 text-xs mt-0.5">{label}</div>
          </div>
        ))}
      </div>
      <GateFailureBreakdown report={report} />
      {summary && (
        <div className="mt-4 pt-3 border-t border-gray-800">
          <div className="text-gray-600 text-xs uppercase tracking-widest mb-2">Summary Details</div>
          <div className="grid grid-cols-2 gap-x-6 gap-y-1 text-xs">
            {Object.entries(summary).map(([k, v]) => (
              <div key={k} className="flex justify-between">
                <span className="text-gray-600">{k.replace(/_/g, ' ')}</span>
                <span className="text-gray-400 font-mono">{String(v ?? '—')}</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

// ── Gate failure breakdown ───────────────────────────────────────────────────────
//
// Answers "why wasn't X promoted?" directly in the report — per-strategy stage,
// exact reason, metric vs. threshold, and a suggested next step — plus an
// aggregated count of failure reasons, so nobody needs to inspect backend logs
// or query the DB to understand a rejection.

function GateFailureBreakdown({ report }: { report: Report }) {
  const breakdown = report.gate_failure_breakdown ?? []
  const failureSummary = report.gate_failure_summary ?? []
  const [expandedKey, setExpandedKey] = useState<string | null>(null)

  if (breakdown.length === 0) return null

  return (
    <div className="mt-4 pt-3 border-t border-gray-800">
      <div className="text-gray-600 text-xs uppercase tracking-widest mb-2">
        Gate Failure Breakdown — {breakdown.length} strateg{breakdown.length === 1 ? 'y' : 'ies'} rejected before shadow
      </div>

      {failureSummary.length > 0 && (
        <div className="flex flex-wrap gap-2 mb-3">
          {failureSummary.map((s, i) => (
            <div
              key={i}
              className="text-xs bg-amber-950/30 border border-amber-900/40 rounded px-2 py-1 text-gray-300"
            >
              <span className="text-amber-400 font-mono font-bold">{s.count}</span> failed — {s.category}
            </div>
          ))}
        </div>
      )}

      <div className="overflow-x-auto">
        <table className="w-full text-xs">
          <thead>
            <tr className="text-gray-600 text-left border-b border-gray-800">
              <th className="py-1 pr-3 font-normal">Strategy</th>
              <th className="py-1 pr-3 font-normal">Stage</th>
              <th className="py-1 pr-3 font-normal">Reason</th>
              <th className="py-1 pr-3 font-normal">Suggested Action</th>
            </tr>
          </thead>
          <tbody>
            {breakdown.map((entry, i) => {
              const rowKey = `${entry.strategy_id}-${i}`
              const expanded = expandedKey === rowKey
              const hasChecks = entry.checks && entry.checks.length > 0
              return (
                <Fragment key={rowKey}>
                  <tr
                    className={`border-b border-gray-800/60 ${hasChecks ? 'cursor-pointer hover:bg-gray-800/30' : ''}`}
                    onClick={() => hasChecks && setExpandedKey(expanded ? null : rowKey)}
                  >
                    <td className="py-1.5 pr-3 text-gray-300 whitespace-nowrap">
                      {hasChecks && <span className="text-gray-600 mr-1">{expanded ? '▾' : '▸'}</span>}
                      {entry.strategy_name}
                    </td>
                    <td className="py-1.5 pr-3 text-gray-400 whitespace-nowrap">{entry.stage}</td>
                    <td className="py-1.5 pr-3 text-gray-500 max-w-sm truncate" title={entry.reason}>{entry.reason}</td>
                    <td className="py-1.5 pr-3 text-gray-500 max-w-sm truncate" title={entry.suggested_action}>
                      {entry.suggested_action}
                    </td>
                  </tr>
                  {expanded && hasChecks && (
                    <tr className="bg-gray-950/60">
                      <td colSpan={4} className="py-2 px-3">
                        <table className="w-full text-xs">
                          <thead>
                            <tr className="text-gray-600 text-left">
                              <th className="py-1 pr-3 font-normal">Metric</th>
                              <th className="py-1 pr-3 font-normal">Value</th>
                              <th className="py-1 pr-3 font-normal">Threshold</th>
                              <th className="py-1 pr-3 font-normal">Action</th>
                            </tr>
                          </thead>
                          <tbody>
                            {entry.checks.map((c, ci) => (
                              <tr key={ci}>
                                <td className="py-1 pr-3 text-gray-300 whitespace-nowrap">{c.label}</td>
                                <td className="py-1 pr-3 font-mono text-red-400 whitespace-nowrap">{String(c.value)}</td>
                                <td className="py-1 pr-3 font-mono text-gray-500 whitespace-nowrap">
                                  {c.comparator} {String(c.threshold)}
                                </td>
                                <td className="py-1 pr-3 text-gray-500">{c.suggested_action}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </td>
                    </tr>
                  )}
                </Fragment>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}

// ── Report history panel ───────────────────────────────────────────────────────

function ReportHistoryPanel({ reports }: { reports: Report[] }) {
  const [expanded, setExpanded] = useState<string | null>(null)
  const [markdownMap, setMarkdownMap] = useState<Record<string, string>>({})
  const [loadingId, setLoadingId] = useState<string | null>(null)
  const [copied, setCopied] = useState<string | null>(null)

  const loadMarkdown = async (id: string) => {
    if (markdownMap[id]) return
    setLoadingId(id)
    try {
      const r = await fetch(`${API}/api/autonomous-os/reports/${id}?format=markdown`)
      if (r.ok) {
        const d = await r.json()
        setMarkdownMap(prev => ({ ...prev, [id]: d.content ?? '' }))
      }
    } catch { /* ignore */ } finally {
      setLoadingId(null)
    }
  }

  const copyMd = async (id: string) => {
    const md = markdownMap[id]
    if (!md) return
    await navigator.clipboard.writeText(md)
    setCopied(id)
    setTimeout(() => setCopied(null), 1500)
  }

  const toggle = (id: string) => {
    const next = expanded === id ? null : id
    setExpanded(next)
    if (next) loadMarkdown(next)
  }

  return (
    <div className="space-y-2">
      {reports.length === 0 && (
        <p className="text-gray-600 text-sm">No reports available.</p>
      )}
      {reports.map(rep => (
        <div key={rep.id} className="bg-gray-900 border border-gray-800/60 rounded">
          <button
            onClick={() => toggle(rep.id)}
            className="w-full flex items-center gap-3 p-3 text-left hover:bg-gray-800/40 transition-colors rounded"
          >
            <span className="text-gray-300 text-xs font-medium">{rep.report_date}</span>
            <span className="text-gray-600 text-xs">{fmtTimeShort(rep.generated_at)}</span>
            {rep.dry_run === 1 && <DryRunBadge />}
            {rep.status && <StatusBadge status={rep.status} />}
            {rep.runtime_seconds != null && (
              <span className="text-gray-600 text-xs">{rep.runtime_seconds.toFixed(0)}s</span>
            )}
            <div className="flex-1" />
            <span className="text-emerald-400 text-xs">{rep.candidates_promoted} promoted</span>
            <span className="text-gray-500 text-xs ml-2">{expanded === rep.id ? '▲' : '▼'}</span>
          </button>
          {expanded === rep.id && (
            <div className="px-3 pb-3 border-t border-gray-800">
              <div className="flex items-center justify-between py-2">
                <span className="text-gray-500 text-xs">Markdown export</span>
                <button
                  onClick={() => copyMd(rep.id)}
                  disabled={!markdownMap[rep.id]}
                  className="text-xs px-2 py-1 rounded bg-gray-800 text-gray-400 hover:text-gray-200 disabled:opacity-40 transition-colors"
                >
                  {copied === rep.id ? '✓ Copied' : 'Export MD'}
                </button>
              </div>
              {loadingId === rep.id && (
                <div className="text-gray-600 text-xs py-2">Loading markdown…</div>
              )}
              {markdownMap[rep.id] && (
                <pre className="text-gray-400 text-xs font-mono bg-gray-950 rounded p-3 overflow-x-auto max-h-60 overflow-y-auto whitespace-pre-wrap">
                  {markdownMap[rep.id]}
                </pre>
              )}
            </div>
          )}
        </div>
      ))}
    </div>
  )
}

// ── Profitability validation section (Phase 4.9) ────────────────────────────────

const SOURCE_LABELS: Record<string, string> = {
  IBKR_PAPER: 'IBKR paper (real fills)',
  SHADOW: 'Shadow (simulated, live data)',
  INTERNAL_PAPER: 'Internal paper (fully simulated)',
  NONE: 'No data',
}

function num(m: Record<string, unknown> | null | undefined, key: string): number | null {
  const v = m?.[key]
  return typeof v === 'number' ? v : null
}

function ProfitabilityValidationSection({
  loading, data,
}: { loading: boolean; data: ProfitabilityValidation | null }) {
  if (loading) {
    return <div className="text-gray-600 text-sm mb-4">Loading profitability validation…</div>
  }
  if (!data) {
    return (
      <div className="mb-4 p-3 bg-gray-800/40 border border-gray-800 rounded text-xs text-gray-500">
        Not yet evaluated by the profitability validation gate — the strategy needs enough
        paper/shadow/IBKR paper trade history first.
      </div>
    )
  }

  const ac = data.after_cost_metrics
  const wf = data.walk_forward_metrics
  const of = data.overfitting_metrics
  const passed = data.passed === 1

  const grossReturn = num(ac, 'gross_return')
  const netReturn = num(ac, 'net_return_after_costs')
  const totalCost = num(ac, 'total_cost')
  const totalCostBps = num(ac, 'total_cost_bps')
  const sharpe = num(ac, 'after_cost_sharpe')
  const maxDd = num(ac, 'after_cost_max_drawdown')
  const edgeBps = num(ac, 'edge_after_cost_bps')
  const wfPassRate = num(wf, 'walk_forward_pass_rate')
  const validWindows = num(wf, 'number_of_valid_windows')
  const failedWindows = num(wf, 'number_of_failed_windows')
  const overfittingLevel = (of?.overfitting_risk_level as string | undefined) ?? null

  const overfittingColor: Record<string, string> = {
    LOW: 'text-emerald-400', MEDIUM: 'text-yellow-400', HIGH: 'text-orange-400', EXTREME: 'text-red-400',
  }

  return (
    <div className="mb-4 bg-gray-900 border border-gray-800/60 rounded p-3">
      <div className="flex items-center gap-2 mb-3">
        <span className="text-gray-300 text-xs font-medium uppercase tracking-widest">Profitability Validation</span>
        <span className={`text-xs px-1.5 py-0.5 rounded border ${
          passed ? 'border-emerald-700 bg-emerald-900/20 text-emerald-300' : 'border-red-700 bg-red-900/20 text-red-400'
        }`}>
          {passed ? 'PASSED' : 'FAILED'}
        </span>
        <span className="text-gray-600 text-xs ml-auto">{SOURCE_LABELS[data.source_data_type] ?? data.source_data_type}</span>
      </div>

      <div className="grid grid-cols-2 gap-x-4 gap-y-2 text-xs mb-3">
        <div>
          <div className="text-gray-600">Gross return</div>
          <div className="text-gray-300 font-mono">{fmtPct(grossReturn)}</div>
        </div>
        <div>
          <div className="text-gray-600">Net return (after costs)</div>
          <div className={`font-mono ${netReturn != null && netReturn < 0 ? 'text-red-400' : 'text-gray-300'}`}>{fmtPct(netReturn)}</div>
        </div>
        <div>
          <div className="text-gray-600">Total est. costs</div>
          <div className="text-gray-300 font-mono">${fmt(totalCost, 0)} ({fmt(totalCostBps, 1)} bps)</div>
        </div>
        <div>
          <div className="text-gray-600">Edge after cost</div>
          <div className={`font-mono ${edgeBps != null && edgeBps <= 0 ? 'text-red-400' : 'text-emerald-400'}`}>{fmt(edgeBps, 1)} bps</div>
        </div>
        <div>
          <div className="text-gray-600">After-cost Sharpe</div>
          <div className="text-gray-300 font-mono">{fmt(sharpe)}</div>
        </div>
        <div>
          <div className="text-gray-600">After-cost max drawdown</div>
          <div className="text-gray-300 font-mono">{fmtPct(maxDd != null ? -Math.abs(maxDd) : null)}</div>
        </div>
        <div>
          <div className="text-gray-600">Walk-forward pass rate</div>
          <div className="text-gray-300 font-mono">
            {wfPassRate != null ? `${(wfPassRate * 100).toFixed(0)}%` : '—'}
            {validWindows != null && <span className="text-gray-600"> ({validWindows} valid{failedWindows ? `, ${failedWindows} failed` : ''})</span>}
          </div>
        </div>
        <div>
          <div className="text-gray-600">Overfitting risk</div>
          <div className={`font-mono ${overfittingLevel ? overfittingColor[overfittingLevel] ?? 'text-gray-300' : 'text-gray-600'}`}>
            {overfittingLevel ?? '—'}
          </div>
        </div>
      </div>

      {data.fail_reasons.length > 0 && (
        <div className="mb-3">
          <div className="text-gray-600 text-xs mb-1">Fail reasons</div>
          <ul className="space-y-0.5">
            {data.fail_reasons.map((r, i) => (
              <li key={i} className="text-red-400 text-xs">• {r}</li>
            ))}
          </ul>
        </div>
      )}

      <div className="text-gray-600 text-xs">{fmtTimeShort(data.created_at)}</div>

      <div className="mt-3 p-2 bg-yellow-900/10 border border-yellow-800/40 rounded text-xs text-yellow-400/90 leading-relaxed">
        Passing profitability validation does not guarantee future profit. It only means the
        strategy passed historical, simulated, and paper-trading checks after estimated costs.
      </div>
    </div>
  )
}

// ── Candidate timeline drawer ──────────────────────────────────────────────────

function CandidateTimelineDrawer({
  candidateId, name, onClose,
}: {
  candidateId: string; name: string; onClose: () => void
}) {
  const [events, setEvents] = useState<CandidateTimelineEvent[]>([])
  const [loading, setLoading] = useState(true)
  const [profitability, setProfitability] = useState<ProfitabilityValidation | null>(null)
  const [profitabilityLoading, setProfitabilityLoading] = useState(true)

  useEffect(() => {
    setLoading(true)
    fetch(`${API}/api/autonomous-os/candidates/${candidateId}/timeline`)
      .then(r => r.ok ? r.json() : null)
      .then(d => { if (d) setEvents(d.events ?? []) })
      .catch(() => {})
      .finally(() => setLoading(false))

    setProfitabilityLoading(true)
    fetch(`${API}/api/autonomous-os/candidates/${candidateId}/profitability`)
      .then(r => r.ok ? r.json() : null)
      .then(d => { if (d) setProfitability(d.latest ?? null) })
      .catch(() => {})
      .finally(() => setProfitabilityLoading(false))
  }, [candidateId])

  const statusColor: Record<string, string> = {
    SCORED:                        'border-blue-600 bg-blue-900/20 text-blue-300',
    PROMOTED_TO_PAPER:             'border-emerald-600 bg-emerald-900/20 text-emerald-300',
    PAPER_WATCH:                   'border-yellow-600 bg-yellow-900/20 text-yellow-300',
    DEGRADED:                      'border-red-600 bg-red-900/20 text-red-300',
    RETIRED:                       'border-gray-600 bg-gray-800/20 text-gray-400',
    REJECTED:                      'border-red-800 bg-red-900/10 text-red-500',
    PAPER_GATE_PASSED:             'border-emerald-600 bg-emerald-900/20 text-emerald-300',
    PAPER_GATE_FAILED:             'border-red-700 bg-red-900/10 text-red-400',
    PROMOTED_TO_SHADOW:            'border-cyan-600 bg-cyan-900/20 text-cyan-300',
    LIVE_READY_APPROVED_BY_RULES:  'border-emerald-500 bg-emerald-900/30 text-emerald-300',
    LIVE_READINESS_BLOCKED:        'border-yellow-700 bg-yellow-900/10 text-yellow-400',
    PROFITABILITY_VALIDATION_PASSED: 'border-emerald-600 bg-emerald-900/20 text-emerald-300',
    PROFITABILITY_VALIDATION_FAILED: 'border-red-700 bg-red-900/10 text-red-400',
  }

  return (
    <div className="fixed inset-0 z-50 flex">
      <div className="flex-1 bg-black/60 backdrop-blur-sm" onClick={onClose} />
      <div className="w-96 bg-gray-900 border-l border-gray-800 flex flex-col h-full overflow-hidden">
        <div className="flex items-center justify-between p-4 border-b border-gray-800 shrink-0">
          <div>
            <div className="text-gray-200 text-sm font-medium">{name}</div>
            <div className="text-gray-600 text-xs font-mono">{candidateId.slice(0, 12)}…</div>
          </div>
          <button onClick={onClose} className="text-gray-500 hover:text-gray-300 text-lg">✕</button>
        </div>
        <div className="overflow-y-auto flex-1 p-4">
          <ProfitabilityValidationSection loading={profitabilityLoading} data={profitability} />
          <div className="text-gray-600 text-xs uppercase tracking-widest mb-2 mt-2">Lifecycle Timeline</div>
          {loading && <div className="text-gray-600 text-sm">Loading timeline…</div>}
          {!loading && events.length === 0 && (
            <div className="text-gray-600 text-sm">No timeline events found.</div>
          )}
          {events.length > 0 && (
            <div className="relative space-y-3">
              <div className="absolute left-3 top-0 bottom-0 w-px bg-gray-800" />
              {events.map((ev, i) => {
                const colorKey = ev.to_status ?? ev.event_type
                const cls = statusColor[colorKey] ?? 'border-gray-700 bg-gray-800/20 text-gray-400'
                return (
                  <div key={i} className="relative pl-8">
                    <div className={`absolute left-1.5 top-2 w-3 h-3 rounded-full border-2 ${cls.split(' ')[0]} ${cls.split(' ')[1]}`} />
                    <div className={`rounded border p-2 text-xs ${cls}`}>
                      <div className="font-medium">{ev.event_type.replace(/_/g, ' ')}</div>
                      {ev.from_status && ev.to_status && (
                        <div className="text-gray-500 text-xs mt-0.5">
                          {ev.from_status} → {ev.to_status}
                        </div>
                      )}
                      {ev.reason && <div className="text-gray-400 mt-0.5">{ev.reason}</div>}
                      <div className="text-gray-600 mt-1">{fmtTimeShort(ev.created_at)}</div>
                      {ev.dry_run === 1 && <DryRunBadge />}
                    </div>
                  </div>
                )
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

// ── Threshold history panel ────────────────────────────────────────────────────

function ThresholdHistoryPanel({ history }: { history: ThresholdHistoryEntry[] }) {
  const [expanded, setExpanded] = useState<number | null>(null)

  if (history.length === 0) {
    return <div className="text-gray-600 text-xs">No threshold changes recorded.</div>
  }

  return (
    <div className="space-y-2">
      {history.map((entry, i) => {
        const allKeys = Array.from(new Set([
          ...Object.keys(entry.old_thresholds),
          ...Object.keys(entry.new_thresholds),
        ]))
        const changed = allKeys.filter(k => entry.old_thresholds[k] !== entry.new_thresholds[k])
        return (
          <div key={i} className="bg-gray-900 border border-gray-800/60 rounded">
            <button
              onClick={() => setExpanded(expanded === i ? null : i)}
              className="w-full flex items-center gap-3 p-2.5 text-left hover:bg-gray-800/40 transition-colors rounded text-xs"
            >
              <span className="text-gray-500 font-mono">{fmtTimeShort(entry.changed_at)}</span>
              <span className="text-gray-400">{entry.changed_by}</span>
              <span className="text-yellow-400">{changed.length} changed</span>
              <div className="flex-1" />
              <span className="text-gray-600">{expanded === i ? '▲' : '▼'}</span>
            </button>
            {expanded === i && (
              <div className="px-3 pb-3 border-t border-gray-800">
                {entry.reason && (
                  <div className="text-gray-500 text-xs py-2 italic">&quot;{entry.reason}&quot;</div>
                )}
                <div className="space-y-1">
                  {allKeys.map(k => {
                    const wasChanged = entry.old_thresholds[k] !== entry.new_thresholds[k]
                    return (
                      <div key={k} className={`flex justify-between text-xs py-0.5 ${wasChanged ? 'text-yellow-300' : 'text-gray-600'}`}>
                        <span>{k.replace(/_/g, ' ')}</span>
                        <span className="font-mono">
                          {fmt(entry.old_thresholds[k])} → {fmt(entry.new_thresholds[k])}
                        </span>
                      </div>
                    )
                  })}
                </div>
              </div>
            )}
          </div>
        )
      })}
    </div>
  )
}

// ── Job detail modal ───────────────────────────────────────────────────────────

function JobDetailModal({
  job, isRunning, loading, onClose, onResume,
}: {
  job: Job; isRunning: boolean; loading: boolean; onClose: () => void; onResume: (id: string) => void
}) {
  return (
    <div className="fixed inset-0 bg-black/70 backdrop-blur-sm z-50 flex items-start justify-center p-6 overflow-y-auto">
      <div className="bg-gray-900 border border-gray-700 rounded-lg w-full max-w-2xl">
        <div className="flex items-center justify-between p-4 border-b border-gray-800">
          <div className="flex items-center gap-2">
            <StatusBadge status={job.status} />
            {job.dry_run === 1 && <DryRunBadge />}
            <span className="text-gray-300 text-xs font-mono">{job.id}</span>
          </div>
          <button onClick={onClose} className="text-gray-500 hover:text-gray-300">✕</button>
        </div>
        <div className="p-4 space-y-4">
          <div className="grid grid-cols-3 gap-3 text-xs">
            <div><div className="text-gray-600">Started</div><div className="text-gray-300">{fmtTime(job.started_at)}</div></div>
            <div><div className="text-gray-600">Completed</div><div className="text-gray-300">{fmtTime(job.completed_at)}</div></div>
            <div><div className="text-gray-600">Duration</div><div className="text-gray-300">{elapsed(job.started_at, job.completed_at)}</div></div>
          </div>
          {job.last_heartbeat && (
            <div className="text-xs text-gray-500">
              Last heartbeat: <span className="font-mono">{secondsAgo(job.last_heartbeat)}</span>
            </div>
          )}
          {job.error && (
            <div className="p-2 bg-red-900/20 border border-red-900/40 rounded text-red-400 text-xs font-mono">{job.error}</div>
          )}
          <div>
            <div className="text-gray-500 text-xs uppercase tracking-widest mb-2">Steps</div>
            <div className="space-y-1">
              {(job.steps || []).map(step => (
                <div key={step.id} className="flex items-start gap-3 p-2 rounded bg-gray-800/50">
                  <StepIcon status={step.status} />
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="text-gray-300 text-xs">{step.step_name.replace(/_/g, ' ')}</span>
                      <StatusBadge status={step.status} />
                      {step.started_at && (
                        <span className="text-gray-600 text-xs ml-auto">{elapsed(step.started_at, step.completed_at)}</span>
                      )}
                    </div>
                    {step.error && <div className="text-red-400 text-xs font-mono mt-0.5">{step.error}</div>}
                    {step.result && (
                      <div className="text-gray-600 text-xs font-mono mt-0.5 truncate">{JSON.stringify(step.result)}</div>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>
          {(job.status === 'failed' || job.status === 'timeout' || job.status === 'stale') && (
            <button
              onClick={() => { onResume(job.id); onClose() }}
              disabled={isRunning || loading}
              className="w-full text-xs py-2 rounded bg-yellow-900/40 text-yellow-400 hover:bg-yellow-900/60 transition-colors disabled:opacity-40"
            >
              Resume from last failed step
            </button>
          )}
        </div>
      </div>
    </div>
  )
}

// ── Main page ──────────────────────────────────────────────────────────────────

type Tab = 'overview' | 'jobs' | 'recommendations' | 'reports' | 'config'

export default function AutonomousOSPage() {
  // Core state
  const [status, setStatus]             = useState<PipelineStatus | null>(null)
  const [jobs, setJobs]                 = useState<Job[]>([])
  const [recs, setRecs]                 = useState<Recommendation[]>([])
  const [reports, setReports]           = useState<Report[]>([])
  const [schedule, setSchedule]         = useState<ScheduleConfig | null>(null)
  const [thresholds, setThresholds]     = useState<ThresholdConfig | null>(null)
  const [thresholdHistory, setThresholdHistory] = useState<ThresholdHistoryEntry[]>([])

  // UI state
  const [activeTab, setActiveTab]       = useState<Tab>('overview')
  const [selectedJob, setSelectedJob]   = useState<Job | null>(null)
  const [timelineCandidate, setTimelineCandidate] = useState<{ id: string; name: string } | null>(null)
  const [actionError, setActionError]   = useState<string | null>(null)
  const [loading, setLoading]           = useState(false)
  const [showConfig, setShowConfig]     = useState(false)
  const [dryRun, setDryRun]             = useState(false)

  // Threshold editing
  const [editThresholds, setEditThresholds] = useState<Record<string, number>>({})
  const [thresholdReason, setThresholdReason] = useState('')
  const [savingThresholds, setSavingThresholds] = useState(false)

  // Legacy run config
  const [nStrategies, setNStrategies]   = useState(100)
  const [minOosSharpe, setMinOosSharpe] = useState(0.8)
  const [maxDrawdown, setMaxDrawdown]   = useState(0.20)
  const [maxSuspicion, setMaxSuspicion] = useState(40)

  const refreshRef = useRef<() => void>(() => {})

  // ── Fetchers ──────────────────────────────────────────────────────────────────

  const fetchStatus = useCallback(async () => {
    try {
      const r = await fetch(`${API}/api/autonomous-os/status`)
      if (r.ok) setStatus(await r.json())
    } catch { /* ignore */ }
  }, [])

  const fetchJobs = useCallback(async () => {
    try {
      const r = await fetch(`${API}/api/autonomous-os/jobs?limit=20`)
      if (r.ok) {
        const d = await r.json()
        setJobs(d.jobs || [])
      }
    } catch { /* ignore */ }
  }, [])

  const fetchRecs = useCallback(async () => {
    try {
      const r = await fetch(`${API}/api/autonomous-os/recommendations?limit=50`)
      if (r.ok) {
        const d = await r.json()
        setRecs(d.recommendations || [])
      }
    } catch { /* ignore */ }
  }, [])

  const fetchReports = useCallback(async () => {
    try {
      const r = await fetch(`${API}/api/autonomous-os/reports?limit=20`)
      if (r.ok) {
        const d = await r.json()
        setReports(d.reports || [])
      }
    } catch { /* ignore */ }
  }, [])

  const fetchSchedule = useCallback(async () => {
    try {
      const r = await fetch(`${API}/api/autonomous-os/schedule`)
      if (r.ok) setSchedule(await r.json())
    } catch { /* ignore */ }
  }, [])

  const fetchThresholds = useCallback(async () => {
    try {
      const r = await fetch(`${API}/api/autonomous-os/config/thresholds`)
      if (r.ok) {
        const d: ThresholdConfig = await r.json()
        setThresholds(d)
        setEditThresholds(d.current_thresholds)
      }
    } catch { /* ignore */ }
  }, [])

  const fetchThresholdHistory = useCallback(async () => {
    try {
      const r = await fetch(`${API}/api/autonomous-os/config/thresholds/history`)
      if (r.ok) {
        const d = await r.json()
        setThresholdHistory(d.history || [])
      }
    } catch { /* ignore */ }
  }, [])

  const fetchJobDetail = useCallback(async (jobId: string) => {
    try {
      const r = await fetch(`${API}/api/autonomous-os/jobs/${jobId}`)
      if (r.ok) setSelectedJob(await r.json())
    } catch { /* ignore */ }
  }, [])

  const refresh = useCallback(async () => {
    await Promise.all([
      fetchStatus(), fetchJobs(), fetchRecs(), fetchSchedule(),
    ])
  }, [fetchStatus, fetchJobs, fetchRecs, fetchSchedule])

  refreshRef.current = refresh

  useEffect(() => {
    refresh()
    fetchReports()
    fetchThresholds()
    fetchThresholdHistory()
    const interval = setInterval(() => refreshRef.current(), 5000)
    return () => clearInterval(interval)
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  // Refresh selected job detail when running
  useEffect(() => {
    if (!status?.is_running) return
    const id = setInterval(() => {
      if (status.running_job_id) fetchJobDetail(status.running_job_id)
    }, 2000)
    return () => clearInterval(id)
  }, [status?.is_running, status?.running_job_id, fetchJobDetail])

  // ── Actions ───────────────────────────────────────────────────────────────────

  const handleRunOnce = async (isDryRun?: boolean) => {
    setLoading(true)
    setActionError(null)
    try {
      const dr = isDryRun ?? dryRun
      const r = await fetch(`${API}/api/autonomous-os/run-once?dry_run=${dr}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          n_strategies:        nStrategies,
          min_oos_sharpe:      minOosSharpe,
          max_drawdown:        maxDrawdown,
          max_suspicion_score: maxSuspicion,
        }),
      })
      const data = await r.json()
      if (!r.ok) throw new Error(data.detail || 'Run failed')
      setShowConfig(false)
      setTimeout(() => refreshRef.current(), 500)
    } catch (e: unknown) {
      setActionError(e instanceof Error ? e.message : 'Unknown error')
    } finally {
      setLoading(false)
    }
  }

  const handleResume = async (jobId: string) => {
    setLoading(true)
    setActionError(null)
    try {
      const r = await fetch(`${API}/api/autonomous-os/resume`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ job_id: jobId }),
      })
      const data = await r.json()
      if (!r.ok) throw new Error(data.detail || 'Resume failed')
      setTimeout(() => refreshRef.current(), 500)
    } catch (e: unknown) {
      setActionError(e instanceof Error ? e.message : 'Unknown error')
    } finally {
      setLoading(false)
    }
  }

  const handleReview = async (recId: string, action: 'approve' | 'reject') => {
    try {
      const r = await fetch(`${API}/api/autonomous-os/recommendations/${recId}/${action}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ reviewed_by: 'dashboard' }),
      })
      if (r.ok) await fetchRecs()
    } catch { /* ignore */ }
  }

  const handleScheduleToggle = async (enable: boolean) => {
    setLoading(true)
    try {
      const endpoint = enable ? 'enable' : 'disable'
      await fetch(`${API}/api/autonomous-os/schedule/${endpoint}`, { method: 'POST' })
      await fetchSchedule()
    } catch { /* ignore */ } finally {
      setLoading(false)
    }
  }

  const handleScheduleTrigger = async (isDryRun: boolean) => {
    setLoading(true)
    setActionError(null)
    try {
      const r = await fetch(`${API}/api/autonomous-os/schedule/trigger-now`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ dry_run: isDryRun }),
      })
      const data = await r.json()
      if (!r.ok) throw new Error(data.detail || 'Trigger failed')
      setTimeout(() => refreshRef.current(), 500)
    } catch (e: unknown) {
      setActionError(e instanceof Error ? e.message : 'Unknown error')
    } finally {
      setLoading(false)
    }
  }

  const handleScheduleTimeChange = async (time: string) => {
    try {
      await fetch(`${API}/api/autonomous-os/schedule`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ schedule_time: time }),
      })
      await fetchSchedule()
    } catch { /* ignore */ }
  }

  const handleSaveThresholds = async () => {
    setSavingThresholds(true)
    try {
      const r = await fetch(`${API}/api/autonomous-os/config/thresholds`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...editThresholds, changed_by: 'dashboard', reason: thresholdReason }),
      })
      if (r.ok) {
        await fetchThresholds()
        await fetchThresholdHistory()
        setThresholdReason('')
      }
    } catch { /* ignore */ } finally {
      setSavingThresholds(false)
    }
  }

  // ── Derived values ─────────────────────────────────────────────────────────

  const latestJob: Job | null    = status?.latest_job ?? null
  const latestReport = status?.latest_report
  const isRunning    = status?.is_running ?? false
  const pendingRecs  = recs.filter(r => r.status === 'pending')

  const TABS: { id: Tab; label: string }[] = [
    { id: 'overview',         label: 'Overview' },
    { id: 'jobs',             label: `Jobs (${jobs.length})` },
    { id: 'recommendations',  label: `Recommendations (${recs.length})` },
    { id: 'reports',          label: 'Reports' },
    { id: 'config',           label: 'Config' },
  ]

  // ── Render ─────────────────────────────────────────────────────────────────

  return (
    <div className="min-h-screen bg-gray-950 text-gray-200 p-6">
      {/* Header */}
      <div className="flex items-start justify-between mb-6">
        <div>
          <h1 className="text-lg font-bold text-white">Autonomous OS</h1>
          <p className="text-gray-500 text-xs mt-0.5">
            Discovery → Backtest/OOS → Paper → Shadow → Live Ready → Operator Approval
          </p>
          <p className="text-gray-600 text-xs mt-0.5">
            Rule-based daily pipeline · No AI · No real-money trading
          </p>
        </div>
        <div className="flex items-center gap-2">
          {isRunning && (
            <div className="flex items-center gap-1.5 text-blue-400 text-xs font-mono bg-blue-900/20 border border-blue-800/40 rounded px-2 py-1">
              <span className="animate-spin inline-block">◌</span>
              running…
            </div>
          )}
          <label className="flex items-center gap-1.5 text-xs text-gray-500 cursor-pointer">
            <input
              type="checkbox"
              checked={dryRun}
              onChange={e => setDryRun(e.target.checked)}
              className="rounded accent-yellow-500"
            />
            dry-run
          </label>
          <button
            onClick={() => setShowConfig(v => !v)}
            disabled={isRunning || loading}
            className="text-xs px-3 py-1.5 rounded bg-gray-800 text-gray-300 hover:bg-gray-700 transition-colors disabled:opacity-40"
          >
            Configure
          </button>
          <button
            onClick={() => handleRunOnce()}
            disabled={isRunning || loading}
            title="Manual override — the scheduler below runs this automatically"
            className="text-xs px-3 py-1.5 rounded bg-gray-800 text-gray-300 border border-gray-700 hover:bg-gray-700 transition-colors disabled:opacity-40"
          >
            {loading ? 'Starting…' : 'Run Now (Manual)'}
          </button>
          <button
            onClick={() => refreshRef.current()}
            className="text-xs px-2 py-1.5 rounded bg-gray-800 text-gray-500 hover:text-gray-300 transition-colors"
          >
            ↻
          </button>
        </div>
      </div>

      {/* Stale/timeout warning */}
      <StaleWarningBanner jobs={jobs} />
      <LiveReadyWarningBanner />

      {actionError && (
        <div className="mb-4 p-3 bg-red-900/30 border border-red-800/50 rounded text-red-400 text-xs">
          {actionError}
        </div>
      )}

      {/* Config panel */}
      {showConfig && (
        <div className="mb-4 p-4 bg-gray-900 border border-gray-800 rounded">
          <div className="text-xs font-medium text-gray-400 uppercase tracking-widest mb-3">
            Promotion Thresholds (for this run)
          </div>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <label className="flex flex-col gap-1">
              <span className="text-gray-500 text-xs">Strategies to generate</span>
              <input type="number" value={nStrategies} onChange={e => setNStrategies(+e.target.value)}
                className="bg-gray-800 text-gray-200 text-xs rounded px-2 py-1 border border-gray-700 w-full" />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-gray-500 text-xs">Min OOS Sharpe</span>
              <input type="number" step="0.1" value={minOosSharpe} onChange={e => setMinOosSharpe(+e.target.value)}
                className="bg-gray-800 text-gray-200 text-xs rounded px-2 py-1 border border-gray-700 w-full" />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-gray-500 text-xs">Max Drawdown (e.g. 0.20)</span>
              <input type="number" step="0.01" value={maxDrawdown} onChange={e => setMaxDrawdown(+e.target.value)}
                className="bg-gray-800 text-gray-200 text-xs rounded px-2 py-1 border border-gray-700 w-full" />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-gray-500 text-xs">Max Suspicion Score</span>
              <input type="number" value={maxSuspicion} onChange={e => setMaxSuspicion(+e.target.value)}
                className="bg-gray-800 text-gray-200 text-xs rounded px-2 py-1 border border-gray-700 w-full" />
            </label>
          </div>
        </div>
      )}

      {/* Stats row */}
      <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-8 gap-2 mb-3">
        <StatCard
          label="Pipeline Status"
          value={isRunning ? 'RUNNING' : (latestJob?.status?.toUpperCase() ?? 'IDLE')}
          color={isRunning ? 'text-blue-400' : latestJob?.status === 'completed' ? 'text-emerald-400' : latestJob?.status === 'failed' ? 'text-red-400' : 'text-gray-400'}
          sub={latestJob ? `step ${latestJob.completed_steps}/${latestJob.total_steps}` : undefined}
        />
        <StatCard
          label="Current Step"
          value={latestJob?.current_step?.replace(/_/g, ' ') ?? '—'}
          color="text-blue-300"
          sub={latestJob ? elapsed(latestJob.started_at, latestJob.completed_at) : undefined}
        />
        <StatCard label="Candidates Tested" value={latestReport?.candidates_tested ?? 0} sub="latest report" />
        <StatCard
          label="Promoted"
          value={latestReport?.candidates_promoted ?? 0}
          color="text-emerald-400"
          sub="to paper trading"
        />
        <StatCard
          label="Flagged"
          value={Number(latestReport?.summary?.candidates_flagged_with_warnings ?? 0)}
          color={Number(latestReport?.summary?.candidates_flagged_with_warnings ?? 0) > 0 ? 'text-yellow-400' : 'text-gray-400'}
          sub="promoted with warnings"
        />
        <StatCard label="Sessions Updated" value={latestReport?.paper_sessions_updated ?? 0} sub="this run" />
        <StatCard
          label="Degraded"
          value={latestReport?.degraded_strategies ?? 0}
          color={(latestReport?.degraded_strategies ?? 0) > 0 ? 'text-red-400' : 'text-gray-400'}
          sub="paper sessions"
        />
        <StatCard
          label="Pending Reviews"
          value={pendingRecs.length}
          color={pendingRecs.length > 0 ? 'text-yellow-400' : 'text-gray-400'}
          sub="recommendations"
        />
      </div>

      {/* Shadow / live-readiness stats row */}
      <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-7 gap-2 mb-6">
        <StatCard
          label="Paper Gate Passed"
          value={summaryNum(latestReport?.summary, 'paper_gate_passed')}
          color="text-emerald-400"
          sub="→ shadow eligible"
        />
        <StatCard
          label="Paper Gate Failed"
          value={summaryNum(latestReport?.summary, 'paper_gate_failed')}
          color="text-gray-400"
        />
        <StatCard
          label="Shadow Created"
          value={summaryNum(latestReport?.summary, 'shadow_sessions_created')}
          color="text-cyan-400"
          sub="this run"
        />
        <StatCard
          label="Shadow Updated"
          value={summaryNum(latestReport?.summary, 'shadow_sessions_updated')}
          color="text-cyan-400"
          sub="active sessions"
        />
        <StatCard
          label="Live Readiness Approved"
          value={summaryNum(latestReport?.summary, 'live_readiness_approved')}
          color="text-emerald-400"
          sub="rules passed"
        />
        <StatCard
          label="Live Readiness Blocked"
          value={summaryNum(latestReport?.summary, 'live_readiness_blocked')}
          color="text-gray-400"
        />
        <StatCard
          label="Awaiting Sign-off"
          value={summaryNum(latestReport?.summary, 'awaiting_operator_signoff')}
          color={summaryNum(latestReport?.summary, 'awaiting_operator_signoff') > 0 ? 'text-yellow-400' : 'text-gray-400'}
          sub="live-ready strategies"
        />
      </div>

      {/* Tabs */}
      <div className="flex gap-1 mb-4 border-b border-gray-800">
        {TABS.map(tab => (
          <button
            key={tab.id}
            onClick={() => setActiveTab(tab.id)}
            className={`text-xs px-3 py-1.5 -mb-px border-b transition-colors ${
              activeTab === tab.id
                ? 'border-blue-500 text-blue-300'
                : 'border-transparent text-gray-500 hover:text-gray-300'
            }`}
          >
            {tab.label}
          </button>
        ))}
      </div>

      {/* ── Tab: Overview ─────────────────────────────────────────────────────── */}
      {activeTab === 'overview' && (
        <div className="space-y-6">
          {status?.cycle_status_summary && (
            <div className={`rounded p-3 text-sm border ${
              status.ibkr_gateway && !(status.ibkr_gateway.reachable && status.ibkr_gateway.authenticated)
                ? 'bg-orange-950/20 border-orange-900/40 text-orange-300'
                : 'bg-gray-900 border-gray-800/60 text-gray-300'
            }`}>
              {status.cycle_status_summary}
            </div>
          )}
          <div>
            <SectionHeader title="IBKR Gateway" />
            <div className="bg-gray-900 border border-gray-800/60 rounded p-4">
              {status?.ibkr_gateway ? (
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-sm">
                  <div>
                    <div className="text-gray-500 text-xs mb-0.5">Reachable</div>
                    <div className={status.ibkr_gateway.reachable ? 'text-emerald-400' : 'text-red-400'}>
                      {status.ibkr_gateway.reachable ? 'Yes' : 'No'}
                    </div>
                  </div>
                  <div>
                    <div className="text-gray-500 text-xs mb-0.5">Authenticated</div>
                    <div className={status.ibkr_gateway.authenticated ? 'text-emerald-400' : 'text-red-400'}>
                      {status.ibkr_gateway.authenticated ? 'Yes' : 'No'}
                    </div>
                  </div>
                  <div>
                    <div className="text-gray-500 text-xs mb-0.5">Order submission</div>
                    <div className={status.ibkr_gateway.order_submission_available ? 'text-emerald-400' : 'text-gray-500'}>
                      {status.ibkr_gateway.order_submission_available ? 'Available' : 'Unavailable'}
                    </div>
                  </div>
                  <div>
                    <div className="text-gray-500 text-xs mb-0.5">Last checked</div>
                    <div className="text-gray-300 font-mono text-xs">
                      {new Date(status.ibkr_gateway.snapshot_at).toLocaleString()}
                    </div>
                  </div>
                  {status.ibkr_gateway.reconnect_attempts != null && (
                    <div>
                      <div className="text-gray-500 text-xs mb-0.5">Reconnect attempts</div>
                      <div className="text-gray-300">{status.ibkr_gateway.reconnect_attempts}</div>
                    </div>
                  )}
                  {status.ibkr_gateway.error && (
                    <div className="col-span-2 sm:col-span-4">
                      <div className="text-gray-500 text-xs mb-0.5">Last error</div>
                      <div className="text-red-400 text-xs font-mono">{status.ibkr_gateway.error}</div>
                    </div>
                  )}
                </div>
              ) : (
                <p className="text-gray-600 text-sm">No IBKR health check has run yet.</p>
              )}
            </div>
          </div>
          <div>
            <SectionHeader title="Needs Your Attention" badge={pendingRecs.length || undefined} />
            {pendingRecs.length === 0 ? (
              <div className="bg-gray-900 border border-emerald-900/30 rounded p-3 text-sm text-emerald-400/90">
                ✓ Nothing requires approval right now — the system is operating within its guardrails.
              </div>
            ) : (
              <div className="space-y-2">
                {pendingRecs.slice(0, 5).map(rec => (
                  <RecommendationCard
                    key={rec.id}
                    rec={rec}
                    onReview={handleReview}
                    onOpenTimeline={setTimelineCandidate}
                  />
                ))}
                {pendingRecs.length > 5 && (
                  <button
                    onClick={() => setActiveTab('recommendations')}
                    className="text-xs text-blue-500 hover:text-blue-400 underline"
                  >
                    View all {pendingRecs.length} pending in Recommendations →
                  </button>
                )}
              </div>
            )}
          </div>
          <div>
            <SectionHeader title="Scheduler" />
            <SchedulerCard
              config={schedule}
              onToggle={handleScheduleToggle}
              onTrigger={handleScheduleTrigger}
              onTimeChange={handleScheduleTimeChange}
              loading={loading}
            />
          </div>
          <div>
            <SectionHeader title="Current Pipeline Progress" />
            <PipelineProgress job={latestJob} isRunning={isRunning} />
          </div>
          {latestReport && (
            <div>
              <SectionHeader title="Latest Report" badge={latestReport.report_date} />
              <ReportCard report={latestReport} />
            </div>
          )}
          {latestReport && (latestReport.error_log?.length ?? 0) > 0 && (
            <div>
              <SectionHeader title="Error Log" badge={latestReport.error_log.length} />
              <div className="bg-gray-900 border border-red-900/40 rounded p-3 space-y-1">
                {latestReport.error_log.map((e, i) => (
                  <div key={i} className="text-red-400 text-xs font-mono">{e}</div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* ── Tab: Jobs ─────────────────────────────────────────────────────────── */}
      {activeTab === 'jobs' && (
        <div className="space-y-3">
          {jobs.length === 0 && (
            <p className="text-gray-600 text-sm">No pipeline runs yet. Wait for the scheduled cycle, or use &quot;Run Now (Manual)&quot; above.</p>
          )}
          {jobs.map(job => (
            <div
              key={job.id}
              className="bg-gray-900 border border-gray-800/60 rounded p-4 cursor-pointer hover:border-gray-700 transition-colors"
              onClick={() => { setSelectedJob(job); fetchJobDetail(job.id) }}
            >
              <div className="flex items-center justify-between mb-2">
                <div className="flex items-center gap-2 flex-wrap">
                  <StatusBadge status={job.status} />
                  {job.dry_run === 1 && <DryRunBadge />}
                  <span className="text-gray-300 text-xs font-mono">{job.id.slice(0, 8)}</span>
                  {(job.status === 'failed' || job.status === 'timeout' || job.status === 'stale') && (
                    <button
                      onClick={e => { e.stopPropagation(); handleResume(job.id) }}
                      disabled={isRunning || loading}
                      className="text-xs px-2 py-0.5 rounded bg-yellow-900/40 text-yellow-400 hover:bg-yellow-900/60 transition-colors disabled:opacity-40"
                    >
                      Retry
                    </button>
                  )}
                </div>
                <div className="text-gray-500 text-xs">{fmtTime(job.started_at)}</div>
              </div>
              <div className="flex items-center gap-4 text-xs text-gray-500 flex-wrap">
                <span>Steps {job.completed_steps}/{job.total_steps}</span>
                <span>Duration: {elapsed(job.started_at, job.completed_at)}</span>
                {job.current_step && <span>Step: {job.current_step.replace(/_/g, ' ')}</span>}
                {job.last_heartbeat && job.status === 'running' && (
                  <span className="text-gray-600">Heartbeat: {secondsAgo(job.last_heartbeat)}</span>
                )}
              </div>
              {job.error && (
                <div className="mt-2 text-red-400 text-xs font-mono truncate">{job.error}</div>
              )}
              {job.steps && (
                <div className="mt-3 flex gap-2 flex-wrap">
                  {job.steps.map(step => (
                    <div key={step.id} className="flex items-center gap-1 text-xs text-gray-500">
                      <StepIcon status={step.status} />
                      <span className={step.status === 'completed' ? 'text-gray-400' : step.status === 'running' ? 'text-blue-400' : 'text-gray-600'}>
                        {step.step_name.replace(/_/g, ' ')}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>
      )}

      {/* ── Tab: Recommendations ──────────────────────────────────────────────── */}
      {activeTab === 'recommendations' && (
        <div className="space-y-2">
          {recs.length === 0 && <p className="text-gray-600 text-sm">No recommendations yet.</p>}
          {recs.map(rec => (
            <RecommendationCard
              key={rec.id}
              rec={rec}
              onReview={handleReview}
              onOpenTimeline={setTimelineCandidate}
            />
          ))}
        </div>
      )}

      {/* ── Tab: Reports ──────────────────────────────────────────────────────── */}
      {activeTab === 'reports' && (
        <div className="space-y-4">
          <SectionHeader title="Report History" badge={reports.length} />
          <ReportHistoryPanel reports={reports} />
        </div>
      )}

      {/* ── Tab: Config ───────────────────────────────────────────────────────── */}
      {activeTab === 'config' && (
        <div className="space-y-6">
          {/* Schedule settings */}
          <div>
            <SectionHeader title="Schedule Settings" />
            <SchedulerCard
              config={schedule}
              onToggle={handleScheduleToggle}
              onTrigger={handleScheduleTrigger}
              onTimeChange={handleScheduleTimeChange}
              loading={loading}
            />
          </div>

          {/* Thresholds */}
          <div>
            <SectionHeader title="Promotion Thresholds" />
            <div className="bg-gray-900 border border-gray-800/60 rounded p-4 space-y-4">
              {thresholds ? (
                <>
                  <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
                    {Object.entries(editThresholds).map(([key, val]) => {
                      const defaultVal = thresholds.default_thresholds[key]
                      const isDirty    = val !== thresholds.current_thresholds[key]
                      return (
                        <label key={key} className="flex flex-col gap-1">
                          <span className="text-gray-500 text-xs flex items-center gap-1">
                            {key.replace(/_/g, ' ')}
                            {defaultVal != null && (
                              <span className="text-gray-700">(default: {fmt(defaultVal)})</span>
                            )}
                            {isDirty && <span className="text-yellow-500">●</span>}
                          </span>
                          <input
                            type="number"
                            step="0.01"
                            value={val}
                            onChange={e => setEditThresholds(prev => ({ ...prev, [key]: +e.target.value }))}
                            className="bg-gray-800 text-gray-200 text-xs rounded px-2 py-1 border border-gray-700 w-full font-mono"
                          />
                        </label>
                      )
                    })}
                  </div>
                  <div className="flex items-center gap-3">
                    <input
                      placeholder="Reason for change…"
                      value={thresholdReason}
                      onChange={e => setThresholdReason(e.target.value)}
                      className="flex-1 bg-gray-800 text-gray-200 text-xs rounded px-2 py-1.5 border border-gray-700"
                    />
                    <button
                      onClick={handleSaveThresholds}
                      disabled={savingThresholds}
                      className="text-xs px-3 py-1.5 rounded bg-blue-700 text-white hover:bg-blue-600 font-medium transition-colors disabled:opacity-40"
                    >
                      {savingThresholds ? 'Saving…' : 'Save Thresholds'}
                    </button>
                    <button
                      onClick={() => setEditThresholds(thresholds.current_thresholds)}
                      className="text-xs px-3 py-1.5 rounded bg-gray-800 text-gray-400 hover:text-gray-200 transition-colors"
                    >
                      Reset
                    </button>
                  </div>
                </>
              ) : (
                <div className="text-gray-600 text-xs">Loading thresholds…</div>
              )}
            </div>
          </div>

          {/* Threshold history */}
          <div>
            <SectionHeader title="Threshold Change History" badge={thresholdHistory.length} />
            <ThresholdHistoryPanel history={thresholdHistory} />
          </div>
        </div>
      )}

      {/* ── Job detail modal ───────────────────────────────────────────────────── */}
      {selectedJob && (
        <JobDetailModal
          job={selectedJob}
          isRunning={isRunning}
          loading={loading}
          onClose={() => setSelectedJob(null)}
          onResume={handleResume}
        />
      )}

      {/* ── Candidate timeline drawer ──────────────────────────────────────────── */}
      {timelineCandidate && (
        <CandidateTimelineDrawer
          candidateId={timelineCandidate.id}
          name={timelineCandidate.name}
          onClose={() => setTimelineCandidate(null)}
        />
      )}
    </div>
  )
}
