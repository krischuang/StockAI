'use client'

import { useState, useEffect, useCallback, Suspense } from 'react'
import { useSearchParams } from 'next/navigation'
import { GroupTabs } from '@/components/GroupTabs'
import { TRADING_TABS } from '@/lib/navGroups'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

// ── Types ──────────────────────────────────────────────────────────────────────

interface PaperSession {
  id: string
  strategy_candidate_id: string
  candidate_name: string | null
  candidate_universe: string | null
  status: string
  started_at: string
  ended_at: string | null
  initial_cash: number
  current_cash: number
  current_equity: number
  realized_pnl: number
  unrealized_pnl: number
  total_return: number
  max_drawdown: number
  sharpe: number
  win_rate: number
  profit_factor: number
  total_trades: number
  avg_trade_return: number
  avg_holding_days: number
  degradation: 'OK' | 'WATCH' | 'DEGRADED'
  last_step_at: string | null
  last_error: string
  notes: string | null
  has_warnings?: number
  origin_classification?: string | null
  warning_reasons?: string[] | string | null
}

interface StepMessage {
  type: 'error' | 'info' | 'ok'
  text: string
}

interface Candidate {
  id: string
  name: string
  universe: string
  template: string
  status: string
  sharpe: number | null
  cagr: number | null
  max_drawdown: number | null
  profit_factor: number | null
  win_rate: number | null
  num_trades: number | null
  ranking_score: number | null
}

interface Position {
  id: string
  symbol: string
  quantity: number
  avg_entry_price: number
  current_price: number
  market_value: number
  unrealized_pnl: number
  realized_pnl: number
  status: string
  opened_at: string
}

interface Order {
  id: string
  symbol: string
  side: string
  order_type: string
  quantity: number
  requested_price: number
  filled_price: number | null
  status: string
  reject_reason: string | null
  simulated_fee: number
  simulated_slippage: number
  created_at: string
}

interface Signal {
  id: string
  symbol: string
  signal_date: string
  signal_type: string
  signal_strength: number
  reason: string | null
}

interface Trade {
  id: string
  symbol: string
  quantity: number
  entry_price: number
  exit_price: number
  gross_pnl: number
  net_pnl: number
  return_pct: number
  holding_days: number
  exit_reason: string | null
  exit_time: string
}

interface EquityPoint { date: string; equity: number; cash: number; drawdown: number }

interface SessionDetail {
  session: PaperSession
  candidate: Candidate | null
  positions: Position[]
  recent_signals: Signal[]
  recent_orders: Order[]
  recent_trades: Trade[]
  equity_curve: EquityPoint[]
}

interface Stats {
  total_sessions: number
  active_sessions: number
  total_paper_equity: number | null
  total_realized_pnl: number | null
  total_unrealized_pnl: number | null
  avg_total_return: number | null
  best_session: PaperSession | null
  worst_session: PaperSession | null
}

// ── Utility helpers ────────────────────────────────────────────────────────────

function fmt(v: number | null | undefined, d = 2): string {
  if (v == null) return '—'
  return v.toFixed(d)
}
function fmtPct(v: number | null | undefined): string {
  if (v == null) return '—'
  return (v >= 0 ? '+' : '') + (v * 100).toFixed(1) + '%'
}
function fmtMoney(v: number | null | undefined): string {
  if (v == null) return '—'
  return '$' + v.toLocaleString('en-US', { minimumFractionDigits: 0, maximumFractionDigits: 0 })
}
function fmtDate(s: string | null): string {
  if (!s) return '—'
  return s.slice(0, 10)
}
function warningReasonsText(reasons: string[] | string | null | undefined): string {
  if (!reasons) return 'flagged with warnings at discovery'
  const list = typeof reasons === 'string' ? (() => { try { return JSON.parse(reasons) } catch { return [] } })() : reasons
  return Array.isArray(list) && list.length ? list.join('; ') : 'flagged with warnings at discovery'
}

// ── Sub-components ─────────────────────────────────────────────────────────────

function StatusBadge({ status }: { status: string }) {
  const map: Record<string, string> = {
    CREATED:   'bg-gray-700 text-gray-300',
    ACTIVE:    'bg-emerald-900/60 text-emerald-300',
    PAUSED:    'bg-yellow-900/60 text-yellow-300',
    COMPLETED: 'bg-blue-900/60 text-blue-300',
    FAILED:    'bg-red-900/60 text-red-400',
  }
  return (
    <span className={`px-2 py-0.5 rounded text-xs font-medium ${map[status] ?? 'bg-gray-700 text-gray-300'}`}>
      {status}
    </span>
  )
}

function DegradationBadge({ d }: { d: string }) {
  const map: Record<string, string> = {
    OK:       'bg-emerald-900/50 text-emerald-400',
    WATCH:    'bg-yellow-900/50 text-yellow-300',
    DEGRADED: 'bg-red-900/60 text-red-400',
  }
  return (
    <span className={`px-2 py-0.5 rounded text-xs font-semibold ${map[d] ?? 'bg-gray-700 text-gray-400'}`}>
      {d}
    </span>
  )
}

function MiniEquity({ data }: { data: EquityPoint[] }) {
  if (!data || data.length < 2) return <div className="text-gray-600 text-xs">no data</div>
  const vals  = data.map(d => d.equity)
  const min   = Math.min(...vals)
  const max   = Math.max(...vals)
  const range = max - min || 1
  const W = 80, H = 28
  const pts = vals.map((v, i) =>
    `${(i / (vals.length - 1)) * W},${H - ((v - min) / range) * H}`
  ).join(' ')
  const isUp = vals[vals.length - 1] >= vals[0]
  return (
    <svg width={W} height={H} className="overflow-visible">
      <polyline points={pts} fill="none" stroke={isUp ? '#10b981' : '#ef4444'} strokeWidth="1.5" />
    </svg>
  )
}

function LargeEquity({ data }: { data: EquityPoint[] }) {
  if (!data || data.length < 2) return <div className="text-gray-500 text-sm">No equity data</div>
  const vals  = data.map(d => d.equity)
  const min   = Math.min(...vals)
  const max   = Math.max(...vals)
  const range = max - min || 1
  const W = 600, H = 140
  const pts = vals.map((v, i) =>
    `${(i / (vals.length - 1)) * W},${H - ((v - min) / range) * H}`
  ).join(' ')
  const isUp = vals[vals.length - 1] >= vals[0]
  const totalRet = (vals[vals.length - 1] / vals[0] - 1) * 100
  return (
    <div>
      <div className="flex items-center gap-3 mb-2">
        <span className="text-xs text-gray-400">Equity</span>
        <span className={`text-sm font-mono font-bold ${totalRet >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>
          {totalRet >= 0 ? '+' : ''}{totalRet.toFixed(1)}%
        </span>
        <span className="text-xs text-gray-500">{data.length} trading days</span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-36 overflow-visible">
        <defs>
          <linearGradient id="pt-eq-grad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={isUp ? '#10b981' : '#ef4444'} stopOpacity="0.15" />
            <stop offset="100%" stopColor={isUp ? '#10b981' : '#ef4444'} stopOpacity="0" />
          </linearGradient>
        </defs>
        <polyline points={pts + ` ${W},${H} 0,${H}`} fill="url(#pt-eq-grad)" stroke="none" />
        <polyline points={pts} fill="none" stroke={isUp ? '#10b981' : '#ef4444'} strokeWidth="1.5" />
      </svg>
    </div>
  )
}

function MetricsCompare({ session, candidate }: { session: PaperSession; candidate: Candidate | null }) {
  const rows = [
    { label: 'Sharpe',     bt: candidate?.sharpe,       paper: session.sharpe,       fmt: (v: number | null) => fmt(v, 2) },
    { label: 'CAGR / Return', bt: candidate?.cagr,      paper: session.total_return, fmt: fmtPct },
    { label: 'Max DD',     bt: candidate?.max_drawdown,  paper: session.max_drawdown, fmt: fmtPct },
    { label: 'Win Rate',   bt: candidate?.win_rate,      paper: session.win_rate,     fmt: fmtPct },
    { label: 'Trades',     bt: candidate?.num_trades,    paper: session.total_trades, fmt: (v: number | null) => v == null ? '—' : String(v) },
  ]
  return (
    <div className="overflow-x-auto">
      <table className="text-xs w-full">
        <thead>
          <tr className="text-gray-500 border-b border-gray-800">
            <th className="text-left py-1 pr-4">Metric</th>
            <th className="text-right py-1 px-3">Backtest</th>
            <th className="text-right py-1 px-3">Paper</th>
            <th className="text-right py-1 px-3">Delta</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(r => {
            const delta = (r.paper != null && r.bt != null) ? r.paper - r.bt : null
            const worse = delta != null && (
              (r.label === 'Max DD' ? delta > 0 : delta < 0)
            )
            return (
              <tr key={r.label} className="border-b border-gray-800/40">
                <td className="py-1 pr-4 text-gray-400">{r.label}</td>
                <td className="py-1 px-3 text-right font-mono text-gray-300">{r.fmt(r.bt ?? null)}</td>
                <td className="py-1 px-3 text-right font-mono text-gray-100">{r.fmt(r.paper)}</td>
                <td className={`py-1 px-3 text-right font-mono ${
                  delta == null ? 'text-gray-500'
                  : worse       ? 'text-red-400'
                  :               'text-emerald-400'
                }`}>
                  {delta == null ? '—' : (delta >= 0 ? '+' : '') + (
                    r.label === 'Trades' ? String(Math.round(delta))
                    : r.label.includes('Sharpe') ? delta.toFixed(2)
                    : fmtPct(delta)
                  )}
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

function SessionDetail({ detail, onRunStep }: {
  detail: SessionDetail
  onRunStep: () => void
}) {
  const { session, candidate, positions, recent_signals, recent_orders, recent_trades, equity_curve } = detail
  const [subtab, setSubtab] = useState<'trades' | 'orders' | 'signals'>('trades')
  const openPositions = positions.filter(p => p.status === 'OPEN')

  return (
    <div className="bg-gray-900 border border-gray-800 rounded-lg p-4 space-y-5">
      {/* Last step error — shown when the most recent step failed */}
      {session.last_error && (
        <div className="bg-red-900/30 border border-red-800 rounded px-3 py-2 text-xs text-red-300">
          <span className="font-semibold">Last step error:</span> {session.last_error}
        </div>
      )}

      {/* Flagged at discovery — auto-promoted with warnings, not blocked */}
      {!!session.has_warnings && (
        <div className="bg-yellow-900/20 border border-yellow-800/50 rounded px-3 py-2 text-xs text-yellow-300">
          <span className="font-semibold">⚠ Auto-promoted with warnings:</span>{' '}
          {warningReasonsText(session.warning_reasons)}
        </div>
      )}

      {/* Actions */}
      <div className="flex items-center gap-2">
        {session.status === 'ACTIVE' && (
          <button
            onClick={onRunStep}
            className="px-3 py-1.5 bg-emerald-700 hover:bg-emerald-600 text-white rounded text-xs font-medium"
          >
            ▷ Run Step
          </button>
        )}
        {session.degradation !== 'OK' && (
          <div className={`flex items-center gap-1.5 text-xs px-3 py-1.5 rounded ${
            session.degradation === 'DEGRADED'
              ? 'bg-red-900/30 text-red-400 border border-red-800'
              : 'bg-yellow-900/30 text-yellow-400 border border-yellow-800'
          }`}>
            ⚠ Strategy {session.degradation} vs backtest expectations
          </div>
        )}
      </div>

      {/* Strategy name / universe breadcrumb */}
      {(candidate?.name || candidate?.universe) && (
        <div className="text-xs text-gray-400">
          <span className="font-medium text-gray-200">{candidate.name}</span>
          {candidate.universe && <span className="text-gray-600"> · {candidate.universe}</span>}
        </div>
      )}

      {/* Metrics comparison */}
      <div className="grid grid-cols-2 gap-4">
        <div>
          <div className="text-xs text-gray-500 mb-2">Backtest vs Paper Trading</div>
          <MetricsCompare session={session} candidate={candidate} />
        </div>
        <div className="space-y-2 text-xs">
          <div className="text-gray-500 mb-1">Session details</div>
          {[
            ['Initial Cash', fmtMoney(session.initial_cash)],
            ['Current Cash', fmtMoney(session.current_cash)],
            ['Current Equity', fmtMoney(session.current_equity)],
            ['Realized PnL', fmtMoney(session.realized_pnl)],
            ['Unrealized PnL', fmtMoney(session.unrealized_pnl)],
            ['Avg Trade Return', fmtPct(session.avg_trade_return)],
            ['Avg Holding Days', fmt(session.avg_holding_days, 1) + 'd'],
            ['Profit Factor', session.profit_factor > 99 ? '>99.9' : fmt(session.profit_factor)],
            ['Last Step', fmtDate(session.last_step_at)],
            ['Started', fmtDate(session.started_at)],
          ].map(([k, v]) => (
            <div key={k} className="flex justify-between">
              <span className="text-gray-500">{k}</span>
              <span className="text-gray-200 font-mono">{v}</span>
            </div>
          ))}
        </div>
      </div>

      {/* Equity curve */}
      <LargeEquity data={equity_curve} />

      {/* Open positions */}
      {openPositions.length > 0 && (
        <div>
          <div className="text-xs text-gray-500 mb-2">Open Positions ({openPositions.length})</div>
          <table className="text-xs w-full">
            <thead>
              <tr className="text-gray-500 border-b border-gray-800">
                <th className="text-left py-1">Symbol</th>
                <th className="text-right py-1 px-2">Qty</th>
                <th className="text-right py-1 px-2">Entry</th>
                <th className="text-right py-1 px-2">Current</th>
                <th className="text-right py-1 px-2">Value</th>
                <th className="text-right py-1 px-2">Unrealised</th>
                <th className="text-right py-1 px-2">Opened</th>
              </tr>
            </thead>
            <tbody>
              {openPositions.map(p => (
                <tr key={p.id} className="border-b border-gray-800/40">
                  <td className="py-1 font-mono text-gray-200">{p.symbol}</td>
                  <td className="py-1 px-2 text-right font-mono text-gray-300">{fmt(p.quantity, 0)}</td>
                  <td className="py-1 px-2 text-right font-mono text-gray-300">${fmt(p.avg_entry_price)}</td>
                  <td className="py-1 px-2 text-right font-mono text-gray-300">${fmt(p.current_price)}</td>
                  <td className="py-1 px-2 text-right font-mono text-gray-300">{fmtMoney(p.market_value)}</td>
                  <td className={`py-1 px-2 text-right font-mono ${p.unrealized_pnl >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>
                    {fmtMoney(p.unrealized_pnl)}
                  </td>
                  <td className="py-1 px-2 text-right text-gray-500">{fmtDate(p.opened_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Trades / Orders / Signals tabs */}
      <div>
        <div className="flex gap-1 mb-3 bg-gray-950 rounded p-1 w-fit border border-gray-800">
          {(['trades', 'orders', 'signals'] as const).map(t => (
            <button key={t} onClick={() => setSubtab(t)}
              className={`px-3 py-1 rounded text-xs font-medium transition ${subtab === t ? 'bg-blue-600 text-white' : 'text-gray-400 hover:text-gray-200'}`}>
              {t.charAt(0).toUpperCase() + t.slice(1)} {
                t === 'trades'  ? `(${recent_trades.length})`
                : t === 'orders'  ? `(${recent_orders.length})`
                : `(${recent_signals.length})`
              }
            </button>
          ))}
        </div>

        {subtab === 'trades' && (
          <table className="text-xs w-full">
            <thead><tr className="text-gray-500 border-b border-gray-800">
              <th className="text-left py-1">Symbol</th>
              <th className="text-right py-1 px-2">Qty</th>
              <th className="text-right py-1 px-2">Entry</th>
              <th className="text-right py-1 px-2">Exit</th>
              <th className="text-right py-1 px-2">Net PnL</th>
              <th className="text-right py-1 px-2">Return</th>
              <th className="text-right py-1 px-2">Hold</th>
              <th className="text-left py-1 px-2">Reason</th>
            </tr></thead>
            <tbody>
              {recent_trades.map(t => (
                <tr key={t.id} className="border-b border-gray-800/40">
                  <td className="py-1 font-mono text-gray-200">{t.symbol}</td>
                  <td className="py-1 px-2 text-right font-mono text-gray-300">{fmt(t.quantity, 0)}</td>
                  <td className="py-1 px-2 text-right font-mono text-gray-300">${fmt(t.entry_price)}</td>
                  <td className="py-1 px-2 text-right font-mono text-gray-300">${fmt(t.exit_price)}</td>
                  <td className={`py-1 px-2 text-right font-mono ${t.net_pnl >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>
                    {fmtMoney(t.net_pnl)}
                  </td>
                  <td className={`py-1 px-2 text-right font-mono ${t.return_pct >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>
                    {fmtPct(t.return_pct)}
                  </td>
                  <td className="py-1 px-2 text-right text-gray-500">{t.holding_days}d</td>
                  <td className="py-1 px-2 text-gray-500 truncate max-w-[160px]">{t.exit_reason ?? '—'}</td>
                </tr>
              ))}
              {!recent_trades.length && <tr><td colSpan={8} className="py-4 text-center text-gray-600">No completed trades yet</td></tr>}
            </tbody>
          </table>
        )}

        {subtab === 'orders' && (
          <table className="text-xs w-full">
            <thead><tr className="text-gray-500 border-b border-gray-800">
              <th className="text-left py-1">Symbol</th>
              <th className="text-left py-1 px-2">Side</th>
              <th className="text-right py-1 px-2">Qty</th>
              <th className="text-right py-1 px-2">Req Price</th>
              <th className="text-right py-1 px-2">Fill</th>
              <th className="text-left py-1 px-2">Status</th>
              <th className="text-right py-1 px-2">Fee</th>
              <th className="text-left py-1 px-2">Reason</th>
            </tr></thead>
            <tbody>
              {recent_orders.map(o => (
                <tr key={o.id} className="border-b border-gray-800/40">
                  <td className="py-1 font-mono text-gray-200">{o.symbol}</td>
                  <td className={`py-1 px-2 font-medium ${o.side === 'BUY' ? 'text-emerald-400' : 'text-red-400'}`}>{o.side}</td>
                  <td className="py-1 px-2 text-right font-mono text-gray-300">{fmt(o.quantity, 2)}</td>
                  <td className="py-1 px-2 text-right font-mono text-gray-300">${fmt(o.requested_price)}</td>
                  <td className="py-1 px-2 text-right font-mono text-gray-300">{o.filled_price ? '$' + fmt(o.filled_price) : '—'}</td>
                  <td className="py-1 px-2">
                    <span className={`text-xs ${o.status === 'FILLED' ? 'text-emerald-400' : o.status === 'REJECTED' ? 'text-red-400' : 'text-gray-400'}`}>
                      {o.status}
                    </span>
                  </td>
                  <td className="py-1 px-2 text-right text-gray-400 font-mono">{fmtMoney(o.simulated_fee)}</td>
                  <td className="py-1 px-2 text-gray-500 text-xs truncate max-w-[140px]">{o.reject_reason ?? ''}</td>
                </tr>
              ))}
              {!recent_orders.length && <tr><td colSpan={8} className="py-4 text-center text-gray-600">No orders yet</td></tr>}
            </tbody>
          </table>
        )}

        {subtab === 'signals' && (
          <table className="text-xs w-full">
            <thead><tr className="text-gray-500 border-b border-gray-800">
              <th className="text-left py-1">Date</th>
              <th className="text-left py-1 px-2">Symbol</th>
              <th className="text-left py-1 px-2">Type</th>
              <th className="text-right py-1 px-2">Strength</th>
              <th className="text-left py-1 px-2">Reason</th>
            </tr></thead>
            <tbody>
              {recent_signals.map(s => (
                <tr key={s.id} className="border-b border-gray-800/40">
                  <td className="py-1 text-gray-500">{s.signal_date}</td>
                  <td className="py-1 px-2 font-mono text-gray-200">{s.symbol}</td>
                  <td className={`py-1 px-2 font-medium ${s.signal_type === 'BUY' ? 'text-emerald-400' : 'text-red-400'}`}>{s.signal_type}</td>
                  <td className="py-1 px-2 text-right text-gray-400">{fmt(s.signal_strength)}</td>
                  <td className="py-1 px-2 text-gray-500 text-xs truncate max-w-[200px]">{s.reason ?? '—'}</td>
                </tr>
              ))}
              {!recent_signals.length && <tr><td colSpan={5} className="py-4 text-center text-gray-600">No signals yet — run a step</td></tr>}
            </tbody>
          </table>
        )}
      </div>
    </div>
  )
}

// ── Start Session Modal ────────────────────────────────────────────────────────

function StartSessionModal({ onClose, onStart, preselectedId }: {
  onClose: () => void
  onStart: (cfg: Record<string, unknown>) => void
  preselectedId: string | null
}) {
  const [candidates, setCandidates] = useState<Candidate[]>([])
  const [candidateId, setCandidateId] = useState(preselectedId ?? '')
  const [initialCash, setInitialCash] = useState(100000)
  const [feeRate, setFeeRate]         = useState(0.0005)
  const [slipRate, setSlipRate]       = useState(0.001)
  const [maxPos, setMaxPos]           = useState(10)
  const [maxPct, setMaxPct]           = useState(0.10)
  const [notes, setNotes]             = useState('')
  const [loading, setLoading]         = useState(true)

  useEffect(() => {
    fetch(`${API}/api/strategy-discovery/candidates?passed_only=true&limit=200`)
      .then(r => r.json())
      .then((rows: Candidate[]) => {
        const eligible = rows.filter(
          c => c.status === 'PAPER_TRADING_CANDIDATE' || c.status === 'PAPER_TRADING'
        )
        setCandidates(eligible)
        if (!candidateId && eligible.length) setCandidateId(eligible[0].id)
      })
      .catch(() => {})
      .finally(() => setLoading(false))
  }, [candidateId])

  return (
    <div className="fixed inset-0 bg-black/70 z-50 flex items-center justify-center" onClick={onClose}>
      <div className="bg-gray-900 border border-gray-700 rounded-xl p-6 w-[500px] space-y-4"
           onClick={e => e.stopPropagation()}>
        <div className="text-white font-semibold text-sm">Start Paper Trading Session</div>

        <div>
          <label className="text-xs text-gray-400 block mb-1">Strategy Candidate</label>
          {loading ? (
            <div className="text-gray-500 text-xs">Loading candidates…</div>
          ) : candidates.length === 0 ? (
            <div className="text-yellow-400 text-xs">
              No PAPER_TRADING_CANDIDATE strategies available. Run Strategy Discovery first.
            </div>
          ) : (
            <select
              value={candidateId}
              onChange={e => setCandidateId(e.target.value)}
              className="bg-gray-800 border border-gray-700 rounded px-3 py-1.5 text-sm text-white w-full"
            >
              {candidates.map(c => (
                <option key={c.id} value={c.id}>
                  {c.name} — {c.universe} [{c.status}]
                </option>
              ))}
            </select>
          )}
        </div>

        <div className="grid grid-cols-2 gap-3">
          {[
            { label: 'Initial Cash ($)', val: initialCash, set: setInitialCash, step: 10000, min: 1000 },
            { label: 'Max Open Positions', val: maxPos, set: setMaxPos, step: 1, min: 1 },
          ].map(({ label, val, set, step, min }) => (
            <div key={label}>
              <label className="text-xs text-gray-400 block mb-1">{label}</label>
              <input type="number" min={min} step={step} value={val}
                onChange={e => set(Number(e.target.value))}
                className="bg-gray-800 border border-gray-700 rounded px-3 py-1.5 text-xs text-white w-full" />
            </div>
          ))}
        </div>

        <div className="grid grid-cols-3 gap-3">
          {[
            { label: 'Fee Rate', val: feeRate, set: setFeeRate, step: 0.0001 },
            { label: 'Slippage Rate', val: slipRate, set: setSlipRate, step: 0.0001 },
            { label: 'Max Position %', val: maxPct, set: setMaxPct, step: 0.01 },
          ].map(({ label, val, set, step }) => (
            <div key={label}>
              <label className="text-xs text-gray-400 block mb-1">{label}</label>
              <input type="number" step={step} value={val}
                onChange={e => set(Number(e.target.value))}
                className="bg-gray-800 border border-gray-700 rounded px-3 py-1.5 text-xs text-white w-full" />
            </div>
          ))}
        </div>

        <div>
          <label className="text-xs text-gray-400 block mb-1">Notes (optional)</label>
          <input type="text" value={notes} onChange={e => setNotes(e.target.value)}
            placeholder="e.g. testing RSI strategy on FAANG"
            className="bg-gray-800 border border-gray-700 rounded px-3 py-1.5 text-xs text-white w-full" />
        </div>

        <div className="flex gap-3 pt-1">
          <button
            onClick={() => onStart({
              strategy_candidate_id: candidateId,
              initial_cash:    initialCash,
              fee_rate:        feeRate,
              slippage_rate:   slipRate,
              max_open_positions: maxPos,
              max_position_pct:   maxPct,
              notes,
            })}
            disabled={!candidateId || candidates.length === 0}
            className="flex-1 bg-emerald-600 hover:bg-emerald-700 disabled:opacity-40 text-white rounded-lg py-2 text-sm font-medium"
          >
            Start Session
          </button>
          <button onClick={onClose}
            className="px-4 py-2 text-sm text-gray-400 hover:text-white rounded-lg border border-gray-700">
            Cancel
          </button>
        </div>
      </div>
    </div>
  )
}

// ── Main page ──────────────────────────────────────────────────────────────────

function PaperTradingPageInner() {
  const searchParams   = useSearchParams()
  const preselectedId  = searchParams.get('candidate')

  const [sessions,   setSessions]   = useState<PaperSession[]>([])
  const [stats,      setStats]      = useState<Stats | null>(null)
  const [detail,     setDetail]     = useState<SessionDetail | null>(null)
  const [expanded,   setExpanded]   = useState<string | null>(null)
  const [showModal,  setShowModal]  = useState(!!preselectedId)
  const [loading,    setLoading]    = useState(false)
  const [stepLoading, setStepLoading]     = useState<string | null>(null)
  const [stepMessages, setStepMessages]   = useState<Record<string, StepMessage>>({})
  const [runAllLoading, setRunAllLoading] = useState(false)
  const [runAllMsg, setRunAllMsg]         = useState<string | null>(null)
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null)

  const fetchAll = useCallback(async () => {
    try {
      const [sessRes, statsRes] = await Promise.all([
        fetch(`${API}/api/paper-trading/sessions?limit=50`),
        fetch(`${API}/api/paper-trading/stats`),
      ])
      setSessions(await sessRes.json())
      setStats(await statsRes.json())
    } catch { /* silent */ }
  }, [])

  useEffect(() => { fetchAll() }, [fetchAll])

  const fetchDetail = useCallback(async (sessionId: string) => {
    try {
      const res = await fetch(`${API}/api/paper-trading/sessions/${sessionId}`)
      setDetail(await res.json())
    } catch { /* silent */ }
  }, [])

  useEffect(() => {
    if (expanded) fetchDetail(expanded)
  }, [expanded, fetchDetail])

  const startSession = async (cfg: Record<string, unknown>) => {
    setShowModal(false)
    setLoading(true)
    try {
      await fetch(`${API}/api/paper-trading/sessions`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(cfg),
      })
      await fetchAll()
    } finally { setLoading(false) }
  }

  const runStep = async (sessionId: string) => {
    setStepLoading(sessionId)
    try {
      const res = await fetch(
        `${API}/api/paper-trading/sessions/${sessionId}/run-step`,
        { method: 'POST' },
      )
      const body = await res.json().catch(() => null)

      if (res.status === 409) {
        // Already ran for this date — informational
        const date = body?.detail?.date ?? 'today'
        setStepMessages(prev => ({
          ...prev,
          [sessionId]: { type: 'info', text: `Already ran for ${date} — no duplicate step needed` },
        }))
      } else if (!res.ok) {
        // Hard failure — show the error and refresh so last_error appears in the row
        const detail = body?.detail
        const msg = (typeof detail === 'object' && detail?.error)
          ? detail.error + (detail.detail ? ` — ${detail.detail}` : '')
          : (typeof detail === 'string' ? detail : `Step failed (HTTP ${res.status})`)
        setStepMessages(prev => ({ ...prev, [sessionId]: { type: 'error', text: msg } }))
        await fetchAll()
        if (expanded === sessionId) await fetchDetail(sessionId)
      } else {
        // Success — clear any previous error and show what happened
        const signals = body?.signals ?? 0
        const trades  = body?.trades  ?? 0
        const date    = body?.date    ?? '?'
        const msg = signals === 0
          ? `Step complete (${date}) — 0 signals, watching market`
          : `Step complete (${date}) — ${signals} signal${signals !== 1 ? 's' : ''}, ${trades} trade${trades !== 1 ? 's' : ''}`
        setStepMessages(prev => ({ ...prev, [sessionId]: { type: 'ok', text: msg } }))
        await fetchAll()
        if (expanded === sessionId) await fetchDetail(sessionId)
      }
    } finally {
      setStepLoading(null)
    }
  }

  const updateStatus = async (sessionId: string, status: string) => {
    await fetch(`${API}/api/paper-trading/sessions/${sessionId}/status`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ status }),
    })
    await fetchAll()
  }

  const runAll = async () => {
    setRunAllLoading(true)
    setRunAllMsg(null)
    try {
      const res  = await fetch(`${API}/api/paper-trading/run-all`, { method: 'POST' })
      const body = await res.json().catch(() => null)
      if (body) {
        const { stepped = 0, skipped = 0, errors = 0, total = 0 } = body
        const parts = []
        if (stepped)  parts.push(`${stepped} stepped`)
        if (skipped)  parts.push(`${skipped} already ran`)
        if (errors)   parts.push(`${errors} error${errors !== 1 ? 's' : ''}`)
        setRunAllMsg(total === 0 ? 'No active sessions' : parts.join(' · '))
      }
      await fetchAll()
    } finally {
      setRunAllLoading(false)
    }
  }

  const deleteSession = async (sessionId: string) => {
    await fetch(`${API}/api/paper-trading/sessions/${sessionId}`, { method: 'DELETE' })
    if (expanded === sessionId) { setExpanded(null); setDetail(null) }
    setStepMessages(prev => { const n = {...prev}; delete n[sessionId]; return n })
    setConfirmDelete(null)
    await fetchAll()
  }

  const toggleExpand = (id: string) => {
    if (expanded === id) { setExpanded(null); setDetail(null) }
    else setExpanded(id)
  }

  return (
    <div className="min-h-screen bg-gray-950 text-white p-6">
      <GroupTabs tabs={TRADING_TABS} />
      {showModal && (
        <StartSessionModal
          onClose={() => setShowModal(false)}
          onStart={startSession}
          preselectedId={preselectedId}
        />
      )}

      {/* Header */}
      <div className="flex items-start justify-between mb-6">
        <div>
          <h1 className="text-xl font-bold">Paper Trading Simulation</h1>
          <p className="text-gray-500 text-sm mt-0.5">
            Forward simulation of strategy candidates — no broker execution
          </p>
        </div>
        <div className="flex items-center gap-2">
          {runAllMsg && (
            <span className="text-xs text-gray-400 bg-gray-900 border border-gray-700 rounded px-3 py-2">
              {runAllMsg}
            </span>
          )}
          <button
            onClick={runAll}
            disabled={runAllLoading || sessions.filter(s => s.status === 'ACTIVE').length === 0}
            className="bg-gray-800 hover:bg-gray-700 disabled:opacity-40 text-gray-300 rounded-lg px-4 py-2 text-sm font-medium border border-gray-700"
          >
            {runAllLoading ? '…' : '▷▷ Run All Active'}
          </button>
          <button onClick={() => setShowModal(true)} disabled={loading}
            className="bg-emerald-600 hover:bg-emerald-700 disabled:opacity-50 text-white rounded-lg px-4 py-2 text-sm font-medium">
            + New Session
          </button>
        </div>
      </div>

      {/* Stats bar */}
      {stats && (
        <div className="grid grid-cols-6 gap-3 mb-6">
          {[
            { label: 'Total Sessions',    value: String(stats.total_sessions ?? 0) },
            { label: 'Active Sessions',   value: String(stats.active_sessions ?? 0), color: 'text-emerald-400' },
            { label: 'Total Paper Equity', value: fmtMoney(stats.total_paper_equity) },
            { label: 'Realised PnL',       value: fmtMoney(stats.total_realized_pnl),
              color: (stats.total_realized_pnl ?? 0) >= 0 ? 'text-emerald-400' : 'text-red-400' },
            { label: 'Unrealised PnL',     value: fmtMoney(stats.total_unrealized_pnl),
              color: (stats.total_unrealized_pnl ?? 0) >= 0 ? 'text-emerald-400' : 'text-red-400' },
            { label: 'Avg Return',         value: fmtPct(stats.avg_total_return),
              color: (stats.avg_total_return ?? 0) >= 0 ? 'text-emerald-400' : 'text-red-400' },
          ].map(({ label, value, color }) => (
            <div key={label} className="bg-gray-900 rounded-lg p-3 border border-gray-800">
              <div className="text-gray-500 text-xs">{label}</div>
              <div className={`text-lg font-bold font-mono mt-0.5 ${color ?? 'text-white'}`}>{value}</div>
            </div>
          ))}
        </div>
      )}

      {/* Sessions table */}
      {sessions.length === 0 ? (
        <div className="text-center py-20 text-gray-500">
          {loading ? 'Loading…' : 'No paper trading sessions yet — start one above.'}
        </div>
      ) : (
        <div className="space-y-1">
          {/* Column headers */}
          <div className="grid grid-cols-[2fr_80px_80px_90px_80px_80px_80px_70px_55px_90px_80px_120px] gap-2 px-3 py-1 text-xs text-gray-500 font-medium border-b border-gray-800">
            <span>Strategy</span>
            <span>Status</span>
            <span className="text-right">Equity</span>
            <span className="text-right">Return</span>
            <span className="text-right">Realised</span>
            <span className="text-right">Unrealised</span>
            <span className="text-right">Max DD</span>
            <span className="text-right">Sharpe</span>
            <span className="text-right">Trades</span>
            <span>Degradation</span>
            <span className="text-right">Last Step</span>
            <span className="text-right">Actions</span>
          </div>

          {sessions.map(s => {
            const isOpen = expanded === s.id
            return (
              <div key={s.id}>
                <div
                  onClick={() => toggleExpand(s.id)}
                  className={`grid grid-cols-[2fr_80px_80px_90px_80px_80px_80px_70px_55px_90px_80px_120px] gap-2 px-3 py-2 rounded-lg cursor-pointer text-sm transition ${
                    isOpen ? 'bg-gray-800 border border-gray-700' : 'hover:bg-gray-900 border border-transparent'
                  }`}
                >
                  <div className="self-center min-w-0">
                    <div className="text-white text-xs font-medium truncate flex items-center gap-1.5">
                      {s.candidate_name ?? `Session ${s.id.slice(0, 8)}…`}
                      {!!s.has_warnings && (
                        <span
                          className="text-yellow-400 text-xs shrink-0"
                          title={`Flagged at discovery — ${warningReasonsText(s.warning_reasons)}`}
                        >
                          ⚠
                        </span>
                      )}
                    </div>
                    <div className="text-gray-500 text-xs truncate">
                      {[
                        s.candidate_universe,
                        fmtDate(s.started_at),
                        s.notes || null,
                      ].filter(Boolean).join(' · ')}
                    </div>
                  </div>

                  <div className="self-center"><StatusBadge status={s.status} /></div>

                  <div className="text-right self-center font-mono text-xs text-white">
                    {fmtMoney(s.current_equity)}
                  </div>

                  <div className={`text-right self-center font-mono text-xs ${
                    s.total_return >= 0 ? 'text-emerald-400' : 'text-red-400'
                  }`}>{fmtPct(s.total_return)}</div>

                  <div className={`text-right self-center font-mono text-xs ${
                    s.realized_pnl >= 0 ? 'text-emerald-400' : 'text-red-400'
                  }`}>{fmtMoney(s.realized_pnl)}</div>

                  <div className={`text-right self-center font-mono text-xs ${
                    s.unrealized_pnl >= 0 ? 'text-emerald-400' : 'text-red-400'
                  }`}>{fmtMoney(s.unrealized_pnl)}</div>

                  <div className="text-right self-center font-mono text-xs text-red-400">
                    {fmtPct(s.max_drawdown)}
                  </div>

                  <div className={`text-right self-center font-mono text-xs ${
                    s.sharpe >= 1 ? 'text-emerald-400' : s.sharpe >= 0 ? 'text-yellow-400' : 'text-red-400'
                  }`}>{fmt(s.sharpe)}</div>

                  <div className="text-right self-center text-xs text-gray-300">{s.total_trades}</div>

                  <div className="self-center"><DegradationBadge d={s.degradation} /></div>

                  <div className="text-right self-center text-xs">
                    {s.last_error ? (
                      <span className="text-red-400" title={s.last_error}>⚠ Error</span>
                    ) : (
                      <span className="text-gray-500">{fmtDate(s.last_step_at)}</span>
                    )}
                  </div>

                  <div className="self-center flex justify-end gap-1" onClick={e => e.stopPropagation()}>
                    {s.status === 'ACTIVE' && (
                      <button
                        onClick={() => runStep(s.id)}
                        disabled={stepLoading === s.id}
                        className="px-2 py-0.5 bg-emerald-800 hover:bg-emerald-700 text-emerald-300 rounded text-xs disabled:opacity-40"
                      >
                        {stepLoading === s.id ? '…' : '▷'}
                      </button>
                    )}
                    {s.status === 'ACTIVE' && (
                      <button onClick={() => updateStatus(s.id, 'PAUSED')}
                        className="px-2 py-0.5 bg-yellow-900/50 hover:bg-yellow-800 text-yellow-300 rounded text-xs">
                        ⏸
                      </button>
                    )}
                    {s.status === 'PAUSED' && (
                      <button onClick={() => updateStatus(s.id, 'ACTIVE')}
                        className="px-2 py-0.5 bg-emerald-900/50 hover:bg-emerald-800 text-emerald-300 rounded text-xs">
                        ▷
                      </button>
                    )}
                    {['ACTIVE', 'PAUSED'].includes(s.status) && (
                      <button onClick={() => updateStatus(s.id, 'COMPLETED')}
                        className="px-2 py-0.5 bg-blue-900/50 hover:bg-blue-800 text-blue-300 rounded text-xs">
                        ✓
                      </button>
                    )}
                    {confirmDelete === s.id ? (
                      <>
                        <button
                          onClick={() => deleteSession(s.id)}
                          className="px-2 py-0.5 bg-red-700 hover:bg-red-600 text-white rounded text-xs"
                        >✓</button>
                        <button
                          onClick={() => setConfirmDelete(null)}
                          className="px-2 py-0.5 bg-gray-700 hover:bg-gray-600 text-gray-300 rounded text-xs"
                        >✕</button>
                      </>
                    ) : (
                      <button
                        onClick={() => setConfirmDelete(s.id)}
                        className="px-2 py-0.5 bg-red-900/40 hover:bg-red-900/70 text-red-400 rounded text-xs"
                      >🗑</button>
                    )}
                  </div>
                </div>

                {stepMessages[s.id] && (
                  <div className={`mx-3 mb-1 px-3 py-1.5 rounded text-xs flex items-center gap-2 ${
                    stepMessages[s.id].type === 'error'
                      ? 'bg-red-900/40 text-red-300 border border-red-800'
                      : stepMessages[s.id].type === 'info'
                        ? 'bg-blue-900/40 text-blue-300 border border-blue-800'
                        : 'bg-emerald-900/30 text-emerald-300 border border-emerald-800'
                  }`}>
                    <span>{stepMessages[s.id].type === 'error' ? '✕' : stepMessages[s.id].type === 'info' ? 'ℹ' : '✓'}</span>
                    <span>{stepMessages[s.id].text}</span>
                    <button
                      onClick={e => { e.stopPropagation(); setStepMessages(prev => { const n = {...prev}; delete n[s.id]; return n }) }}
                      className="ml-auto text-gray-500 hover:text-gray-300"
                    >×</button>
                  </div>
                )}

                {isOpen && detail?.session.id === s.id && (
                  <div className="mx-2 mb-2">
                    <SessionDetail detail={detail} onRunStep={() => runStep(s.id)} />
                  </div>
                )}
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}

export default function PaperTradingPage() {
  return (
    <Suspense fallback={<div className="min-h-screen bg-gray-950 text-gray-500 p-6">Loading…</div>}>
      <PaperTradingPageInner />
    </Suspense>
  )
}
