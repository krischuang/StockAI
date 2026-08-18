'use client'

import { useEffect, useState, useCallback } from 'react'
import { formatSydneyDateTime, formatSydneyTime, todaySydneyISODate } from '@/lib/datetime'
import { GroupTabs } from '@/components/GroupTabs'
import { TRADING_TABS } from '@/lib/navGroups'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

interface Health {
  reachable: boolean
  authenticated: boolean
  accounts: string[]
  paper_only: boolean
  error: string
}

interface AccountInfo {
  broker: string
  equity: number
  cash: number
  buying_power: number
  num_positions: number
  currency: string
  summaryParseWarning?: boolean
  rawKeys?: string[]
  summaryUnavailable?: boolean
}

interface PnL {
  daily_pnl: number
  unrealized_pnl: number
  realized_pnl: number
}

interface Position {
  symbol: string
  quantity: number
  avg_cost: number
  market_value: number
  unrealised_pnl: number
  unrealised_pnl_pct: number
}

interface Order {
  order_id: string
  symbol: string
  side: string
  order_type: string
  quantity: number
  filled_qty: number
  avg_fill_price: number
  limit_price: number | null
  status: string
  submitted_at: string
}

interface IBKRContract {
  conid: number
  companyName: string
  symbol: string
  description?: string
  sections?: Array<{ secType: string }>
}

function fmt(n: number | undefined | null, dec = 2): string {
  if (n === undefined || n === null) return '—'
  return n.toFixed(dec)
}

function fmtM(n: number | undefined | null): string {
  if (n === undefined || n === null) return '—'
  if (Math.abs(n) >= 1_000_000) return `$${(n / 1_000_000).toFixed(3)}M`
  if (Math.abs(n) >= 1_000) return `$${(n / 1_000).toFixed(2)}K`
  return `$${n.toFixed(2)}`
}

function pnlColor(n: number | undefined | null): string {
  if (!n) return 'text-gray-300'
  return n >= 0 ? 'text-emerald-400' : 'text-red-400'
}

function StatusDot({ ok }: { ok: boolean }) {
  return (
    <span className={`inline-block w-2 h-2 rounded-full mr-2 ${ok ? 'bg-emerald-400' : 'bg-red-500'}`} />
  )
}

const SIDE_STYLE: Record<string, string> = {
  buy:  'bg-emerald-800 text-emerald-200',
  sell: 'bg-red-900 text-red-200',
  BUY:  'bg-emerald-800 text-emerald-200',
  SELL: 'bg-red-900 text-red-200',
}

const ORDER_STATUS_STYLE: Record<string, string> = {
  pending:   'bg-yellow-900 text-yellow-200',
  partial:   'bg-blue-900 text-blue-200',
  filled:    'bg-emerald-900 text-emerald-200',
  cancelled: 'bg-gray-700 text-gray-400',
  rejected:  'bg-red-900 text-red-300',
}

// ── Autonomous IBKR Paper Trading tab (Phase 4.8) ──────────────────────────────

interface IBKRPaperDecision {
  id: string; strategy_id: string; trading_date: string; symbol: string
  signal: string; status: string; reason: string; quantity: number
  estimated_price: number; order_side: string | null; created_at: string
}
interface IBKRPaperOrder {
  id: string; strategy_id: string; symbol: string; status: string
  broker_order_id: string; submitted_at: string; trading_date: string
}
interface IBKRPaperStrategyState {
  strategy_id: string; ibkr_paper_days: number; ibkr_paper_trades: number
  ibkr_paper_net_pnl: number; ibkr_paper_sharpe: number; ibkr_paper_max_drawdown: number
  ibkr_reconciliation_clean_days: number; ibkr_order_error_count: number
}
interface IBKRPaperStrategy {
  id: string; name: string; status: string; universe: string
  state: IBKRPaperStrategyState | Record<string, never>
  unresolved_warnings: Array<{ warning_type: string; symbol: string; severity: string; details: string }>
}
interface IBKRStatus {
  live_trading_enabled: boolean
  connection: { reachable: boolean; authenticated: boolean; account_id: string | null; error: string | null }
}
interface KillSwitch { enabled: boolean; reason?: string }
interface AccountSnapshot {
  equity: number; cash: number; positions: Array<{ symbol: string; quantity: number; market_value: number }>
  snapshot_at: string
}

function maskAccountId(id: string): string {
  if (!id || id.length < 5) return id || '—'
  return `${id.slice(0, 2)}${'•'.repeat(Math.max(0, id.length - 4))}${id.slice(-2)}`
}

const STATUS_BADGE: Record<string, string> = {
  IB_PAPER_ELIGIBLE: 'bg-blue-900 text-blue-200',
  IB_PAPER_ACTIVE:   'bg-emerald-900 text-emerald-200',
  IB_PAPER_DEGRADED: 'bg-yellow-900 text-yellow-200',
  IB_PAPER_PAUSED:   'bg-red-900 text-red-200',
}

function IBKRAutonomousPaperTab() {
  const [status, setStatus] = useState<IBKRStatus | null>(null)
  const [killSwitch, setKillSwitch] = useState<KillSwitch | null>(null)
  const [strategies, setStrategies] = useState<IBKRPaperStrategy[]>([])
  const [decisions, setDecisions] = useState<IBKRPaperDecision[]>([])
  const [orders, setOrders] = useState<IBKRPaperOrder[]>([])
  const [snapshot, setSnapshot] = useState<AccountSnapshot | null>(null)
  const [loading, setLoading] = useState(true)

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const today = todaySydneyISODate()
      const [s, ks, strat, dec, ord, snap] = await Promise.all([
        fetch(`${API}/api/ibkr/status`).then(r => r.json()).catch(() => null),
        fetch(`${API}/api/safety/kill-switch`).then(r => r.json()).catch(() => null),
        fetch(`${API}/api/ibkr/paper/strategies`).then(r => r.json()).catch(() => ({ strategies: [] })),
        fetch(`${API}/api/ibkr/paper/decisions?trading_date=${today}&limit=50`).then(r => r.json()).catch(() => ({ decisions: [] })),
        fetch(`${API}/api/ibkr/paper/orders?limit=50`).then(r => r.json()).catch(() => ({ orders: [] })),
        fetch(`${API}/api/ibkr/paper/account-snapshot`).then(r => r.json()).catch(() => ({ snapshot: null })),
      ])
      setStatus(s)
      setKillSwitch(ks)
      setStrategies(strat.strategies || [])
      setDecisions(dec.decisions || [])
      setOrders(ord.orders || [])
      setSnapshot(snap.snapshot || null)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    load()
    const interval = setInterval(load, 30_000)
    return () => clearInterval(interval)
  }, [load])

  const pausedStrategies = strategies.filter(s => s.status === 'IB_PAPER_PAUSED')

  return (
    <div className="space-y-6">
      {/* Warning banner */}
      <div className="bg-yellow-950/40 border border-yellow-800 rounded-lg p-3 text-yellow-300 text-xs">
        IBKR paper trading uses simulated fills in a broker <strong>paper</strong> account.
        Real-money execution remains fully disabled — <code>IBKRLiveBrokerAdapter</code> rejects every order.
      </div>

      {/* Top status row */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <div className="bg-gray-800 border border-gray-700 rounded-lg p-3">
          <div className="text-gray-500 text-xs">Gateway</div>
          <div className="flex items-center mt-1">
            <StatusDot ok={!!status?.connection.reachable} />
            <span className="text-gray-200 text-sm">{status?.connection.reachable ? 'Connected' : 'Disconnected'}</span>
          </div>
        </div>
        <div className="bg-gray-800 border border-gray-700 rounded-lg p-3">
          <div className="text-gray-500 text-xs">Authenticated</div>
          <div className="flex items-center mt-1">
            <StatusDot ok={!!status?.connection.authenticated} />
            <span className="text-gray-200 text-sm">
              {status?.connection.authenticated ? 'Yes' : 'Manual login required'}
            </span>
          </div>
        </div>
        <div className="bg-gray-800 border border-gray-700 rounded-lg p-3">
          <div className="text-gray-500 text-xs">Paper Account</div>
          <div className="text-gray-200 text-sm mt-1 font-mono">{maskAccountId(status?.connection.account_id || '')}</div>
        </div>
        <div className={`rounded-lg p-3 border ${killSwitch?.enabled ? 'bg-red-950 border-red-700' : 'bg-gray-800 border-gray-700'}`}>
          <div className="text-gray-500 text-xs">Kill Switch</div>
          <div className={`text-sm mt-1 font-semibold ${killSwitch?.enabled ? 'text-red-300' : 'text-emerald-400'}`}>
            {killSwitch?.enabled ? 'ENABLED — trading blocked' : 'Disabled'}
          </div>
        </div>
      </div>

      {/* Account equity/cash */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <div className="bg-gray-800 border border-gray-700 rounded-lg p-3">
          <div className="text-gray-500 text-xs">Equity</div>
          <div className="text-gray-100 text-lg font-semibold mt-1">{fmtM(snapshot?.equity)}</div>
        </div>
        <div className="bg-gray-800 border border-gray-700 rounded-lg p-3">
          <div className="text-gray-500 text-xs">Cash</div>
          <div className="text-gray-100 text-lg font-semibold mt-1">{fmtM(snapshot?.cash)}</div>
        </div>
        <div className="bg-gray-800 border border-gray-700 rounded-lg p-3">
          <div className="text-gray-500 text-xs">Positions</div>
          <div className="text-gray-100 text-lg font-semibold mt-1">{snapshot?.positions?.length ?? 0}</div>
        </div>
        <div className="bg-gray-800 border border-gray-700 rounded-lg p-3">
          <div className="text-gray-500 text-xs">Last Sync</div>
          <div className="text-gray-300 text-xs mt-1">{snapshot?.snapshot_at ? formatSydneyTime(snapshot.snapshot_at) : '—'}</div>
        </div>
      </div>

      {pausedStrategies.length > 0 && (
        <div className="bg-red-950/40 border border-red-800 rounded-lg p-3">
          <div className="text-red-300 text-sm font-semibold mb-1">
            {pausedStrategies.length} strategy(ies) paused due to reconciliation mismatch
          </div>
          {pausedStrategies.map(s => (
            <div key={s.id} className="text-red-300 text-xs">
              {s.name} — {s.unresolved_warnings.map(w => w.details).join('; ') || 'see reconciliation log'}
            </div>
          ))}
        </div>
      )}

      {/* Active strategies */}
      <div className="bg-gray-800 border border-gray-700 rounded-lg overflow-hidden">
        <div className="px-4 py-2 border-b border-gray-700 text-gray-300 text-sm font-semibold">
          IBKR Paper Strategies ({strategies.length})
        </div>
        <table className="w-full text-xs">
          <thead className="bg-gray-900 text-gray-500">
            <tr>
              <th className="text-left px-3 py-2">Strategy</th>
              <th className="text-left px-3 py-2">Status</th>
              <th className="text-right px-3 py-2">Days</th>
              <th className="text-right px-3 py-2">Trades</th>
              <th className="text-right px-3 py-2">Net PnL</th>
              <th className="text-right px-3 py-2">Sharpe</th>
              <th className="text-right px-3 py-2">Clean Recon Days</th>
              <th className="text-right px-3 py-2">Order Errors</th>
            </tr>
          </thead>
          <tbody>
            {strategies.length === 0 && (
              <tr><td colSpan={8} className="px-3 py-4 text-center text-gray-600">
                {loading ? 'Loading…' : 'No strategies in IBKR paper trading yet'}
              </td></tr>
            )}
            {strategies.map(s => (
              <tr key={s.id} className="border-t border-gray-750">
                <td className="px-3 py-2 text-gray-200">{s.name}</td>
                <td className="px-3 py-2">
                  <span className={`px-2 py-0.5 rounded text-xs ${STATUS_BADGE[s.status] || 'bg-gray-700 text-gray-300'}`}>
                    {s.status}
                  </span>
                </td>
                <td className="px-3 py-2 text-right text-gray-300">{s.state.ibkr_paper_days ?? 0}</td>
                <td className="px-3 py-2 text-right text-gray-300">{s.state.ibkr_paper_trades ?? 0}</td>
                <td className={`px-3 py-2 text-right ${pnlColor(s.state.ibkr_paper_net_pnl)}`}>{fmt(s.state.ibkr_paper_net_pnl)}</td>
                <td className="px-3 py-2 text-right text-gray-300">{fmt(s.state.ibkr_paper_sharpe)}</td>
                <td className="px-3 py-2 text-right text-gray-300">{s.state.ibkr_reconciliation_clean_days ?? 0}</td>
                <td className="px-3 py-2 text-right text-gray-300">{s.state.ibkr_order_error_count ?? 0}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Today's decisions */}
      <div className="bg-gray-800 border border-gray-700 rounded-lg overflow-hidden">
        <div className="px-4 py-2 border-b border-gray-700 text-gray-300 text-sm font-semibold">
          Today&apos;s Decisions ({decisions.length})
        </div>
        <table className="w-full text-xs">
          <thead className="bg-gray-900 text-gray-500">
            <tr>
              <th className="text-left px-3 py-2">Symbol</th>
              <th className="text-left px-3 py-2">Signal</th>
              <th className="text-left px-3 py-2">Status</th>
              <th className="text-right px-3 py-2">Qty</th>
              <th className="text-right px-3 py-2">Est. Price</th>
              <th className="text-left px-3 py-2">Reason</th>
            </tr>
          </thead>
          <tbody>
            {decisions.length === 0 && (
              <tr><td colSpan={6} className="px-3 py-4 text-center text-gray-600">No decisions recorded today</td></tr>
            )}
            {decisions.map(d => (
              <tr key={d.id} className="border-t border-gray-750">
                <td className="px-3 py-2 text-gray-200">{d.symbol || '—'}</td>
                <td className="px-3 py-2"><span className={`px-2 py-0.5 rounded text-xs ${SIDE_STYLE[d.signal] || 'bg-gray-700 text-gray-300'}`}>{d.signal}</span></td>
                <td className="px-3 py-2 text-gray-300">{d.status}</td>
                <td className="px-3 py-2 text-right text-gray-300">{d.quantity || '—'}</td>
                <td className="px-3 py-2 text-right text-gray-300">{d.estimated_price ? fmt(d.estimated_price) : '—'}</td>
                <td className="px-3 py-2 text-gray-500 truncate max-w-xs">{d.reason}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Submitted orders */}
      <div className="bg-gray-800 border border-gray-700 rounded-lg overflow-hidden">
        <div className="px-4 py-2 border-b border-gray-700 text-gray-300 text-sm font-semibold">
          Submitted Orders ({orders.length})
        </div>
        <table className="w-full text-xs">
          <thead className="bg-gray-900 text-gray-500">
            <tr>
              <th className="text-left px-3 py-2">Symbol</th>
              <th className="text-left px-3 py-2">Status</th>
              <th className="text-left px-3 py-2">Broker Order ID</th>
              <th className="text-left px-3 py-2">Submitted</th>
            </tr>
          </thead>
          <tbody>
            {orders.length === 0 && (
              <tr><td colSpan={4} className="px-3 py-4 text-center text-gray-600">No orders submitted yet</td></tr>
            )}
            {orders.map(o => (
              <tr key={o.id} className="border-t border-gray-750">
                <td className="px-3 py-2 text-gray-200">{o.symbol}</td>
                <td className="px-3 py-2">
                  <span className={`px-2 py-0.5 rounded text-xs ${ORDER_STATUS_STYLE[o.status] || 'bg-gray-700 text-gray-300'}`}>{o.status}</span>
                </td>
                <td className="px-3 py-2 text-gray-500 font-mono">{o.broker_order_id || '—'}</td>
                <td className="px-3 py-2 text-gray-500">{formatSydneyDateTime(o.submitted_at)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Positions from latest snapshot */}
      {snapshot && snapshot.positions.length > 0 && (
        <div className="bg-gray-800 border border-gray-700 rounded-lg overflow-hidden">
          <div className="px-4 py-2 border-b border-gray-700 text-gray-300 text-sm font-semibold">Positions</div>
          <table className="w-full text-xs">
            <thead className="bg-gray-900 text-gray-500">
              <tr><th className="text-left px-3 py-2">Symbol</th><th className="text-right px-3 py-2">Qty</th><th className="text-right px-3 py-2">Market Value</th></tr>
            </thead>
            <tbody>
              {snapshot.positions.map(p => (
                <tr key={p.symbol} className="border-t border-gray-750">
                  <td className="px-3 py-2 text-gray-200">{p.symbol}</td>
                  <td className="px-3 py-2 text-right text-gray-300">{p.quantity}</td>
                  <td className="px-3 py-2 text-right text-gray-300">{fmtM(p.market_value)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

export default function IBKRPage() {
  const [activeTab, setActiveTab] = useState<'manual' | 'autonomous'>('autonomous')
  const [health, setHealth] = useState<Health | null>(null)
  const [account, setAccount] = useState<AccountInfo | null>(null)
  const [pnl, setPnl] = useState<PnL | null>(null)
  const [positions, setPositions] = useState<Position[]>([])
  const [orders, setOrders] = useState<Order[]>([])
  const [loading, setLoading] = useState(true)
  const [cancellingId, setCancellingId] = useState<string | null>(null)
  const [lastRefresh, setLastRefresh] = useState<string>('')

  const load = useCallback(async () => {
    setLoading(true)
    try {
      // Health check first
      const healthRes = await fetch(`${API}/api/ibkr/health`).then(r => r.json())
      setHealth(healthRes)

      if (healthRes.reachable && healthRes.authenticated) {
        const [accRes, pnlRes, posRes, ordRes] = await Promise.all([
          fetch(`${API}/api/ibkr/account`).then(r => r.json()),
          fetch(`${API}/api/ibkr/account/pnl`).then(r => r.json()),
          fetch(`${API}/api/ibkr/positions`).then(r => r.json()),
          fetch(`${API}/api/ibkr/orders`).then(r => r.json()),
        ])
        const acc: AccountInfo | null = accRes.equity !== undefined ? accRes : null
        setAccount(acc)
        setPnl(pnlRes.daily_pnl !== undefined ? pnlRes : null)
        setPositions(Array.isArray(posRes) ? posRes : [])
        setOrders(Array.isArray(ordRes) ? ordRes : [])

        if (process.env.NODE_ENV === 'development') {
          console.group('[IBKR Debug]')
          console.log('accountId:', healthRes.accounts?.[0])
          console.log('summary rawKeys:', acc?.rawKeys ?? 'N/A')
          console.log('parsed netLiquidation (equity):', acc?.equity)
          console.log('parsed cash:', acc?.cash)
          console.log('parsed buyingPower:', acc?.buying_power)
          if (acc?.summaryParseWarning) console.warn('summaryParseWarning: true — IBKR returned data but all values parsed as zero')
          if (acc?.summaryUnavailable) console.warn('summaryUnavailable: true — IBKR returned no summary data')
          console.groupEnd()
        }
      }
    } catch (e) {
      console.error(e)
    } finally {
      setLoading(false)
      setLastRefresh(formatSydneyTime(new Date()))
    }
  }, [])

  useEffect(() => {
    load()
    const interval = setInterval(load, 30_000)
    return () => clearInterval(interval)
  }, [load])

  async function cancelOrder(orderId: string) {
    setCancellingId(orderId)
    try {
      await fetch(`${API}/api/ibkr/orders/${orderId}`, { method: 'DELETE' })
      await load()
    } finally {
      setCancellingId(null)
    }
  }

  const isReady = health?.reachable && health?.authenticated

  // ── DEV-mode paper order test panel ──────────────────────────────────────
  const isDev = process.env.NODE_ENV === 'development'
  const [testSymbol, setTestSymbol] = useState('AAPL')
  const [testContracts, setTestContracts] = useState<IBKRContract[]>([])
  const [testConid, setTestConid] = useState<number | null>(null)
  const [testSide, setTestSide] = useState<'BUY' | 'SELL'>('BUY')
  const [testOrderType, setTestOrderType] = useState<'MKT' | 'LMT'>('MKT')
  const [testQty, setTestQty] = useState(1)
  const [testLimitPrice, setTestLimitPrice] = useState('')
  const [testOutsideRTH, setTestOutsideRTH] = useState(false)
  const [testSearching, setTestSearching] = useState(false)
  const [testPlacing, setTestPlacing] = useState(false)
  const [testPendingReplyId, setTestPendingReplyId] = useState<string | null>(null)
  const [testPendingMessages, setTestPendingMessages] = useState<string[]>([])
  const [testOrderResult, setTestOrderResult] = useState<object | null>(null)
  const [testError, setTestError] = useState<string | null>(null)

  function _isConfirmationPrompt(response: unknown): { id: string; messages: string[] } | null {
    const items = Array.isArray(response) ? response : [response]
    for (const item of items) {
      if (item && typeof item === 'object' && 'id' in item && 'message' in item && !('orderId' in item) && !('order_id' in item)) {
        const id = (item as { id: string }).id
        const msgs = (item as { message: string[] }).message ?? []
        return { id, messages: Array.isArray(msgs) ? msgs : [String(msgs)] }
      }
    }
    return null
  }

  async function handleContractSearch() {
    const sym = testSymbol.trim().toUpperCase()
    if (!sym) return
    setTestSearching(true)
    setTestContracts([])
    setTestConid(null)
    setTestError(null)
    try {
      const res = await fetch(`${API}/api/ibkr/contract/search?symbol=${encodeURIComponent(sym)}`)
      const data = await res.json()
      if (isDev) console.log('[IBKR Test] contract search:', data)
      if (!res.ok) {
        setTestError(data.detail ?? `Search failed (${res.status})`)
        return
      }
      setTestContracts(data.contracts ?? [])
    } catch (e) {
      setTestError(String(e))
    } finally {
      setTestSearching(false)
    }
  }

  async function handlePlaceOrder() {
    if (!testConid) { setTestError('Select a contract first'); return }
    setTestPlacing(true)
    setTestError(null)
    setTestOrderResult(null)
    setTestPendingReplyId(null)
    setTestPendingMessages([])
    const body: Record<string, unknown> = {
      conid: testConid,
      side: testSide,
      orderType: testOrderType,
      quantity: testQty,
      outsideRTH: testOutsideRTH,
    }
    if (testOrderType === 'LMT' && testLimitPrice) body.price = parseFloat(testLimitPrice)
    if (isDev) console.log('[IBKR Test] place order request:', body)
    try {
      const res = await fetch(`${API}/api/ibkr/orders/paper-test`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      })
      const data = await res.json()
      if (isDev) console.log('[IBKR Test] place order response:', data)
      if (!res.ok) {
        setTestError(data.detail ?? `Order failed (${res.status})`)
        return
      }
      const confirmation = _isConfirmationPrompt(data.response)
      if (confirmation) {
        setTestPendingReplyId(confirmation.id)
        setTestPendingMessages(confirmation.messages)
      } else {
        setTestOrderResult(data.response)
        await new Promise(r => setTimeout(r, 1000))
        await load()
      }
    } catch (e) {
      setTestError(String(e))
    } finally {
      setTestPlacing(false)
    }
  }

  async function handleConfirmReply() {
    if (!testPendingReplyId) return
    setTestPlacing(true)
    setTestError(null)
    if (isDev) console.log('[IBKR Test] confirming reply:', testPendingReplyId)
    try {
      const res = await fetch(`${API}/api/ibkr/orders/reply/${encodeURIComponent(testPendingReplyId)}`, {
        method: 'POST',
      })
      const data = await res.json()
      if (isDev) console.log('[IBKR Test] reply response:', data)
      if (!res.ok) {
        setTestError(data.detail ?? `Confirm failed (${res.status})`)
        setTestPendingReplyId(null)
        setTestPendingMessages([])
        return
      }
      const next = _isConfirmationPrompt(data.response)
      if (next) {
        setTestPendingReplyId(next.id)
        setTestPendingMessages(next.messages)
      } else {
        setTestPendingReplyId(null)
        setTestPendingMessages([])
        setTestOrderResult(data.response)
        await new Promise(r => setTimeout(r, 1000))
        await load()
      }
    } catch (e) {
      setTestError(String(e))
    } finally {
      setTestPlacing(false)
    }
  }

  return (
    <div className="p-6 space-y-6 max-w-7xl">
      <GroupTabs tabs={TRADING_TABS} />

      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-white">IBKR Paper Trading</h1>
          <p className="text-gray-400 text-sm mt-0.5">Client Portal Gateway · Paper accounts only</p>
        </div>
        <div className="flex items-center gap-3">
          {lastRefresh && (
            <span className="text-gray-600 text-xs">Updated {lastRefresh}</span>
          )}
          <button
            onClick={load}
            disabled={loading}
            className="text-xs px-3 py-1.5 bg-gray-700 hover:bg-gray-600 disabled:opacity-50 text-gray-200 rounded-lg"
          >
            {loading ? 'Loading…' : 'Refresh'}
          </button>
        </div>
      </div>

      {/* Tabs */}
      <div className="flex gap-1 border-b border-gray-800">
        {([
          { id: 'manual', label: 'Connection & Manual Test' },
          { id: 'autonomous', label: 'Autonomous Paper Trading' },
        ] as const).map(t => (
          <button
            key={t.id}
            onClick={() => setActiveTab(t.id)}
            className={`text-xs px-3 py-1.5 -mb-px border-b transition-colors ${
              activeTab === t.id
                ? 'border-blue-500 text-blue-300'
                : 'border-transparent text-gray-500 hover:text-gray-300'
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {activeTab === 'autonomous' && <IBKRAutonomousPaperTab />}

      <div style={{ display: activeTab === 'manual' ? 'block' : 'none' }} className="space-y-6">

      {/* Gateway health */}
      <div className={`rounded-xl p-4 border ${
        isReady
          ? 'bg-gray-800 border-gray-700'
          : 'bg-red-950 border-red-800'
      }`}>
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-6 text-sm">
            <div className="flex items-center">
              <StatusDot ok={health?.reachable ?? false} />
              <span className="text-gray-300">Gateway</span>
            </div>
            <div className="flex items-center">
              <StatusDot ok={health?.authenticated ?? false} />
              <span className="text-gray-300">Authenticated</span>
            </div>
            <div className="flex items-center">
              <StatusDot ok={true} />
              <span className="text-gray-300">Paper only</span>
            </div>
            {health?.accounts && health.accounts.length > 0 && (
              <div className="text-gray-500">
                Account: <span className="text-gray-200 font-mono">{health.accounts[0]}</span>
              </div>
            )}
          </div>
          {!isReady && (
            <div className="text-red-400 text-xs max-w-xs text-right">
              {health?.error || 'Gateway not reachable. Start the Client Portal Gateway and log in at https://localhost:5001'}
            </div>
          )}
        </div>
      </div>

      {!isReady && (
        <div className="bg-gray-800 rounded-xl p-8 border border-gray-700 text-center space-y-3">
          <p className="text-gray-300 font-medium">Client Portal Gateway not connected</p>
          <ol className="text-gray-500 text-sm text-left max-w-md mx-auto space-y-1 list-decimal list-inside">
            <li>Download the Client Portal Gateway from IBKR</li>
            <li>Run: <code className="bg-gray-700 px-1.5 py-0.5 rounded text-gray-200">./bin/run.sh root/conf.yaml</code></li>
            <li>Log in at <code className="bg-gray-700 px-1.5 py-0.5 rounded text-gray-200">https://localhost:5001</code></li>
            <li>Set <code className="bg-gray-700 px-1.5 py-0.5 rounded text-gray-200">IBKR_ACCOUNT_ID=DU…</code> in your environment</li>
            <li>Restart the API backend</li>
          </ol>
        </div>
      )}

      {isReady && (
        <>
          {/* Parse warning banner */}
          {account?.summaryParseWarning && (
            <div className="bg-yellow-950 border border-yellow-700 rounded-xl px-4 py-3 text-yellow-300 text-sm">
              <span className="font-semibold">Account summary parse warning</span> — IBKR returned data
              but values could not be mapped. Raw keys: <code className="text-yellow-200">{account.rawKeys?.join(', ')}</code>
            </div>
          )}
          {account?.summaryUnavailable && (
            <div className="bg-orange-950 border border-orange-700 rounded-xl px-4 py-3 text-orange-300 text-sm">
              Account summary unavailable from IBKR — the gateway is reachable but returned no account data.
            </div>
          )}

          {/* Account + P&L cards */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            {[
              {
                label: 'Net Liquidation',
                value: account?.summaryUnavailable ? 'Unavailable' : fmtM(account?.equity),
                color: account?.summaryUnavailable ? 'text-orange-400' : 'text-white',
              },
              {
                label: 'Cash',
                value: account?.summaryUnavailable ? 'Unavailable' : fmtM(account?.cash),
                color: account?.summaryUnavailable ? 'text-orange-400' : 'text-white',
              },
              {
                label: 'Buying Power',
                value: account?.summaryUnavailable ? 'Unavailable' : fmtM(account?.buying_power),
                color: account?.summaryUnavailable ? 'text-orange-400' : 'text-white',
              },
              { label: 'Open Positions', value: String(account?.num_positions ?? 0), color: 'text-white' },
              { label: 'Daily P&L', value: fmtM(pnl?.daily_pnl), color: pnlColor(pnl?.daily_pnl) },
              { label: 'Unrealized P&L', value: fmtM(pnl?.unrealized_pnl), color: pnlColor(pnl?.unrealized_pnl) },
              { label: 'Realized P&L', value: fmtM(pnl?.realized_pnl), color: pnlColor(pnl?.realized_pnl) },
              { label: 'Currency', value: account?.currency ?? 'USD', color: 'text-gray-300' },
            ].map(k => (
              <div key={k.label} className="bg-gray-800 rounded-xl p-4 border border-gray-700">
                <p className="text-gray-400 text-xs mb-1">{k.label}</p>
                <p className={`text-xl font-bold ${k.color}`}>{k.value}</p>
              </div>
            ))}
          </div>

          {/* Positions */}
          <div className="bg-gray-800 rounded-xl border border-gray-700 overflow-hidden">
            <div className="px-5 py-3 border-b border-gray-700 flex items-center justify-between">
              <h2 className="text-sm font-semibold text-gray-300">
                Open Positions
                <span className="ml-2 text-gray-500 font-normal">({positions.length})</span>
              </h2>
            </div>
            {positions.length === 0 ? (
              <div className="p-8 text-center text-gray-500 text-sm">No open positions</div>
            ) : (
              <table className="w-full text-xs">
                <thead className="border-b border-gray-700">
                  <tr className="text-gray-500">
                    <th className="text-left p-3 font-medium">Symbol</th>
                    <th className="text-right p-3 font-medium">Qty</th>
                    <th className="text-right p-3 font-medium">Avg Cost</th>
                    <th className="text-right p-3 font-medium">Market Value</th>
                    <th className="text-right p-3 font-medium">Unrealized P&L</th>
                    <th className="text-right p-3 font-medium">P&L %</th>
                  </tr>
                </thead>
                <tbody>
                  {positions.map(p => (
                    <tr key={p.symbol} className="border-b border-gray-700/50 hover:bg-gray-700/30">
                      <td className="p-3 font-mono font-bold text-white">{p.symbol}</td>
                      <td className="p-3 text-right text-gray-300">{p.quantity}</td>
                      <td className="p-3 text-right text-gray-300">${fmt(p.avg_cost)}</td>
                      <td className="p-3 text-right text-gray-300">{fmtM(p.market_value)}</td>
                      <td className={`p-3 text-right font-medium ${pnlColor(p.unrealised_pnl)}`}>
                        {p.unrealised_pnl >= 0 ? '+' : ''}{fmtM(p.unrealised_pnl)}
                      </td>
                      <td className={`p-3 text-right font-medium ${pnlColor(p.unrealised_pnl_pct)}`}>
                        {p.unrealised_pnl_pct >= 0 ? '+' : ''}{fmt(p.unrealised_pnl_pct)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>

          {/* Open orders */}
          <div className="bg-gray-800 rounded-xl border border-gray-700 overflow-hidden">
            <div className="px-5 py-3 border-b border-gray-700 flex items-center justify-between">
              <h2 className="text-sm font-semibold text-gray-300">
                Open Orders
                <span className="ml-2 text-gray-500 font-normal">({orders.length})</span>
              </h2>
            </div>
            {orders.length === 0 ? (
              <div className="p-8 text-center text-gray-500 text-sm">No open orders</div>
            ) : (
              <table className="w-full text-xs">
                <thead className="border-b border-gray-700">
                  <tr className="text-gray-500">
                    <th className="text-left p-3 font-medium">Order ID</th>
                    <th className="text-left p-3 font-medium">Symbol</th>
                    <th className="text-left p-3 font-medium">Side</th>
                    <th className="text-left p-3 font-medium">Type</th>
                    <th className="text-right p-3 font-medium">Qty</th>
                    <th className="text-right p-3 font-medium">Filled</th>
                    <th className="text-right p-3 font-medium">Limit</th>
                    <th className="text-left p-3 font-medium">Status</th>
                    <th className="text-left p-3 font-medium">Submitted</th>
                    <th className="text-center p-3 font-medium">Action</th>
                  </tr>
                </thead>
                <tbody>
                  {orders.map(o => (
                    <tr key={o.order_id} className="border-b border-gray-700/50 hover:bg-gray-700/30">
                      <td className="p-3 font-mono text-gray-500">{o.order_id.slice(0, 10)}</td>
                      <td className="p-3 font-mono font-bold text-white">{o.symbol}</td>
                      <td className="p-3">
                        <span className={`px-2 py-0.5 rounded text-xs font-medium ${SIDE_STYLE[o.side] ?? ''}`}>
                          {o.side.toUpperCase()}
                        </span>
                      </td>
                      <td className="p-3 text-gray-400">{o.order_type}</td>
                      <td className="p-3 text-right text-gray-300">{o.quantity}</td>
                      <td className="p-3 text-right text-gray-400">{o.filled_qty}</td>
                      <td className="p-3 text-right text-gray-400">
                        {o.limit_price ? `$${fmt(o.limit_price)}` : '—'}
                      </td>
                      <td className="p-3">
                        <span className={`px-2 py-0.5 rounded text-xs font-medium ${ORDER_STATUS_STYLE[o.status] ?? 'bg-gray-700 text-gray-300'}`}>
                          {o.status}
                        </span>
                      </td>
                      <td className="p-3 text-gray-500">
                        {o.submitted_at ? formatSydneyTime(o.submitted_at) : '—'}
                      </td>
                      <td className="p-3 text-center">
                        {(o.status === 'pending' || o.status === 'partial') && (
                          <button
                            onClick={() => cancelOrder(o.order_id)}
                            disabled={cancellingId === o.order_id}
                            className="px-2 py-1 bg-red-800 hover:bg-red-700 disabled:opacity-50 text-red-200 text-xs rounded"
                          >
                            {cancellingId === o.order_id ? '…' : 'Cancel'}
                          </button>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>

          {/* DEV-mode: Paper Order Test Panel */}
          {isDev && (
            <div className="bg-gray-900 rounded-xl border border-amber-700/50 overflow-hidden">
              <div className="px-5 py-3 border-b border-amber-700/40 flex items-center gap-3">
                <span className="text-xs font-mono bg-amber-800 text-amber-200 px-2 py-0.5 rounded">DEV</span>
                <h2 className="text-sm font-semibold text-amber-300">Test Paper Order</h2>
                <span className="text-xs text-amber-600 ml-auto">This sends a real paper order to IBKR paper trading.</span>
              </div>

              <div className="p-5 space-y-4">
                {/* Contract search */}
                <div className="flex items-end gap-3">
                  <div className="flex-1">
                    <label className="block text-xs text-gray-400 mb-1">Symbol</label>
                    <input
                      type="text"
                      value={testSymbol}
                      onChange={e => setTestSymbol(e.target.value.toUpperCase())}
                      onKeyDown={e => e.key === 'Enter' && handleContractSearch()}
                      className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white font-mono focus:outline-none focus:border-amber-600"
                      placeholder="AAPL"
                    />
                  </div>
                  <button
                    onClick={handleContractSearch}
                    disabled={testSearching || !testSymbol.trim()}
                    className="px-4 py-1.5 bg-gray-700 hover:bg-gray-600 disabled:opacity-50 text-gray-200 text-sm rounded"
                  >
                    {testSearching ? 'Searching…' : 'Search'}
                  </button>
                </div>

                {/* Contract picker */}
                {testContracts.length > 0 && (
                  <div className="space-y-1">
                    <label className="block text-xs text-gray-400">Select Contract</label>
                    <div className="space-y-1 max-h-40 overflow-y-auto">
                      {testContracts.map((c, i) => (
                        <button
                          key={`${c.conid}-${i}`}
                          onClick={() => setTestConid(c.conid)}
                          className={`w-full text-left px-3 py-2 rounded text-xs flex items-center justify-between transition-colors ${
                            testConid === c.conid
                              ? 'bg-amber-800/50 border border-amber-600 text-amber-100'
                              : 'bg-gray-800 border border-gray-700 text-gray-300 hover:border-gray-500'
                          }`}
                        >
                          <span className="font-mono font-bold text-white">{c.symbol}</span>
                          <span className="text-gray-400 truncate mx-3">{c.companyName}</span>
                          <span className="text-gray-500 font-mono shrink-0">conid:{c.conid}</span>
                          {c.sections && c.sections.length > 0 && (
                            <span className="ml-2 bg-gray-700 text-gray-400 px-1.5 py-0.5 rounded text-xs shrink-0">
                              {c.sections[0].secType}
                            </span>
                          )}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {/* Order parameters */}
                <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                  <div>
                    <label className="block text-xs text-gray-400 mb-1">Side</label>
                    <div className="flex rounded overflow-hidden border border-gray-600">
                      {(['BUY', 'SELL'] as const).map(s => (
                        <button
                          key={s}
                          onClick={() => setTestSide(s)}
                          className={`flex-1 py-1.5 text-xs font-medium transition-colors ${
                            testSide === s
                              ? s === 'BUY' ? 'bg-emerald-700 text-emerald-100' : 'bg-red-800 text-red-100'
                              : 'bg-gray-800 text-gray-400 hover:bg-gray-700'
                          }`}
                        >
                          {s}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div>
                    <label className="block text-xs text-gray-400 mb-1">Order Type</label>
                    <div className="flex rounded overflow-hidden border border-gray-600">
                      {(['MKT', 'LMT'] as const).map(t => (
                        <button
                          key={t}
                          onClick={() => setTestOrderType(t)}
                          className={`flex-1 py-1.5 text-xs font-medium transition-colors ${
                            testOrderType === t
                              ? 'bg-amber-700 text-amber-100'
                              : 'bg-gray-800 text-gray-400 hover:bg-gray-700'
                          }`}
                        >
                          {t}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div>
                    <label className="block text-xs text-gray-400 mb-1">Quantity</label>
                    <input
                      type="number"
                      min={1}
                      value={testQty}
                      onChange={e => setTestQty(Math.max(1, parseInt(e.target.value) || 1))}
                      className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-amber-600"
                    />
                  </div>

                  {testOrderType === 'LMT' && (
                    <div>
                      <label className="block text-xs text-gray-400 mb-1">Limit Price</label>
                      <input
                        type="number"
                        step="0.01"
                        value={testLimitPrice}
                        onChange={e => setTestLimitPrice(e.target.value)}
                        className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm text-white focus:outline-none focus:border-amber-600"
                        placeholder="0.00"
                      />
                    </div>
                  )}
                </div>

                {/* Outside RTH toggle */}
                <label className="flex items-center gap-2 cursor-pointer w-fit">
                  <input
                    type="checkbox"
                    checked={testOutsideRTH}
                    onChange={e => setTestOutsideRTH(e.target.checked)}
                    className="accent-amber-500"
                  />
                  <span className="text-xs text-gray-400">Outside Regular Trading Hours</span>
                </label>

                {/* Selected contract info */}
                {testConid && (
                  <div className="text-xs text-gray-500 font-mono">
                    Selected conid: <span className="text-amber-400">{testConid}</span>
                  </div>
                )}

                {/* Place order button */}
                <button
                  onClick={handlePlaceOrder}
                  disabled={testPlacing || !testConid}
                  className="px-5 py-2 bg-amber-700 hover:bg-amber-600 disabled:opacity-50 text-white text-sm font-medium rounded transition-colors"
                >
                  {testPlacing ? 'Placing…' : `Place ${testSide} ${testOrderType} Order`}
                </button>

                {/* IBKR confirmation warning */}
                {testPendingReplyId && (
                  <div className="bg-yellow-950 border border-yellow-700 rounded-lg p-4 space-y-3">
                    <p className="text-yellow-300 text-sm font-semibold">IBKR Confirmation Required</p>
                    <ul className="space-y-1">
                      {testPendingMessages.map((msg, i) => (
                        <li key={i} className="text-yellow-200 text-xs">{msg}</li>
                      ))}
                    </ul>
                    <div className="flex gap-3">
                      <button
                        onClick={handleConfirmReply}
                        disabled={testPlacing}
                        className="px-4 py-1.5 bg-yellow-700 hover:bg-yellow-600 disabled:opacity-50 text-white text-sm rounded"
                      >
                        {testPlacing ? 'Confirming…' : 'Confirm IBKR Warning'}
                      </button>
                      <button
                        onClick={() => { setTestPendingReplyId(null); setTestPendingMessages([]) }}
                        className="px-4 py-1.5 bg-gray-700 hover:bg-gray-600 text-gray-300 text-sm rounded"
                      >
                        Cancel
                      </button>
                    </div>
                  </div>
                )}

                {/* Error */}
                {testError && (
                  <div className="bg-red-950 border border-red-700 rounded px-3 py-2 text-red-300 text-xs">
                    {testError}
                  </div>
                )}

                {/* Order result */}
                {testOrderResult && (
                  <div className="bg-emerald-950 border border-emerald-700 rounded-lg p-4 space-y-1">
                    <p className="text-emerald-300 text-sm font-semibold">Order Placed</p>
                    <pre className="text-emerald-200 text-xs overflow-x-auto whitespace-pre-wrap">
                      {JSON.stringify(testOrderResult, null, 2)}
                    </pre>
                  </div>
                )}
              </div>
            </div>
          )}
        </>
      )}
      </div>
    </div>
  )
}
