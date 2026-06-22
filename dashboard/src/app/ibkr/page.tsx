'use client'

import { useEffect, useState, useCallback } from 'react'

const API = 'http://localhost:8000'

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

export default function IBKRPage() {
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
      setLastRefresh(new Date().toLocaleTimeString())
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
                        {o.submitted_at ? new Date(o.submitted_at).toLocaleTimeString() : '—'}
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
  )
}
