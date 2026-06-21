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
        setAccount(accRes.equity !== undefined ? accRes : null)
        setPnl(pnlRes.daily_pnl !== undefined ? pnlRes : null)
        setPositions(Array.isArray(posRes) ? posRes : [])
        setOrders(Array.isArray(ordRes) ? ordRes : [])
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
              {health?.error || 'Gateway not reachable. Start the Client Portal Gateway and log in at https://localhost:5000'}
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
            <li>Log in at <code className="bg-gray-700 px-1.5 py-0.5 rounded text-gray-200">https://localhost:5000</code></li>
            <li>Set <code className="bg-gray-700 px-1.5 py-0.5 rounded text-gray-200">IBKR_ACCOUNT_ID=DU…</code> in your environment</li>
            <li>Restart the API backend</li>
          </ol>
        </div>
      )}

      {isReady && (
        <>
          {/* Account + P&L cards */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            {[
              { label: 'Net Liquidation', value: fmtM(account?.equity), color: 'text-white' },
              { label: 'Cash', value: fmtM(account?.cash), color: 'text-white' },
              { label: 'Buying Power', value: fmtM(account?.buying_power), color: 'text-white' },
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
        </>
      )}
    </div>
  )
}
