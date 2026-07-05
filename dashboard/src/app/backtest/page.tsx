'use client'

import Link from 'next/link'
import { Suspense, useCallback, useEffect, useState } from 'react'
import { useSearchParams } from 'next/navigation'
import {
  Area,
  AreaChart,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { todaySydneyISODate, sydneyISODateYearsAgo } from '@/lib/datetime'

// ─── Types ────────────────────────────────────────────────────────────────────

type StrategyId =
  | 'ma_crossover' | 'rsi_mean_reversion' | 'bollinger_bands' | 'momentum'
  | 'turtle_trading' | 'donchian_channel' | 'supertrend' | 'connors_rsi'
  | 'vwap_reversion' | 'atr_breakout'

type RankMode = 'sharpe' | 'sortino' | 'calmar' | 'cagr' | 'profit_factor' | 'custom'
type Mode = 'single' | 'compare' | 'walk-forward' | 'portfolio' | 'auto' | 'rotation' | 'monte-carlo'
type PortfolioMode = 'dual-momentum' | 'risk-parity'
type PtStrategy = 'momentum_rotation' | 'dual_momentum' | 'risk_parity' | 'equal_weight'

interface BacktestMetrics {
  start_value: number; end_value: number
  total_return_pct: number; cagr_pct: number; annualized_return_pct: number
  sharpe_ratio: number; sortino_ratio: number; calmar_ratio: number
  max_drawdown_pct: number; volatility_pct: number; ulcer_index: number; recovery_factor: number
  num_trades: number; win_rate_pct: number; profit_factor: number; expectancy: number
  avg_winning_trade: number; avg_losing_trade: number
  largest_win: number; largest_loss: number
  avg_holding_days: number; max_consec_wins: number; max_consec_losses: number
}

interface Trade {
  entry_date: string; exit_date: string
  entry_price: number; exit_price: number
  shares: number; pnl: number; return_pct: number; open_at_end?: boolean
}

interface PricePoint {
  date: string; price: number
  short_ma?: number | null; long_ma?: number | null
  rsi?: number | null; bb_upper?: number | null; bb_mid?: number | null; bb_lower?: number | null
  past_close?: number | null; supertrend?: number | null
  dc_upper?: number | null; dc_lower?: number | null; dc_mid?: number | null
  atr?: number | null; vwap?: number | null; vwap_upper?: number | null; vwap_lower?: number | null
  rsi3?: number | null; connors_rsi?: number | null
}

interface EquityPoint { date: string; portfolio_value: number }

interface SingleResult {
  symbol: string; strategy: string; strategy_name: string
  strategy_params: Record<string, number>; metrics: BacktestMetrics
  equity_curve: EquityPoint[]; price_series: PricePoint[]; trades: Trade[]
  config: { initial_capital: number; commission: number; slippage: number }
}

interface StrategyRanking {
  strategy: string; name: string; category: string
  default_params: Record<string, number>; metrics: BacktestMetrics
  equity_curve: EquityPoint[]; rank: number | null
}

interface CompareResult {
  symbol: string; rank_mode: string
  strategies: StrategyRanking[]; date_range: { start: string; end: string }
}

interface WalkFold {
  fold: number; train_start: string; train_end: string; test_start: string; test_end: string
  test_bars: number; num_trades: number
  metrics: Partial<BacktestMetrics>; equity_curve: EquityPoint[]
}

interface WalkForwardResult {
  symbol: string; strategy: string; strategy_name: string
  n_folds: number; folds: WalkFold[]; aggregate_metrics: Record<string, number>
}

interface DualMomentumResult {
  symbol1: string; symbol2: string; cash_proxy: string; lookback_months: number
  rotation_history: { date: string; held: string; ret_sym1: number; ret_sym2: number; ret_cash: number }[]
  equity_curve: EquityPoint[]; metrics: BacktestMetrics; time_in_market_pct: number
}

interface RiskParityResult {
  symbols: string[]; equity_curve: EquityPoint[]; metrics: BacktestMetrics
  allocation_history: Record<string, number>[]; rebalance_freq: string
}

interface AutoOOSMetrics {
  sharpe_ratio: number; sortino_ratio: number; calmar_ratio: number
  cagr_pct: number; total_return_pct: number; max_drawdown_pct: number
  win_rate_pct: number; profit_factor: number; num_trades: number
  volatility_pct: number; expectancy: number; avg_holding_days: number
}

interface AutoStrategyRow {
  rank: number; strategy_id: string; strategy_name: string; category: string
  score: number; best_params: Record<string, number>
  oos_metrics: AutoOOSMetrics; full_metrics: Partial<BacktestMetrics>
  equity_curve: EquityPoint[]; n_folds: number; n_combos: number
  fold_sharpes: number[]; param_consistency: number
}

interface YearlyPerf { year: string; return_pct: number }
interface RollingPoint { date: string; value: number }
interface RegimePerf {
  bull_return_pct: number; bear_return_pct: number
  high_vol_return_pct: number; low_vol_return_pct: number
  time_in_bull_pct: number; time_in_bear_pct: number
}
interface RobustnessRow { test: string; sharpe: number; cagr_pct: number; max_drawdown_pct: number }

interface AutoNarrative {
  confidence: 'High' | 'Medium' | 'Low'
  beats_buy_and_hold_return: boolean; beats_buy_and_hold_risk_adjusted: boolean; reduces_max_drawdown: boolean
  reason: string; performs_well_in: string[]; fails_in: string[]
  warnings: string[]; key_risks: string[]; next_action: string
}

interface AutoRecommendation extends AutoNarrative {
  strategy_id: string; strategy_name: string; best_params: Record<string, number>
  score: number; oos_metrics: AutoOOSMetrics; full_metrics: Partial<BacktestMetrics>
  equity_curve: EquityPoint[]
  stability: {
    yearly_performance: YearlyPerf[]; rolling_sharpe: RollingPoint[]
    regime_performance: RegimePerf; num_trades: number; avg_holding_days: number
  }
  robustness: { baseline: RobustnessRow | null; variations: RobustnessRow[]; stability_score: number }
}

interface AutoAnalyzeResult {
  symbol: string; date_range: { start: string; end: string }
  n_strategies_tested: number; total_combos_tested: number
  no_strategy_beats_bh: boolean
  recommendation: AutoRecommendation
  all_strategies: AutoStrategyRow[]
  buy_and_hold: { metrics: BacktestMetrics; equity_curve: EquityPoint[] }
}

// ─── Portfolio Research types ─────────────────────────────────────────────────

interface PortfolioBacktestResult {
  strategy: string
  universe: string[]
  valid_symbols: string[]
  failed_symbols: string[]
  benchmark: string
  date_range: { start: string; end: string }
  rebalance_freq: string
  n_rebalances: number
  turnover_pct: number
  time_in_market_pct: number
  metrics: BacktestMetrics
  equity_curve: EquityPoint[]
  benchmark_metrics: BacktestMetrics
  benchmark_equity: EquityPoint[]
  alloc_history: ({ date: string } & Record<string, number | string>)[]
  rebal_log: { date: string; weights: Record<string, number>; turnover_pct: number }[]
  exposure_history: { date: string; exposure: number }[]
}

interface MCTerminal {
  p5: number; p25: number; p50: number; p75: number; p95: number
  prob_profit_pct: number; prob_beats_bh_pct: number; expected_shortfall: number
}
interface MCDrawdown {
  median_max_dd_pct: number; p95_max_dd_pct: number
  prob_dd_gt_15_pct: number; prob_dd_gt_25_pct: number
}
interface MCResult {
  symbol: string; strategy: string
  n_simulations: number; n_days: number; initial_capital: number
  terminal_wealth: MCTerminal
  drawdown: MCDrawdown
  path_percentiles: Record<string, number[]>
  buy_and_hold_final: number
}

// ─── Strategy catalogue ───────────────────────────────────────────────────────

interface ParamDef { key: string; label: string; min: number; max: number; step: number; decimals: number }
interface StrategyDef {
  id: StrategyId; name: string; tag: string; description: string
  category: 'Trend Following' | 'Mean Reversion' | 'Volatility'
  defaultParams: Record<string, number>; params: ParamDef[]
}

const STRATEGIES: StrategyDef[] = [
  {
    id: 'ma_crossover', name: 'MA Crossover', tag: 'MA', category: 'Trend Following',
    description: 'Golden cross buy · Death cross sell',
    defaultParams: { short_window: 10, long_window: 30 },
    params: [
      { key: 'short_window', label: 'Short MA', min: 2, max: 200, step: 1, decimals: 0 },
      { key: 'long_window',  label: 'Long MA',  min: 5, max: 500, step: 1, decimals: 0 },
    ],
  },
  {
    id: 'momentum', name: 'Momentum', tag: 'MOM', category: 'Trend Following',
    description: 'Buy on rising momentum · Sell on reversal',
    defaultParams: { lookback_days: 20 },
    params: [{ key: 'lookback_days', label: 'Lookback', min: 5, max: 252, step: 1, decimals: 0 }],
  },
  {
    id: 'turtle_trading', name: 'Turtle', tag: 'TURT', category: 'Trend Following',
    description: '20-day channel breakout · Richard Dennis system',
    defaultParams: { entry_period: 20, exit_period: 10 },
    params: [
      { key: 'entry_period', label: 'Entry Period', min: 5,  max: 100, step: 1, decimals: 0 },
      { key: 'exit_period',  label: 'Exit Period',  min: 2,  max: 50,  step: 1, decimals: 0 },
    ],
  },
  {
    id: 'donchian_channel', name: 'Donchian', tag: 'DC', category: 'Trend Following',
    description: 'N-day high/low channel breakout',
    defaultParams: { period: 20 },
    params: [{ key: 'period', label: 'Period', min: 5, max: 100, step: 1, decimals: 0 }],
  },
  {
    id: 'supertrend', name: 'SuperTrend', tag: 'ST', category: 'Trend Following',
    description: 'ATR-based adaptive trend indicator',
    defaultParams: { atr_period: 10, multiplier: 3.0 },
    params: [
      { key: 'atr_period',  label: 'ATR Period', min: 3,   max: 50, step: 1,   decimals: 0 },
      { key: 'multiplier',  label: 'Multiplier', min: 0.5, max: 10, step: 0.5, decimals: 1 },
    ],
  },
  {
    id: 'rsi_mean_reversion', name: 'RSI', tag: 'RSI', category: 'Mean Reversion',
    description: 'Buy from oversold · Sell from overbought',
    defaultParams: { rsi_period: 14, oversold: 30, overbought: 70 },
    params: [
      { key: 'rsi_period',  label: 'RSI Period', min: 2,  max: 50, step: 1, decimals: 0 },
      { key: 'oversold',    label: 'Oversold',   min: 5,  max: 50, step: 1, decimals: 0 },
      { key: 'overbought',  label: 'Overbought', min: 50, max: 95, step: 1, decimals: 0 },
    ],
  },
  {
    id: 'bollinger_bands', name: 'Bollinger', tag: 'BB', category: 'Mean Reversion',
    description: 'Buy at lower band · Sell at upper band',
    defaultParams: { window: 20, num_std: 2.0 },
    params: [
      { key: 'window',  label: 'Window',  min: 5,   max: 100, step: 1,   decimals: 0 },
      { key: 'num_std', label: 'Std Dev', min: 0.5, max: 4.0, step: 0.1, decimals: 1 },
    ],
  },
  {
    id: 'connors_rsi', name: 'Connors RSI', tag: 'CRSI', category: 'Mean Reversion',
    description: 'RSI(3) + streak RSI + percentile rank composite',
    defaultParams: { rsi3_period: 3, streak_period: 2, rank_period: 100, oversold: 20, overbought: 70 },
    params: [
      { key: 'rsi3_period',   label: 'RSI Period',   min: 2,  max: 10,  step: 1, decimals: 0 },
      { key: 'streak_period', label: 'Streak Period', min: 2,  max: 10,  step: 1, decimals: 0 },
      { key: 'rank_period',   label: 'Rank Period',   min: 20, max: 252, step: 5, decimals: 0 },
      { key: 'oversold',      label: 'Oversold',      min: 5,  max: 40,  step: 1, decimals: 0 },
      { key: 'overbought',    label: 'Overbought',    min: 55, max: 95,  step: 1, decimals: 0 },
    ],
  },
  {
    id: 'vwap_reversion', name: 'VWAP Rev.', tag: 'VWAP', category: 'Mean Reversion',
    description: 'Buy below VWAP lower band · Sell above upper band',
    defaultParams: { vwap_period: 20, band_mult: 1.5 },
    params: [
      { key: 'vwap_period', label: 'VWAP Period', min: 5,   max: 60,  step: 1,   decimals: 0 },
      { key: 'band_mult',   label: 'Band Mult',   min: 0.5, max: 4.0, step: 0.5, decimals: 1 },
    ],
  },
  {
    id: 'atr_breakout', name: 'ATR Breakout', tag: 'ATR', category: 'Volatility',
    description: 'ATR-scaled breakout from rolling high/low',
    defaultParams: { atr_period: 14, breakout_mult: 1.5 },
    params: [
      { key: 'atr_period',    label: 'ATR Period', min: 5,   max: 50,  step: 1,   decimals: 0 },
      { key: 'breakout_mult', label: 'Multiplier', min: 0.5, max: 5.0, step: 0.5, decimals: 1 },
    ],
  },
]

const RANK_MODES: { id: RankMode; label: string }[] = [
  { id: 'sharpe',        label: 'Sharpe'        },
  { id: 'sortino',       label: 'Sortino'       },
  { id: 'calmar',        label: 'Calmar'        },
  { id: 'cagr',          label: 'CAGR'          },
  { id: 'profit_factor', label: 'Profit Factor' },
  { id: 'custom',        label: 'Custom Score'  },
]

interface Overlay { key: keyof PricePoint; label: string; color: string; dash?: string }

const OVERLAYS: Partial<Record<StrategyId, Overlay[]>> = {
  ma_crossover:      [{ key: 'short_ma', label: 'Short MA', color: '#60a5fa', dash: '5 2' }, { key: 'long_ma', label: 'Long MA', color: '#f59e0b', dash: '8 3' }],
  bollinger_bands:   [{ key: 'bb_upper', label: 'Upper', color: '#f87171', dash: '4 2' }, { key: 'bb_mid', label: 'Mid', color: '#6b7280', dash: '2 1' }, { key: 'bb_lower', label: 'Lower', color: '#34d399', dash: '4 2' }],
  momentum:          [{ key: 'past_close', label: 'N-day Ref', color: '#a78bfa', dash: '6 2' }],
  turtle_trading:    [{ key: 'dc_upper', label: 'Entry High', color: '#fb923c', dash: '4 2' }, { key: 'dc_lower', label: 'Exit Low', color: '#818cf8', dash: '4 2' }],
  donchian_channel:  [{ key: 'dc_upper', label: 'High', color: '#fb923c', dash: '4 2' }, { key: 'dc_mid', label: 'Mid', color: '#6b7280', dash: '2 1' }, { key: 'dc_lower', label: 'Low', color: '#818cf8', dash: '4 2' }],
  supertrend:        [{ key: 'supertrend', label: 'SuperTrend', color: '#22d3ee', dash: '3 2' }],
  vwap_reversion:    [{ key: 'vwap', label: 'VWAP', color: '#facc15', dash: '3 2' }, { key: 'vwap_upper', label: 'Upper', color: '#f87171', dash: '4 2' }, { key: 'vwap_lower', label: 'Lower', color: '#34d399', dash: '4 2' }],
  rsi_mean_reversion: [], connors_rsi: [], atr_breakout: [],
}

// ─── Helpers ──────────────────────────────────────────────────────────────────

const usd = (v: number) => new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' }).format(v)
const pct = (v: number) => `${v >= 0 ? '+' : ''}${v.toFixed(2)}%`
const todayISO        = () => todaySydneyISODate()
const nYearsAgoISO    = (n: number) => sydneyISODateYearsAgo(n)
const BACKEND = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

// ─── Sub-components ───────────────────────────────────────────────────────────

function Sparkline({ curve }: { curve: EquityPoint[] }) {
  if (curve.length < 2) return <div className="w-24 h-8" />
  const W = 96, H = 32, vals = curve.map((p) => p.portfolio_value)
  const mn = Math.min(...vals), mx = Math.max(...vals), range = mx - mn || 1
  const color = vals[vals.length - 1] >= vals[0] ? '#34d399' : '#f87171'
  const pts = vals.map((v, i) => `${(i / (vals.length - 1)) * W},${H - ((v - mn) / range) * (H - 2) + 1}`).join(' ')
  return (
    <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} className="overflow-visible shrink-0">
      <polyline points={pts} fill="none" stroke={color} strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}

function MetricCard({ label, value, sub, accent }: { label: string; value: string; sub?: string; accent?: 'green' | 'red' | 'neutral' }) {
  const cls = accent === 'green' ? 'text-emerald-400' : accent === 'red' ? 'text-red-400' : 'text-white'
  return (
    <div className="bg-gray-900 border border-gray-800 rounded-xl p-4 flex flex-col gap-1">
      <span className="text-gray-500 text-xs uppercase tracking-wider">{label}</span>
      <span className={`text-xl font-bold font-mono ${cls}`}>{value}</span>
      {sub && <span className="text-gray-600 text-xs">{sub}</span>}
    </div>
  )
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
function PriceTooltip({ active, payload, label }: { active?: boolean; payload?: any[]; label?: string }) {
  if (!active || !payload?.length) return null
  return (
    <div className="bg-gray-900 border border-gray-700 rounded-lg p-3 text-xs shadow-xl min-w-[160px]">
      <div className="text-gray-400 mb-2">{label}</div>
      {/* eslint-disable-next-line @typescript-eslint/no-explicit-any */}
      {payload.map((p: any) => p.value != null && (
        <div key={p.dataKey} className="flex justify-between gap-4">
          <span style={{ color: p.color }}>{p.name}</span>
          <span className="font-mono text-white">{usd(p.value)}</span>
        </div>
      ))}
    </div>
  )
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
function EquityTooltip({ active, payload, label }: { active?: boolean; payload?: any[]; label?: string }) {
  if (!active || !payload?.length) return null
  return (
    <div className="bg-gray-900 border border-gray-700 rounded-lg p-3 text-sm shadow-xl">
      <div className="text-gray-400 mb-1">{label}</div>
      <div className="text-emerald-400 font-mono font-bold">{usd(payload[0].value)}</div>
    </div>
  )
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
function OscTooltip({ active, payload, label }: { active?: boolean; payload?: any[]; label?: string }) {
  if (!active || !payload?.length) return null
  const v = payload[0]?.value
  return (
    <div className="bg-gray-900 border border-gray-700 rounded-lg p-2 text-xs shadow-xl">
      <div className="text-gray-400">{label}</div>
      {v != null && <div className="text-purple-400 font-mono font-bold">{v.toFixed(1)}</div>}
    </div>
  )
}

// ─── Page ─────────────────────────────────────────────────────────────────────

type SortKey = keyof BacktestMetrics

function BacktestPageInner() {
  const searchParams = useSearchParams()

  // ── Shared config ─────────────────────────────────────────────────────────
  const [symbol,         setSymbol]         = useState('AAPL')
  const [startDate,      setStartDate]      = useState(() => nYearsAgoISO(2))
  const [endDate,        setEndDate]        = useState(todayISO)
  const [initialCapital, setInitialCapital] = useState(10_000)
  const [commission,     setCommission]     = useState(0.001)
  const [slippage,       setSlippage]       = useState(0.001)
  const [showAdvanced,   setShowAdvanced]   = useState(false)

  // ── Deep-link support: /backtest?symbol=X prefills the single-symbol field ──
  useEffect(() => {
    const sym = searchParams.get('symbol')?.toUpperCase().trim()
    if (sym) setSymbol(sym)
  }, [searchParams])

  // ── Mode ──────────────────────────────────────────────────────────────────
  const [mode,          setMode]          = useState<Mode>('single')
  const [portfolioMode, setPortfolioMode] = useState<PortfolioMode>('dual-momentum')

  // ── Strategy ──────────────────────────────────────────────────────────────
  const [selectedStrategy, setSelectedStrategy] = useState<StrategyId>('ma_crossover')
  const [strategyParams,   setStrategyParams]   = useState<Record<string, Record<string, number>>>(
    Object.fromEntries(STRATEGIES.map((s) => [s.id, { ...s.defaultParams }]))
  )
  const updateParam = (strategy: string, key: string, value: number) =>
    setStrategyParams((prev) => ({ ...prev, [strategy]: { ...prev[strategy], [key]: value } }))

  // ── Compare ───────────────────────────────────────────────────────────────
  const [rankMode, setRankMode] = useState<RankMode>('sharpe')
  const [sortKey,  setSortKey]  = useState<SortKey>('sharpe_ratio')
  const [sortDir,  setSortDir]  = useState<'asc' | 'desc'>('desc')
  const toggleSort = (key: SortKey) => {
    if (key === sortKey) setSortDir((d) => (d === 'desc' ? 'asc' : 'desc'))
    else { setSortKey(key); setSortDir('desc') }
  }

  // ── Walk-forward ──────────────────────────────────────────────────────────
  const [wfNFolds,     setWfNFolds]     = useState(4)
  const [wfTrainRatio, setWfTrainRatio] = useState(60)
  const [wfStartDate,  setWfStartDate]  = useState(() => nYearsAgoISO(4))

  // ── Portfolio ─────────────────────────────────────────────────────────────
  const [dualSym1,     setDualSym1]     = useState('SPY')
  const [dualSym2,     setDualSym2]     = useState('EFA')
  const [dualCash,     setDualCash]     = useState('SHY')
  const [dualLookback, setDualLookback] = useState(12)
  const [rpSymbols,    setRpSymbols]    = useState('SPY,TLT,GLD,DBC')
  const [rpFreq,       setRpFreq]       = useState<'monthly' | 'quarterly'>('monthly')

  // ── Results ───────────────────────────────────────────────────────────────
  // ── Auto Analyzer ─────────────────────────────────────────────────────────
  const [autoNFolds,     setAutoNFolds]     = useState(3)
  const [autoStopLoss,   setAutoStopLoss]   = useState(0)
  const [autoTakeProfit, setAutoTakeProfit] = useState(0)
  const [autoResult,     setAutoResult]     = useState<AutoAnalyzeResult | null>(null)

  // ── Portfolio Research (Rotation tab) ─────────────────────────────────────
  const [ptUniverse,   setPtUniverse]   = useState('SPY,QQQ,TLT,GLD,AAPL,MSFT,NVDA')
  const [ptStrategy,   setPtStrategy]   = useState<PtStrategy>('momentum_rotation')
  const [ptLookback,   setPtLookback]   = useState(6)
  const [ptTopN,       setPtTopN]       = useState(3)
  const [ptRebalFreq,  setPtRebalFreq]  = useState<'monthly' | 'quarterly'>('monthly')
  const [ptRiskOff,    setPtRiskOff]    = useState(false)
  const [ptDefensive,  setPtDefensive]  = useState('TLT')
  const [ptVolTarget,  setPtVolTarget]  = useState(0)
  const [ptMaxWeight,  setPtMaxWeight]  = useState(40)
  const [ptBenchmark,  setPtBenchmark]  = useState('SPY')
  const [ptResult,     setPtResult]     = useState<PortfolioBacktestResult | null>(null)

  // ── Monte Carlo ───────────────────────────────────────────────────────────
  const [mcStrategy,   setMcStrategy]   = useState<StrategyId>('ma_crossover')
  const [mcNSims,      setMcNSims]      = useState(1000)
  const [mcResult,     setMcResult]     = useState<MCResult | null>(null)

  // ── Results ───────────────────────────────────────────────────────────────
  const [singleResult,  setSingleResult]  = useState<SingleResult | null>(null)
  const [compareResult, setCompareResult] = useState<CompareResult | null>(null)
  const [wfResult,      setWfResult]      = useState<WalkForwardResult | null>(null)
  const [dualResult,    setDualResult]    = useState<DualMomentumResult | null>(null)
  const [rpResult,      setRpResult]      = useState<RiskParityResult | null>(null)
  const [loading,       setLoading]       = useState(false)
  const [error,         setError]         = useState<string | null>(null)

  // ── API helpers ───────────────────────────────────────────────────────────
  const post = useCallback(async (path: string, body: unknown) => {
    const res = await fetch(`${BACKEND}${path}`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    })
    const data = await res.json()
    if (!res.ok) throw new Error(data.detail ?? 'Backend error')
    return data
  }, [])

  const run = useCallback((fn: () => Promise<void>) => {
    setLoading(true); setError(null)
    fn().catch((e: Error) => setError(e.message)).finally(() => setLoading(false))
  }, [])

  const runSingle = useCallback(() => run(async () => {
    setSingleResult(await post('/api/backtest/run', {
      symbol, start_date: startDate, end_date: endDate,
      strategy: selectedStrategy, strategy_params: strategyParams[selectedStrategy],
      initial_capital: initialCapital, commission, slippage,
    }))
  }), [symbol, startDate, endDate, selectedStrategy, strategyParams, initialCapital, commission, slippage, post, run])

  const runCompare = useCallback(() => run(async () => {
    setCompareResult(await post('/api/backtest/compare', {
      symbol, start_date: startDate, end_date: endDate,
      initial_capital: initialCapital, commission, slippage, rank_mode: rankMode,
    }))
  }), [symbol, startDate, endDate, initialCapital, commission, slippage, rankMode, post, run])

  const runWalkForward = useCallback(() => run(async () => {
    setWfResult(await post('/api/backtest/walk-forward', {
      symbol, start_date: wfStartDate, end_date: endDate,
      strategy: selectedStrategy, strategy_params: strategyParams[selectedStrategy],
      initial_capital: initialCapital, commission, slippage,
      n_folds: wfNFolds, train_ratio: wfTrainRatio / 100,
    }))
  }), [symbol, wfStartDate, endDate, selectedStrategy, strategyParams, initialCapital, commission, slippage, wfNFolds, wfTrainRatio, post, run])

  const runDualMom = useCallback(() => run(async () => {
    setDualResult(await post('/api/backtest/dual-momentum', {
      symbol1: dualSym1, symbol2: dualSym2, cash_proxy: dualCash,
      lookback_months: dualLookback, start_date: startDate, end_date: endDate,
      initial_capital: initialCapital, commission,
    }))
  }), [dualSym1, dualSym2, dualCash, dualLookback, startDate, endDate, initialCapital, commission, post, run])

  const runRiskParity = useCallback(() => run(async () => {
    setRpResult(await post('/api/backtest/risk-parity', {
      symbols: rpSymbols.split(',').map((s) => s.trim()).filter(Boolean),
      start_date: startDate, end_date: endDate,
      initial_capital: initialCapital, commission, rebalance_freq: rpFreq,
    }))
  }), [rpSymbols, startDate, endDate, initialCapital, commission, rpFreq, post, run])

  const runAutoAnalyze = useCallback(() => run(async () => {
    const autoStart = nYearsAgoISO(4)
    setAutoResult(await post('/api/backtest/auto-analyze', {
      symbol, start_date: autoStart, end_date: endDate,
      initial_capital: initialCapital, commission, slippage,
      n_folds: autoNFolds, train_ratio: 0.6,
      stop_loss_pct: autoStopLoss / 100,
      take_profit_pct: autoTakeProfit / 100,
    }))
  }), [symbol, endDate, initialCapital, commission, slippage, autoNFolds, autoStopLoss, autoTakeProfit, post, run])

  const runPortfolioBacktest = useCallback(() => run(async () => {
    const ptStart = nYearsAgoISO(5)
    setPtResult(await post('/api/portfolio/backtest', {
      universe:        ptUniverse.split(',').map((s) => s.trim().toUpperCase()).filter(Boolean),
      strategy:        ptStrategy,
      start_date:      ptStart,
      end_date:        endDate,
      initial_capital: initialCapital,
      commission,
      rebalance_freq:  ptRebalFreq,
      lookback_months: ptLookback,
      top_n:           ptTopN,
      risk_off:        ptRiskOff,
      defensive:       ptDefensive.toUpperCase(),
      vol_target_pct:  ptVolTarget,
      max_weight:      ptMaxWeight / 100,
      min_weight:      0.02,
      benchmark:       ptBenchmark.toUpperCase(),
    }))
  }), [ptUniverse, ptStrategy, ptLookback, ptTopN, ptRebalFreq, ptRiskOff, ptDefensive, ptVolTarget, ptMaxWeight, ptBenchmark, endDate, initialCapital, commission, post, run])

  const runMonteCarlo = useCallback(() => run(async () => {
    const mcStratDef = STRATEGIES.find((s) => s.id === mcStrategy)!
    setMcResult(await post('/api/backtest/monte-carlo', {
      symbol,
      strategy:        mcStrategy,
      strategy_params: strategyParams[mcStrategy] ?? mcStratDef.defaultParams,
      start_date:      startDate,
      end_date:        endDate,
      initial_capital: initialCapital,
      commission,
      slippage,
      n_simulations:   mcNSims,
    }))
  }), [symbol, mcStrategy, mcNSims, strategyParams, startDate, endDate, initialCapital, commission, slippage, post, run])

  // ── Derived ───────────────────────────────────────────────────────────────
  const buyDates  = new Set(singleResult?.trades.map((t) => t.entry_date) ?? [])
  const sellDates = new Set(singleResult?.trades.map((t) => t.exit_date)  ?? [])
  const r   = singleResult
  const m   = r?.metrics
  const stratDef     = STRATEGIES.find((s) => s.id === selectedStrategy)!
  const overlays     = OVERLAYS[selectedStrategy] ?? []
  const showOscSub   = selectedStrategy === 'rsi_mean_reversion' || selectedStrategy === 'connors_rsi'
  const oscDataKey   = selectedStrategy === 'connors_rsi' ? 'connors_rsi' : 'rsi'
  const oscOversold  = selectedStrategy === 'connors_rsi' ? (strategyParams.connors_rsi?.oversold ?? 20) : (strategyParams.rsi_mean_reversion?.oversold ?? 30)
  const oscOverbought = selectedStrategy === 'connors_rsi' ? (strategyParams.connors_rsi?.overbought ?? 70) : (strategyParams.rsi_mean_reversion?.overbought ?? 70)

  const rankedStrategies = compareResult
    ? [...compareResult.strategies].filter((s) => s.strategy !== 'buy_and_hold')
        .sort((a, b) => {
          const av = a.metrics[sortKey] as number, bv = b.metrics[sortKey] as number
          return sortDir === 'desc' ? bv - av : av - bv
        })
    : []
  const buyHold = compareResult?.strategies.find((s) => s.strategy === 'buy_and_hold')

  const SortTh = ({ k, children }: { k: SortKey; children: React.ReactNode }) => (
    <th className="text-right pb-2.5 pr-3 cursor-pointer select-none hover:text-gray-300 transition-colors whitespace-nowrap"
        onClick={() => toggleSort(k)}>
      <span className="flex items-center justify-end gap-1">
        {children}
        {sortKey === k && <span className="text-gray-500">{sortDir === 'desc' ? '↓' : '↑'}</span>}
      </span>
    </th>
  )

  const mc = (v: number, better: 'high' | 'low') =>
    (better === 'high' ? v > 0 : v < 0) ? 'text-emerald-400' : 'text-red-400'

  const inputCls = 'bg-gray-800 border border-gray-700 focus:border-gray-500 rounded-lg px-3 py-2 text-sm text-white outline-none transition-colors'
  const CATEGORIES = ['Trend Following', 'Mean Reversion', 'Volatility'] as const

  return (
    <div className="min-h-screen bg-gray-950 text-gray-100 p-4 md:p-6 space-y-5">

      {/* Header */}
      <div className="flex items-center gap-3">
        <Link href="/" className="text-gray-500 hover:text-white text-sm transition-colors">← Dashboard</Link>
        <span className="text-gray-700">|</span>
        <h1 className="text-xl font-bold text-white">Quant Research</h1>
      </div>

      {/* Config panel */}
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-4 space-y-4">

        {/* Shared params */}
        <div className="flex flex-wrap gap-3 items-end">
          <div className="flex flex-col gap-1">
            <label className="text-gray-500 text-xs uppercase tracking-wider">Symbol</label>
            <input type="text" value={symbol} onChange={(e) => setSymbol(e.target.value.toUpperCase())}
              className={`${inputCls} w-24 font-mono`} placeholder="AAPL" />
          </div>
          <div className="flex flex-col gap-1">
            <label className="text-gray-500 text-xs uppercase tracking-wider">Start</label>
            <input type="date" value={startDate} onChange={(e) => setStartDate(e.target.value)} className={inputCls} />
          </div>
          <div className="flex flex-col gap-1">
            <label className="text-gray-500 text-xs uppercase tracking-wider">End</label>
            <input type="date" value={endDate} onChange={(e) => setEndDate(e.target.value)} className={inputCls} />
          </div>
          <div className="flex flex-col gap-1">
            <label className="text-gray-500 text-xs uppercase tracking-wider">Capital ($)</label>
            <input type="number" value={initialCapital} min={100} step={1000}
              onChange={(e) => setInitialCapital(parseFloat(e.target.value) || 10_000)}
              className={`${inputCls} w-32 font-mono`} />
          </div>
          <button onClick={() => setShowAdvanced((v) => !v)}
            className="self-end text-gray-500 hover:text-gray-300 text-xs border border-gray-700 hover:border-gray-600 rounded-lg px-3 py-2 transition-colors">
            {showAdvanced ? 'Hide ⚙' : 'Advanced ⚙'}
          </button>
        </div>

        {showAdvanced && (
          <div className="flex flex-wrap gap-3 items-end pt-3 border-t border-gray-800">
            <div className="flex flex-col gap-1">
              <label className="text-gray-500 text-xs uppercase tracking-wider">Commission (%)</label>
              <input type="number" value={(commission * 100).toFixed(2)} min={0} step={0.01}
                onChange={(e) => setCommission((parseFloat(e.target.value) || 0) / 100)}
                className={`${inputCls} w-28 font-mono`} />
            </div>
            <div className="flex flex-col gap-1">
              <label className="text-gray-500 text-xs uppercase tracking-wider">Slippage (%)</label>
              <input type="number" value={(slippage * 100).toFixed(2)} min={0} step={0.01}
                onChange={(e) => setSlippage((parseFloat(e.target.value) || 0) / 100)}
                className={`${inputCls} w-28 font-mono`} />
            </div>
          </div>
        )}

        {/* Mode tabs */}
        <div className="flex flex-wrap gap-2 pt-3 border-t border-gray-800">
          {([
            ['single',       'Single',        ''],
            ['compare',      'Compare All',   ''],
            ['walk-forward', 'Walk-Forward',  ''],
            ['portfolio',    'Portfolio',     ''],
            ['rotation',     'Rotation',      'cyan'],
            ['monte-carlo',  'Monte Carlo',   'cyan'],
            ['auto',         'Auto Analyzer', 'violet'],
          ] as [Mode, string, string][]).map(([tab, label, accent]) => (
            <button key={tab} onClick={() => setMode(tab)}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition-all ${
                mode === tab
                  ? accent === 'violet' ? 'border-violet-500 bg-violet-500/15 text-violet-400'
                  : accent === 'cyan'   ? 'border-cyan-600 bg-cyan-600/15 text-cyan-400'
                  :                       'border-blue-600 bg-blue-600/15 text-blue-400'
                  : 'border-gray-700 text-gray-500 hover:border-gray-500 hover:text-gray-300'
              }`}>
              {label}
            </button>
          ))}
        </div>

        {/* Single + Walk-Forward: strategy picker + params */}
        {(mode === 'single' || mode === 'walk-forward') && (
          <>
            <div className="space-y-2 pt-1">
              {CATEGORIES.map((cat) => (
                <div key={cat} className="flex flex-wrap items-center gap-2">
                  <span className="text-gray-700 text-xs w-28 shrink-0">{cat}</span>
                  {STRATEGIES.filter((s) => s.category === cat).map((s) => (
                    <button key={s.id} onClick={() => setSelectedStrategy(s.id)}
                      className={`px-2.5 py-1 rounded-lg text-xs font-medium border transition-all ${
                        selectedStrategy === s.id
                          ? 'border-emerald-600 bg-emerald-600/15 text-emerald-400'
                          : 'border-gray-700 text-gray-500 hover:border-gray-600 hover:text-gray-300'
                      }`}>
                      {s.tag}
                    </button>
                  ))}
                </div>
              ))}
            </div>

            <div className="flex flex-wrap gap-3 items-end pt-3 border-t border-gray-800">
              <div className="text-xs text-gray-500 w-full">
                <span className="text-gray-300 font-medium">{stratDef.name}</span> — {stratDef.description}
              </div>
              {stratDef.params.map((p) => (
                <div key={p.key} className="flex flex-col gap-1">
                  <label className="text-gray-500 text-xs uppercase tracking-wider">{p.label}</label>
                  <input type="number"
                    value={strategyParams[selectedStrategy]?.[p.key]?.toFixed(p.decimals) ?? p.min}
                    min={p.min} max={p.max} step={p.step}
                    onChange={(e) => updateParam(selectedStrategy, p.key, parseFloat(e.target.value) || p.min)}
                    className={`${inputCls} w-24 font-mono`} />
                </div>
              ))}
              {mode === 'walk-forward' && (
                <>
                  <div className="flex flex-col gap-1">
                    <label className="text-gray-500 text-xs uppercase tracking-wider">Start Date</label>
                    <input type="date" value={wfStartDate} onChange={(e) => setWfStartDate(e.target.value)} className={inputCls} />
                  </div>
                  <div className="flex flex-col gap-1">
                    <label className="text-gray-500 text-xs uppercase tracking-wider">Folds</label>
                    <input type="number" value={wfNFolds} min={2} max={8} step={1}
                      onChange={(e) => setWfNFolds(parseInt(e.target.value) || 4)}
                      className={`${inputCls} w-20 font-mono`} />
                  </div>
                  <div className="flex flex-col gap-1">
                    <label className="text-gray-500 text-xs uppercase tracking-wider">Train %</label>
                    <input type="number" value={wfTrainRatio} min={40} max={80} step={5}
                      onChange={(e) => setWfTrainRatio(parseInt(e.target.value) || 60)}
                      className={`${inputCls} w-20 font-mono`} />
                  </div>
                </>
              )}
              <button onClick={mode === 'walk-forward' ? runWalkForward : runSingle}
                disabled={loading || !symbol.trim()}
                className={`self-end text-sm font-medium rounded-lg px-6 py-2 border transition-colors ${
                  loading ? 'border-blue-700 text-blue-400 cursor-not-allowed' : 'border-emerald-700 text-emerald-400 hover:bg-emerald-400/10'
                }`}>
                {loading ? 'Running…' : mode === 'walk-forward' ? 'Run Walk-Forward' : 'Run Backtest'}
              </button>
            </div>
          </>
        )}

        {/* Compare: rank mode + run */}
        {mode === 'compare' && (
          <div className="flex flex-wrap items-center gap-2 pt-2">
            <span className="text-gray-500 text-xs uppercase tracking-wider mr-1">Rank by</span>
            {RANK_MODES.map((rm) => (
              <button key={rm.id} onClick={() => setRankMode(rm.id)}
                className={`px-2.5 py-1 rounded-lg text-xs font-medium border transition-all ${
                  rankMode === rm.id ? 'border-amber-600 bg-amber-600/15 text-amber-400' : 'border-gray-700 text-gray-500 hover:border-gray-600 hover:text-gray-300'
                }`}>
                {rm.label}
              </button>
            ))}
            <button onClick={runCompare} disabled={loading || !symbol.trim()}
              className={`ml-auto text-sm font-medium rounded-lg px-6 py-2 border transition-colors ${
                loading ? 'border-blue-700 text-blue-400 cursor-not-allowed' : 'border-amber-700 text-amber-400 hover:bg-amber-400/10'
              }`}>
              {loading ? 'Running…' : 'Compare All Strategies'}
            </button>
          </div>
        )}

        {/* Portfolio mode */}
        {mode === 'portfolio' && (
          <div className="space-y-3 pt-2">
            <div className="flex gap-2">
              {(['dual-momentum', 'risk-parity'] as const).map((pm) => (
                <button key={pm} onClick={() => setPortfolioMode(pm)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition-all ${
                    portfolioMode === pm ? 'border-purple-600 bg-purple-600/15 text-purple-400' : 'border-gray-700 text-gray-500 hover:border-gray-600 hover:text-gray-300'
                  }`}>
                  {pm === 'dual-momentum' ? 'Dual Momentum' : 'Risk Parity'}
                </button>
              ))}
            </div>

            {portfolioMode === 'dual-momentum' && (
              <div className="flex flex-wrap gap-3 items-end pt-2 border-t border-gray-800">
                <div className="text-gray-500 text-xs w-full">Gary Antonacci dual momentum — monthly rotation between two assets or cash proxy.</div>
                {[{ label: 'Asset 1', val: dualSym1, set: setDualSym1 }, { label: 'Asset 2', val: dualSym2, set: setDualSym2 }, { label: 'Cash', val: dualCash, set: setDualCash }].map(({ label, val, set }) => (
                  <div key={label} className="flex flex-col gap-1">
                    <label className="text-gray-500 text-xs uppercase tracking-wider">{label}</label>
                    <input type="text" value={val} onChange={(e) => set(e.target.value.toUpperCase())} className={`${inputCls} w-20 font-mono`} />
                  </div>
                ))}
                <div className="flex flex-col gap-1">
                  <label className="text-gray-500 text-xs uppercase tracking-wider">Lookback (mo)</label>
                  <input type="number" value={dualLookback} min={1} max={24}
                    onChange={(e) => setDualLookback(parseInt(e.target.value) || 12)}
                    className={`${inputCls} w-20 font-mono`} />
                </div>
                <button onClick={runDualMom} disabled={loading}
                  className={`self-end text-sm font-medium rounded-lg px-6 py-2 border transition-colors ${
                    loading ? 'border-blue-700 text-blue-400 cursor-not-allowed' : 'border-purple-700 text-purple-400 hover:bg-purple-400/10'
                  }`}>
                  {loading ? 'Running…' : 'Run Dual Momentum'}
                </button>
              </div>
            )}

            {portfolioMode === 'risk-parity' && (
              <div className="flex flex-wrap gap-3 items-end pt-2 border-t border-gray-800">
                <div className="text-gray-500 text-xs w-full">Inverse-volatility weighting across multiple assets, rebalanced periodically.</div>
                <div className="flex flex-col gap-1 flex-1 min-w-48">
                  <label className="text-gray-500 text-xs uppercase tracking-wider">Symbols (comma-separated)</label>
                  <input type="text" value={rpSymbols} onChange={(e) => setRpSymbols(e.target.value.toUpperCase())}
                    className={`${inputCls} font-mono`} placeholder="SPY,TLT,GLD,DBC" />
                </div>
                <div className="flex flex-col gap-1">
                  <label className="text-gray-500 text-xs uppercase tracking-wider">Rebalance</label>
                  <select value={rpFreq} onChange={(e) => setRpFreq(e.target.value as 'monthly' | 'quarterly')}
                    className={`${inputCls} w-32`}>
                    <option value="monthly">Monthly</option>
                    <option value="quarterly">Quarterly</option>
                  </select>
                </div>
                <button onClick={runRiskParity} disabled={loading}
                  className={`self-end text-sm font-medium rounded-lg px-6 py-2 border transition-colors ${
                    loading ? 'border-blue-700 text-blue-400 cursor-not-allowed' : 'border-purple-700 text-purple-400 hover:bg-purple-400/10'
                  }`}>
                  {loading ? 'Running…' : 'Run Risk Parity'}
                </button>
              </div>
            )}
          </div>
        )}
        {/* Rotation / Portfolio Research config */}
        {mode === 'rotation' && (
          <div className="space-y-4 pt-2">
            <div className="flex flex-wrap gap-3 items-end">
              <div className="flex flex-col gap-1 flex-1 min-w-64">
                <label className="text-gray-500 text-xs uppercase tracking-wider">Universe (comma-separated)</label>
                <input type="text" value={ptUniverse}
                  onChange={(e) => setPtUniverse(e.target.value.toUpperCase())}
                  className={`${inputCls} font-mono`} placeholder="SPY,QQQ,TLT,GLD,AAPL" />
              </div>
              <div className="flex flex-col gap-1">
                <label className="text-gray-500 text-xs uppercase tracking-wider">Benchmark</label>
                <input type="text" value={ptBenchmark}
                  onChange={(e) => setPtBenchmark(e.target.value.toUpperCase())}
                  className={`${inputCls} w-20 font-mono`} />
              </div>
              <div className="flex flex-col gap-1">
                <label className="text-gray-500 text-xs uppercase tracking-wider">Rebalance</label>
                <select value={ptRebalFreq} onChange={(e) => setPtRebalFreq(e.target.value as 'monthly' | 'quarterly')}
                  className={`${inputCls} w-32`}>
                  <option value="monthly">Monthly</option>
                  <option value="quarterly">Quarterly</option>
                </select>
              </div>
            </div>

            {/* Strategy selector */}
            <div className="flex flex-wrap gap-2 items-center pt-1 border-t border-gray-800">
              <span className="text-gray-600 text-xs w-20">Strategy</span>
              {([
                ['momentum_rotation', 'Momentum Rotation', 'Rank by trailing return, hold top N'],
                ['dual_momentum',     'Dual Momentum',     'Relative + absolute momentum; defensive fallback'],
                ['risk_parity',       'Risk Parity',       'Inverse-volatility weights'],
                ['equal_weight',      'Equal Weight',      '1/N across selected universe'],
              ] as [PtStrategy, string, string][]).map(([id, name, desc]) => (
                <button key={id} onClick={() => setPtStrategy(id)}
                  title={desc}
                  className={`px-2.5 py-1 rounded-lg text-xs font-medium border transition-all ${
                    ptStrategy === id ? 'border-cyan-600 bg-cyan-600/15 text-cyan-400' : 'border-gray-700 text-gray-500 hover:border-gray-600 hover:text-gray-300'
                  }`}>
                  {name}
                </button>
              ))}
            </div>

            {/* Strategy-specific params */}
            <div className="flex flex-wrap gap-3 items-end pt-1 border-t border-gray-800">
              {(ptStrategy === 'momentum_rotation' || ptStrategy === 'dual_momentum') && (
                <>
                  <div className="flex flex-col gap-1">
                    <label className="text-gray-500 text-xs uppercase tracking-wider">Lookback (mo)</label>
                    <input type="number" value={ptLookback} min={1} max={24} step={1}
                      onChange={(e) => setPtLookback(parseInt(e.target.value) || 6)}
                      className={`${inputCls} w-20 font-mono`} />
                  </div>
                  <div className="flex flex-col gap-1">
                    <label className="text-gray-500 text-xs uppercase tracking-wider">Top N</label>
                    <input type="number" value={ptTopN} min={1} max={10} step={1}
                      onChange={(e) => setPtTopN(parseInt(e.target.value) || 3)}
                      className={`${inputCls} w-16 font-mono`} />
                  </div>
                  <div className="flex flex-col gap-1">
                    <label className="text-gray-500 text-xs uppercase tracking-wider">Defensive Asset</label>
                    <input type="text" value={ptDefensive}
                      onChange={(e) => setPtDefensive(e.target.value.toUpperCase())}
                      className={`${inputCls} w-20 font-mono`} placeholder="TLT" />
                  </div>
                  <div className="flex items-center gap-2 self-end pb-2">
                    <input type="checkbox" id="ptRiskOff" checked={ptRiskOff}
                      onChange={(e) => setPtRiskOff(e.target.checked)}
                      className="w-4 h-4 accent-cyan-500" />
                    <label htmlFor="ptRiskOff" className="text-gray-400 text-xs cursor-pointer">Risk-off filter</label>
                  </div>
                </>
              )}
              {ptStrategy === 'risk_parity' && (
                <div className="flex flex-col gap-1">
                  <label className="text-gray-500 text-xs uppercase tracking-wider">Max Weight (%)</label>
                  <input type="number" value={ptMaxWeight} min={10} max={90} step={5}
                    onChange={(e) => setPtMaxWeight(parseInt(e.target.value) || 40)}
                    className={`${inputCls} w-24 font-mono`} />
                </div>
              )}
              <div className="flex flex-col gap-1">
                <label className="text-gray-500 text-xs uppercase tracking-wider">Vol Target % <span className="text-gray-700">(0=off)</span></label>
                <input type="number" value={ptVolTarget} min={0} max={40} step={1}
                  onChange={(e) => setPtVolTarget(parseFloat(e.target.value) || 0)}
                  className={`${inputCls} w-24 font-mono`} />
              </div>
              <button onClick={runPortfolioBacktest} disabled={loading}
                className={`self-end text-sm font-medium rounded-lg px-6 py-2 border transition-colors ${
                  loading ? 'border-cyan-700 text-cyan-400 cursor-not-allowed' : 'border-cyan-600 text-cyan-400 hover:bg-cyan-400/10'
                }`}>
                {loading ? 'Running…' : 'Run Portfolio Backtest'}
              </button>
            </div>
          </div>
        )}

        {/* Monte Carlo config */}
        {mode === 'monte-carlo' && (
          <div className="space-y-3 pt-2">
            <div className="text-gray-500 text-xs">
              Runs the selected strategy on the chosen symbol, then bootstraps {mcNSims.toLocaleString()} random return paths of the same length to estimate the distribution of outcomes.
            </div>
            <div className="space-y-2 pt-1">
              {CATEGORIES.map((cat) => (
                <div key={cat} className="flex flex-wrap items-center gap-2">
                  <span className="text-gray-700 text-xs w-28 shrink-0">{cat}</span>
                  {STRATEGIES.filter((s) => s.category === cat).map((s) => (
                    <button key={s.id} onClick={() => setMcStrategy(s.id)}
                      className={`px-2.5 py-1 rounded-lg text-xs font-medium border transition-all ${
                        mcStrategy === s.id
                          ? 'border-cyan-600 bg-cyan-600/15 text-cyan-400'
                          : 'border-gray-700 text-gray-500 hover:border-gray-600 hover:text-gray-300'
                      }`}>
                      {s.tag}
                    </button>
                  ))}
                </div>
              ))}
            </div>
            <div className="flex flex-wrap gap-3 items-end pt-3 border-t border-gray-800">
              <div className="flex flex-col gap-1">
                <label className="text-gray-500 text-xs uppercase tracking-wider">Simulations</label>
                <select value={mcNSims} onChange={(e) => setMcNSims(parseInt(e.target.value))}
                  className={`${inputCls} w-28`}>
                  <option value={500}>500</option>
                  <option value={1000}>1,000</option>
                  <option value={5000}>5,000</option>
                  <option value={10000}>10,000</option>
                </select>
              </div>
              <div className="text-gray-600 text-xs self-end pb-2 flex-1">
                Symbol: <span className="text-gray-400 font-mono">{symbol}</span> · {startDate} → {endDate}
              </div>
              <button onClick={runMonteCarlo} disabled={loading || !symbol.trim()}
                className={`self-end text-sm font-medium rounded-lg px-6 py-2 border transition-colors ${
                  loading ? 'border-cyan-700 text-cyan-400 cursor-not-allowed' : 'border-cyan-600 text-cyan-400 hover:bg-cyan-400/10'
                }`}>
                {loading ? 'Simulating…' : 'Run Monte Carlo'}
              </button>
            </div>
          </div>
        )}

        {/* Auto Analyzer config */}
        {mode === 'auto' && (
          <div className="space-y-3 pt-2">
            <div className="text-gray-500 text-xs">
              Runs all 10 strategies with full parameter grid search, walk-forward out-of-sample validation,
              weighted scoring (35% Sharpe · 25% CAGR · 20% Drawdown · 10% Profit Factor · 10% Reliability),
              stability analysis, and robustness stress tests. <span className="text-yellow-500">May take 30–90 seconds.</span>
            </div>
            <div className="flex flex-wrap gap-3 items-end pt-2 border-t border-gray-800">
              <div className="flex flex-col gap-1">
                <label className="text-gray-500 text-xs uppercase tracking-wider">WF Folds</label>
                <input type="number" value={autoNFolds} min={2} max={5} step={1}
                  onChange={(e) => setAutoNFolds(parseInt(e.target.value) || 3)}
                  className={`${inputCls} w-20 font-mono`} />
              </div>
              <div className="flex flex-col gap-1">
                <label className="text-gray-500 text-xs uppercase tracking-wider">Stop Loss (%)</label>
                <input type="number" value={autoStopLoss} min={0} max={50} step={1}
                  onChange={(e) => setAutoStopLoss(parseFloat(e.target.value) || 0)}
                  className={`${inputCls} w-24 font-mono`} placeholder="0 = off" />
              </div>
              <div className="flex flex-col gap-1">
                <label className="text-gray-500 text-xs uppercase tracking-wider">Take Profit (%)</label>
                <input type="number" value={autoTakeProfit} min={0} max={200} step={5}
                  onChange={(e) => setAutoTakeProfit(parseFloat(e.target.value) || 0)}
                  className={`${inputCls} w-24 font-mono`} placeholder="0 = off" />
              </div>
              <div className="text-gray-600 text-xs self-end pb-2 flex-1 min-w-40">
                Using 4-year window ending {endDate}
              </div>
              <button onClick={runAutoAnalyze} disabled={loading || !symbol.trim()}
                className={`self-end text-sm font-medium rounded-lg px-6 py-2 border transition-colors ${
                  loading ? 'border-violet-700 text-violet-400 cursor-not-allowed' : 'border-violet-600 text-violet-400 hover:bg-violet-400/10'
                }`}>
                {loading ? 'Analyzing…' : 'Run Auto Analysis'}
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Error */}
      {error && <div className="bg-red-900/20 border border-red-800 rounded-xl p-4 text-red-400 text-sm">{error}</div>}

      {/* Loading */}
      {loading && (
        <div className="flex items-center justify-center h-48 gap-3">
          <span className="w-2 h-2 rounded-full bg-violet-400 animate-bounce [animation-delay:0ms]" />
          <span className="w-2 h-2 rounded-full bg-violet-400 animate-bounce [animation-delay:150ms]" />
          <span className="w-2 h-2 rounded-full bg-violet-400 animate-bounce [animation-delay:300ms]" />
          <span className="text-gray-500 text-sm ml-2">
            {mode === 'auto' ? 'Running full strategy analysis — this may take 30–90 seconds…' : 'Computing…'}
          </span>
        </div>
      )}

      {/* ══ SINGLE RESULTS ══ */}
      {r && mode === 'single' && (
        <>
          <div className="flex items-center gap-2 text-sm flex-wrap">
            <span className="font-mono font-bold text-white">{r.symbol}</span>
            <span className="text-gray-600">{r.price_series[0]?.date} → {r.price_series[r.price_series.length - 1]?.date}</span>
            <span className="text-gray-700">·</span>
            <span className="text-blue-400 text-xs font-medium">{r.strategy_name}</span>
            <span className="text-gray-600 text-xs">({Object.entries(r.strategy_params).map(([k, v]) => `${k}=${v}`).join(', ')})</span>
          </div>

          {/* KPI row 1 */}
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
            <MetricCard label="Total Return" value={pct(m!.total_return_pct)} sub={`${usd(m!.start_value)} → ${usd(m!.end_value)}`} accent={m!.total_return_pct >= 0 ? 'green' : 'red'} />
            <MetricCard label="CAGR" value={pct(m!.cagr_pct)} accent={m!.cagr_pct >= 0 ? 'green' : 'red'} />
            <MetricCard label="Sharpe" value={m!.sharpe_ratio.toFixed(2)} accent={m!.sharpe_ratio >= 1 ? 'green' : m!.sharpe_ratio >= 0 ? 'neutral' : 'red'} />
            <MetricCard label="Sortino" value={m!.sortino_ratio.toFixed(2)} accent={m!.sortino_ratio >= 1 ? 'green' : m!.sortino_ratio >= 0 ? 'neutral' : 'red'} />
            <MetricCard label="Calmar" value={m!.calmar_ratio.toFixed(2)} accent={m!.calmar_ratio >= 0.5 ? 'green' : m!.calmar_ratio >= 0 ? 'neutral' : 'red'} />
            <MetricCard label="Profit Factor" value={m!.profit_factor.toFixed(2)} accent={m!.profit_factor >= 1.5 ? 'green' : m!.profit_factor >= 1 ? 'neutral' : 'red'} />
          </div>
          {/* KPI row 2 */}
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
            <MetricCard label="Max Drawdown" value={`${m!.max_drawdown_pct.toFixed(2)}%`} accent={m!.max_drawdown_pct > -10 ? 'green' : m!.max_drawdown_pct > -20 ? 'neutral' : 'red'} />
            <MetricCard label="Volatility" value={`${m!.volatility_pct.toFixed(2)}%`} accent="neutral" />
            <MetricCard label="Ulcer Index" value={`${m!.ulcer_index.toFixed(2)}%`} accent="neutral" />
            <MetricCard label="Recovery Factor" value={m!.recovery_factor.toFixed(2)} accent={m!.recovery_factor >= 2 ? 'green' : m!.recovery_factor >= 0 ? 'neutral' : 'red'} />
            <MetricCard label="Win Rate" value={`${m!.win_rate_pct.toFixed(1)}%`} sub={`${m!.num_trades} trades · avg hold ${m!.avg_holding_days.toFixed(0)}d`} accent={m!.win_rate_pct >= 50 ? 'green' : 'red'} />
            <MetricCard label="Expectancy" value={usd(m!.expectancy)} sub={`Consec W/L: ${m!.max_consec_wins}/${m!.max_consec_losses}`} accent={m!.expectancy >= 0 ? 'green' : 'red'} />
          </div>

          {/* Charts */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
                <h2 className="text-xs text-gray-500 uppercase tracking-wider font-medium">Price — {r.symbol}</h2>
                {overlays.length > 0 && (
                  <div className="flex flex-wrap items-center gap-3 text-xs text-gray-500">
                    {overlays.map((ov) => (
                      <span key={String(ov.key)} className="flex items-center gap-1">
                        <span className="inline-block w-4" style={{ borderTop: `2px ${ov.dash ? 'dashed' : 'solid'} ${ov.color}`, height: 0 }} />
                        {ov.label}
                      </span>
                    ))}
                  </div>
                )}
                <span className="text-xs text-gray-500"><span className="text-emerald-400 font-bold">▲</span> Buy <span className="text-red-400 font-bold ml-1">▼</span> Sell</span>
              </div>
              <ResponsiveContainer width="100%" height={showOscSub ? 200 : 240}>
                <ComposedChart data={r.price_series} margin={{ top: 4, right: 8, left: 8, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                  <XAxis dataKey="date" stroke="#374151" tick={{ fill: '#6b7280', fontSize: 10 }} tickLine={false} interval="preserveStartEnd" tickFormatter={(v: string) => v.slice(0, 7)} />
                  <YAxis stroke="#374151" tick={{ fill: '#6b7280', fontSize: 10 }} tickLine={false} tickFormatter={(v: number) => `$${v.toFixed(0)}`} domain={['auto', 'auto']} width={60} />
                  <Tooltip content={<PriceTooltip />} />
                  <Line type="monotone" dataKey="price" name="Price" stroke="#e5e7eb" strokeWidth={1.5}
                    // eslint-disable-next-line @typescript-eslint/no-explicit-any
                    dot={(props: any) => {
                      const { cx, cy, payload, index } = props as { cx: number; cy: number; payload: PricePoint; index: number }
                      if (buyDates.has(payload.date))  return <polygon key={`b${index}`} points={`${cx},${cy-9} ${cx-5},${cy} ${cx+5},${cy}`} fill="#34d399" />
                      if (sellDates.has(payload.date)) return <polygon key={`s${index}`} points={`${cx},${cy+9} ${cx-5},${cy} ${cx+5},${cy}`} fill="#f87171" />
                      return <circle key={`d${index}`} r={0} cx={cx} cy={cy} />
                    }}
                    activeDot={{ r: 4 }} />
                  {overlays.map((ov) => (
                    <Line key={String(ov.key)} type="monotone" dataKey={String(ov.key)} name={ov.label}
                      stroke={ov.color} strokeWidth={1.5} strokeDasharray={ov.dash} dot={false} connectNulls={false} />
                  ))}
                </ComposedChart>
              </ResponsiveContainer>
              {showOscSub && (
                <div className="mt-2 border-t border-gray-800 pt-2">
                  <div className="text-xs text-gray-600 mb-1">{selectedStrategy === 'connors_rsi' ? 'Connors RSI' : `RSI (${strategyParams.rsi_mean_reversion?.rsi_period ?? 14})`}</div>
                  <ResponsiveContainer width="100%" height={80}>
                    <ComposedChart data={r.price_series} margin={{ top: 4, right: 8, left: 8, bottom: 0 }}>
                      <XAxis dataKey="date" hide />
                      <YAxis domain={[0, 100]} tick={{ fill: '#6b7280', fontSize: 9 }} tickLine={false} axisLine={false} width={28} ticks={[oscOversold, 50, oscOverbought]} />
                      <Tooltip content={<OscTooltip />} />
                      <ReferenceLine y={oscOversold}   stroke="#34d399" strokeDasharray="3 2" strokeWidth={1} />
                      <ReferenceLine y={oscOverbought} stroke="#f87171" strokeDasharray="3 2" strokeWidth={1} />
                      <Line type="monotone" dataKey={oscDataKey}
                        stroke={selectedStrategy === 'connors_rsi' ? '#22d3ee' : '#a78bfa'}
                        strokeWidth={1.5} dot={false} connectNulls={false} />
                    </ComposedChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>

            <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
              <h2 className="text-xs text-gray-500 uppercase tracking-wider font-medium mb-4">Equity Curve</h2>
              <ResponsiveContainer width="100%" height={showOscSub ? 314 : 240}>
                <AreaChart data={r.equity_curve} margin={{ top: 4, right: 8, left: 8, bottom: 4 }}>
                  <defs>
                    <linearGradient id="btEqGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%"  stopColor="#34d399" stopOpacity={0.25} />
                      <stop offset="95%" stopColor="#34d399" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                  <XAxis dataKey="date" stroke="#374151" tick={{ fill: '#6b7280', fontSize: 10 }} tickLine={false} interval="preserveStartEnd" tickFormatter={(v: string) => v.slice(0, 7)} />
                  <YAxis stroke="#374151" tick={{ fill: '#6b7280', fontSize: 10 }} tickLine={false} tickFormatter={(v: number) => `$${(v / 1000).toFixed(1)}k`} domain={['auto', 'auto']} width={60} />
                  <Tooltip content={<EquityTooltip />} />
                  <Area type="monotone" dataKey="portfolio_value" stroke="#34d399" strokeWidth={2} fill="url(#btEqGrad)" dot={false} activeDot={{ r: 4, fill: '#34d399', stroke: '#030712' }} />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Trade log */}
          <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
            <h2 className="text-xs text-gray-500 uppercase tracking-wider font-medium mb-4">
              Trade Log <span className="font-normal text-gray-600 ml-1">({r.trades.length})</span>
              <span className="ml-4 text-gray-700 font-normal">· Largest W: {usd(m!.largest_win)} · Largest L: {usd(m!.largest_loss)} · Avg hold: {m!.avg_holding_days.toFixed(0)}d</span>
            </h2>
            {r.trades.length > 0 ? (
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="text-gray-600 text-xs border-b border-gray-800">
                      <th className="text-left pb-2.5 pr-4">#</th>
                      <th className="text-left pb-2.5 pr-4">Entry</th>
                      <th className="text-left pb-2.5 pr-4">Exit</th>
                      <th className="text-right pb-2.5 pr-4">Entry $</th>
                      <th className="text-right pb-2.5 pr-4">Exit $</th>
                      <th className="text-right pb-2.5 pr-4">Shares</th>
                      <th className="text-right pb-2.5 pr-4">P&amp;L</th>
                      <th className="text-right pb-2.5">Return</th>
                    </tr>
                  </thead>
                  <tbody>
                    {r.trades.map((t, i) => (
                      <tr key={i} className="border-b border-gray-800/40 hover:bg-gray-800/20">
                        <td className="py-2.5 pr-4 text-gray-700 font-mono text-xs">{i + 1}</td>
                        <td className="py-2.5 pr-4 font-mono text-gray-400 text-xs">{t.entry_date}</td>
                        <td className="py-2.5 pr-4 font-mono text-gray-400 text-xs">{t.exit_date}{t.open_at_end && <span className="ml-1 text-yellow-500">(forced)</span>}</td>
                        <td className="py-2.5 pr-4 text-right font-mono text-gray-300">{usd(t.entry_price)}</td>
                        <td className="py-2.5 pr-4 text-right font-mono text-gray-300">{usd(t.exit_price)}</td>
                        <td className="py-2.5 pr-4 text-right font-mono text-gray-500">{t.shares}</td>
                        <td className={`py-2.5 pr-4 text-right font-mono font-semibold ${t.pnl >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>{t.pnl >= 0 ? '+' : ''}{usd(t.pnl)}</td>
                        <td className={`py-2.5 text-right font-mono ${t.return_pct >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>{pct(t.return_pct)}</td>
                      </tr>
                    ))}
                  </tbody>
                  <tfoot>
                    <tr className="border-t border-gray-700">
                      <td colSpan={6} className="pt-3 text-gray-500 text-xs">Total P&amp;L</td>
                      <td className={`pt-3 text-right font-mono font-bold ${r.trades.reduce((s, t) => s + t.pnl, 0) >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>
                        {r.trades.reduce((s, t) => s + t.pnl, 0) >= 0 ? '+' : ''}{usd(r.trades.reduce((s, t) => s + t.pnl, 0))}
                      </td>
                      <td />
                    </tr>
                  </tfoot>
                </table>
              </div>
            ) : (
              <div className="h-20 flex items-center justify-center text-gray-600 text-sm">No trades generated — try adjusting the parameters or date range</div>
            )}
          </div>
        </>
      )}

      {/* ══ COMPARE RESULTS ══ */}
      {compareResult && mode === 'compare' && (
        <>
          <div className="flex items-center gap-2 text-sm flex-wrap">
            <span className="font-mono font-bold text-white">{compareResult.symbol}</span>
            <span className="text-gray-600">{compareResult.date_range.start} → {compareResult.date_range.end}</span>
            <span className="text-gray-700">·</span>
            <span className="text-amber-400 text-xs">Ranked by {RANK_MODES.find((rm) => rm.id === compareResult.rank_mode)?.label}</span>
            <span className="text-gray-500 text-xs">· click header to re-sort · click row for detail view</span>
          </div>
          <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="text-gray-600 text-xs border-b border-gray-800">
                    <th className="text-left pb-2.5 pr-3">Rank</th>
                    <th className="text-left pb-2.5 pr-3">Strategy</th>
                    <th className="pb-2.5 pr-3 text-left">Curve</th>
                    <SortTh k="total_return_pct">Return</SortTh>
                    <SortTh k="cagr_pct">CAGR</SortTh>
                    <SortTh k="sharpe_ratio">Sharpe</SortTh>
                    <SortTh k="sortino_ratio">Sortino</SortTh>
                    <SortTh k="calmar_ratio">Calmar</SortTh>
                    <SortTh k="max_drawdown_pct">Max DD</SortTh>
                    <SortTh k="profit_factor">PF</SortTh>
                    <SortTh k="win_rate_pct">Win%</SortTh>
                    <th className="text-right pb-2.5">Trades</th>
                  </tr>
                </thead>
                <tbody>
                  {rankedStrategies.map((s) => {
                    const def = STRATEGIES.find((d) => d.id === s.strategy)
                    return (
                      <tr key={s.strategy} className="border-b border-gray-800/40 hover:bg-gray-800/30 cursor-pointer group"
                          onClick={() => { setMode('single'); setSelectedStrategy(s.strategy as StrategyId); setSingleResult(null) }}>
                        <td className="py-3 pr-3">
                          <span className={`inline-block font-bold text-xs px-2 py-0.5 rounded font-mono ${
                            s.rank === 1 ? 'bg-yellow-400/20 text-yellow-400' : s.rank === 2 ? 'bg-gray-400/20 text-gray-300' : s.rank === 3 ? 'bg-orange-700/20 text-orange-400' : 'bg-gray-800 text-gray-600'
                          }`}>#{s.rank}</span>
                        </td>
                        <td className="py-3 pr-3">
                          <div className="font-medium text-white group-hover:text-blue-400 transition-colors">{s.name}</div>
                          {def && <div className="text-gray-600 text-xs mt-0.5">{def.description}</div>}
                          <div className="text-gray-700 text-xs">{s.category}</div>
                        </td>
                        <td className="py-3 pr-3"><Sparkline curve={s.equity_curve} /></td>
                        <td className={`py-3 pr-3 text-right font-mono font-semibold ${mc(s.metrics.total_return_pct, 'high')}`}>{pct(s.metrics.total_return_pct)}</td>
                        <td className={`py-3 pr-3 text-right font-mono ${mc(s.metrics.cagr_pct, 'high')}`}>{pct(s.metrics.cagr_pct)}</td>
                        <td className={`py-3 pr-3 text-right font-mono font-semibold ${mc(s.metrics.sharpe_ratio, 'high')}`}>{s.metrics.sharpe_ratio.toFixed(2)}</td>
                        <td className={`py-3 pr-3 text-right font-mono ${mc(s.metrics.sortino_ratio, 'high')}`}>{s.metrics.sortino_ratio.toFixed(2)}</td>
                        <td className={`py-3 pr-3 text-right font-mono ${mc(s.metrics.calmar_ratio, 'high')}`}>{s.metrics.calmar_ratio.toFixed(2)}</td>
                        <td className={`py-3 pr-3 text-right font-mono ${mc(s.metrics.max_drawdown_pct, 'low')}`}>{s.metrics.max_drawdown_pct.toFixed(2)}%</td>
                        <td className={`py-3 pr-3 text-right font-mono ${mc(s.metrics.profit_factor - 1, 'high')}`}>{s.metrics.profit_factor.toFixed(2)}</td>
                        <td className={`py-3 pr-3 text-right font-mono ${mc(s.metrics.win_rate_pct - 50, 'high')}`}>{s.metrics.win_rate_pct.toFixed(1)}%</td>
                        <td className="py-3 text-right font-mono text-gray-400">{s.metrics.num_trades}</td>
                      </tr>
                    )
                  })}
                </tbody>
                {buyHold && (
                  <tbody>
                    <tr><td colSpan={12} className="pt-4 pb-1">
                      <div className="flex items-center gap-2"><div className="flex-1 h-px bg-gray-800" /><span className="text-gray-600 text-xs">Benchmark</span><div className="flex-1 h-px bg-gray-800" /></div>
                    </td></tr>
                    <tr className="text-gray-500">
                      <td className="py-2.5 pr-3"><span className="text-gray-700 text-xs font-mono">—</span></td>
                      <td className="py-2.5 pr-3"><div className="font-medium text-gray-400">Buy &amp; Hold</div><div className="text-gray-700 text-xs">Hold entire period</div></td>
                      <td className="py-2.5 pr-3"><Sparkline curve={buyHold.equity_curve} /></td>
                      <td className={`py-2.5 pr-3 text-right font-mono font-semibold ${mc(buyHold.metrics.total_return_pct, 'high')}`}>{pct(buyHold.metrics.total_return_pct)}</td>
                      <td className={`py-2.5 pr-3 text-right font-mono ${mc(buyHold.metrics.cagr_pct, 'high')}`}>{pct(buyHold.metrics.cagr_pct)}</td>
                      <td className={`py-2.5 pr-3 text-right font-mono font-semibold ${mc(buyHold.metrics.sharpe_ratio, 'high')}`}>{buyHold.metrics.sharpe_ratio.toFixed(2)}</td>
                      <td className={`py-2.5 pr-3 text-right font-mono ${mc(buyHold.metrics.sortino_ratio, 'high')}`}>{buyHold.metrics.sortino_ratio.toFixed(2)}</td>
                      <td className={`py-2.5 pr-3 text-right font-mono ${mc(buyHold.metrics.calmar_ratio, 'high')}`}>{buyHold.metrics.calmar_ratio.toFixed(2)}</td>
                      <td className={`py-2.5 pr-3 text-right font-mono ${mc(buyHold.metrics.max_drawdown_pct, 'low')}`}>{buyHold.metrics.max_drawdown_pct.toFixed(2)}%</td>
                      <td colSpan={3} className="py-2.5 text-center text-gray-700">—</td>
                    </tr>
                  </tbody>
                )}
              </table>
            </div>
          </div>
        </>
      )}

      {/* ══ WALK-FORWARD RESULTS ══ */}
      {wfResult && mode === 'walk-forward' && (
        <>
          <div className="flex items-center gap-2 text-sm flex-wrap">
            <span className="font-mono font-bold text-white">{wfResult.symbol}</span>
            <span className="text-gray-700">·</span>
            <span className="text-blue-400 text-xs">{wfResult.strategy_name}</span>
            <span className="text-gray-600 text-xs">· {wfResult.n_folds} folds · {wfTrainRatio}% train / {100 - wfTrainRatio}% test</span>
          </div>

          {Object.keys(wfResult.aggregate_metrics).length > 0 && (
            <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-3">
              {[
                { key: 'avg_total_return_pct', label: 'Avg Return',  fmt: pct },
                { key: 'avg_cagr_pct',          label: 'Avg CAGR',   fmt: pct },
                { key: 'avg_sharpe_ratio',       label: 'Avg Sharpe', fmt: (v: number) => v.toFixed(2) },
                { key: 'avg_sortino_ratio',      label: 'Avg Sortino',fmt: (v: number) => v.toFixed(2) },
                { key: 'avg_max_drawdown_pct',   label: 'Avg Max DD', fmt: (v: number) => `${v.toFixed(2)}%` },
                { key: 'avg_win_rate_pct',       label: 'Avg Win%',   fmt: (v: number) => `${v.toFixed(1)}%` },
                { key: 'avg_profit_factor',      label: 'Avg PF',     fmt: (v: number) => v.toFixed(2) },
              ].map(({ key, label, fmt }) => {
                const v = wfResult.aggregate_metrics[key] ?? 0
                const stdKey = 'std_' + key.slice(4)
                const isDd = key.includes('drawdown')
                return (
                  <MetricCard key={key} label={label} value={fmt(v)}
                    sub={`σ ${fmt(wfResult.aggregate_metrics[stdKey] ?? 0)}`}
                    accent={isDd ? (v > -10 ? 'green' : 'red') : v >= 0 ? 'green' : 'red'} />
                )
              })}
            </div>
          )}

          <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
            <h2 className="text-xs text-gray-500 uppercase tracking-wider font-medium mb-4">Fold Results</h2>
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="text-gray-600 text-xs border-b border-gray-800">
                    <th className="text-left pb-2.5 pr-3">Fold</th>
                    <th className="text-left pb-2.5 pr-3">Test Period</th>
                    <th className="text-right pb-2.5 pr-3">Bars</th>
                    <th className="text-right pb-2.5 pr-3">Trades</th>
                    <th className="text-right pb-2.5 pr-3">Return</th>
                    <th className="text-right pb-2.5 pr-3">Sharpe</th>
                    <th className="text-right pb-2.5 pr-3">Sortino</th>
                    <th className="text-right pb-2.5 pr-3">Max DD</th>
                    <th className="text-right pb-2.5 pr-3">Win%</th>
                    <th className="text-right pb-2.5">Curve</th>
                  </tr>
                </thead>
                <tbody>
                  {wfResult.folds.map((fold) => (
                    <tr key={fold.fold} className="border-b border-gray-800/40 hover:bg-gray-800/20">
                      <td className="py-3 pr-3 font-mono text-gray-300 font-bold">F{fold.fold}</td>
                      <td className="py-3 pr-3 font-mono text-gray-400 text-xs">{fold.test_start} → {fold.test_end}</td>
                      <td className="py-3 pr-3 text-right font-mono text-gray-500 text-xs">{fold.test_bars}</td>
                      <td className="py-3 pr-3 text-right font-mono text-gray-400 text-xs">{fold.num_trades}</td>
                      <td className={`py-3 pr-3 text-right font-mono text-xs font-semibold ${mc(fold.metrics.total_return_pct ?? 0, 'high')}`}>{fold.metrics.total_return_pct != null ? pct(fold.metrics.total_return_pct) : '—'}</td>
                      <td className={`py-3 pr-3 text-right font-mono text-xs ${mc(fold.metrics.sharpe_ratio ?? 0, 'high')}`}>{fold.metrics.sharpe_ratio != null ? fold.metrics.sharpe_ratio.toFixed(2) : '—'}</td>
                      <td className={`py-3 pr-3 text-right font-mono text-xs ${mc(fold.metrics.sortino_ratio ?? 0, 'high')}`}>{fold.metrics.sortino_ratio != null ? fold.metrics.sortino_ratio.toFixed(2) : '—'}</td>
                      <td className={`py-3 pr-3 text-right font-mono text-xs ${mc(fold.metrics.max_drawdown_pct ?? 0, 'low')}`}>{fold.metrics.max_drawdown_pct != null ? `${fold.metrics.max_drawdown_pct.toFixed(2)}%` : '—'}</td>
                      <td className={`py-3 pr-3 text-right font-mono text-xs ${mc((fold.metrics.win_rate_pct ?? 0) - 50, 'high')}`}>{fold.metrics.win_rate_pct != null ? `${fold.metrics.win_rate_pct.toFixed(1)}%` : '—'}</td>
                      <td className="py-3"><Sparkline curve={fold.equity_curve} /></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}

      {/* ══ DUAL MOMENTUM RESULTS ══ */}
      {dualResult && mode === 'portfolio' && portfolioMode === 'dual-momentum' && (
        <>
          <div className="flex items-center gap-3 text-sm flex-wrap">
            <span className="font-mono font-bold text-white">{dualResult.symbol1} / {dualResult.symbol2}</span>
            <span className="text-gray-700">·</span>
            <span className="text-purple-400 text-xs">Dual Momentum ({dualResult.lookback_months}mo lookback)</span>
            <span className="text-gray-600 text-xs">· {dualResult.time_in_market_pct.toFixed(1)}% time in market</span>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
            <MetricCard label="Total Return" value={pct(dualResult.metrics.total_return_pct)} accent={dualResult.metrics.total_return_pct >= 0 ? 'green' : 'red'} />
            <MetricCard label="CAGR" value={pct(dualResult.metrics.cagr_pct)} accent={dualResult.metrics.cagr_pct >= 0 ? 'green' : 'red'} />
            <MetricCard label="Sharpe" value={dualResult.metrics.sharpe_ratio.toFixed(2)} accent={dualResult.metrics.sharpe_ratio >= 1 ? 'green' : 'neutral'} />
            <MetricCard label="Max Drawdown" value={`${dualResult.metrics.max_drawdown_pct.toFixed(2)}%`} accent={dualResult.metrics.max_drawdown_pct > -15 ? 'green' : 'red'} />
            <MetricCard label="Time in Market" value={`${dualResult.time_in_market_pct.toFixed(1)}%`} accent="neutral" />
          </div>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
              <h2 className="text-xs text-gray-500 uppercase tracking-wider font-medium mb-4">Portfolio Equity</h2>
              <ResponsiveContainer width="100%" height={240}>
                <AreaChart data={dualResult.equity_curve} margin={{ top: 4, right: 8, left: 8, bottom: 4 }}>
                  <defs>
                    <linearGradient id="dmGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#c084fc" stopOpacity={0.25} />
                      <stop offset="95%" stopColor="#c084fc" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                  <XAxis dataKey="date" stroke="#374151" tick={{ fill: '#6b7280', fontSize: 10 }} tickLine={false} interval="preserveStartEnd" tickFormatter={(v: string) => v.slice(0, 7)} />
                  <YAxis stroke="#374151" tick={{ fill: '#6b7280', fontSize: 10 }} tickLine={false} tickFormatter={(v: number) => `$${(v / 1000).toFixed(1)}k`} domain={['auto', 'auto']} width={60} />
                  <Tooltip content={<EquityTooltip />} />
                  <Area type="monotone" dataKey="portfolio_value" stroke="#c084fc" strokeWidth={2} fill="url(#dmGrad)" dot={false} />
                </AreaChart>
              </ResponsiveContainer>
            </div>
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
              <h2 className="text-xs text-gray-500 uppercase tracking-wider font-medium mb-4">Rotation History</h2>
              <div className="overflow-y-auto max-h-[240px]">
                <table className="w-full text-sm">
                  <thead className="sticky top-0 bg-gray-900">
                    <tr className="text-gray-600 text-xs border-b border-gray-800">
                      <th className="text-left pb-2 pr-3">Date</th>
                      <th className="text-left pb-2 pr-3">Held</th>
                      <th className="text-right pb-2 pr-3">{dualResult.symbol1}</th>
                      <th className="text-right pb-2 pr-3">{dualResult.symbol2}</th>
                      <th className="text-right pb-2">Cash</th>
                    </tr>
                  </thead>
                  <tbody>
                    {dualResult.rotation_history.map((row, i) => (
                      <tr key={i} className="border-b border-gray-800/30 hover:bg-gray-800/20">
                        <td className="py-1.5 pr-3 font-mono text-gray-400 text-xs">{row.date.slice(0, 7)}</td>
                        <td className="py-1.5 pr-3">
                          <span className={`text-xs font-mono font-bold ${row.held === dualResult.symbol1 ? 'text-blue-400' : row.held === dualResult.symbol2 ? 'text-amber-400' : 'text-gray-500'}`}>{row.held}</span>
                        </td>
                        <td className={`py-1.5 pr-3 text-right font-mono text-xs ${mc(row.ret_sym1, 'high')}`}>{pct(row.ret_sym1)}</td>
                        <td className={`py-1.5 pr-3 text-right font-mono text-xs ${mc(row.ret_sym2, 'high')}`}>{pct(row.ret_sym2)}</td>
                        <td className={`py-1.5 text-right font-mono text-xs ${mc(row.ret_cash, 'high')}`}>{pct(row.ret_cash)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </>
      )}

      {/* ══ RISK PARITY RESULTS ══ */}
      {rpResult && mode === 'portfolio' && portfolioMode === 'risk-parity' && (
        <>
          <div className="flex items-center gap-3 text-sm flex-wrap">
            <span className="font-mono font-bold text-white">{rpResult.symbols.join(' / ')}</span>
            <span className="text-gray-700">·</span>
            <span className="text-purple-400 text-xs">Risk Parity ({rpResult.rebalance_freq})</span>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
            <MetricCard label="Total Return" value={pct(rpResult.metrics.total_return_pct)} accent={rpResult.metrics.total_return_pct >= 0 ? 'green' : 'red'} />
            <MetricCard label="CAGR" value={pct(rpResult.metrics.cagr_pct)} accent={rpResult.metrics.cagr_pct >= 0 ? 'green' : 'red'} />
            <MetricCard label="Sharpe" value={rpResult.metrics.sharpe_ratio.toFixed(2)} accent={rpResult.metrics.sharpe_ratio >= 1 ? 'green' : 'neutral'} />
            <MetricCard label="Sortino" value={rpResult.metrics.sortino_ratio.toFixed(2)} accent={rpResult.metrics.sortino_ratio >= 1 ? 'green' : 'neutral'} />
            <MetricCard label="Max Drawdown" value={`${rpResult.metrics.max_drawdown_pct.toFixed(2)}%`} accent={rpResult.metrics.max_drawdown_pct > -15 ? 'green' : 'red'} />
          </div>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
              <h2 className="text-xs text-gray-500 uppercase tracking-wider font-medium mb-4">Portfolio Equity</h2>
              <ResponsiveContainer width="100%" height={240}>
                <AreaChart data={rpResult.equity_curve} margin={{ top: 4, right: 8, left: 8, bottom: 4 }}>
                  <defs>
                    <linearGradient id="rpGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#c084fc" stopOpacity={0.25} />
                      <stop offset="95%" stopColor="#c084fc" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                  <XAxis dataKey="date" stroke="#374151" tick={{ fill: '#6b7280', fontSize: 10 }} tickLine={false} interval="preserveStartEnd" tickFormatter={(v: string) => v.slice(0, 7)} />
                  <YAxis stroke="#374151" tick={{ fill: '#6b7280', fontSize: 10 }} tickLine={false} tickFormatter={(v: number) => `$${(v / 1000).toFixed(1)}k`} domain={['auto', 'auto']} width={60} />
                  <Tooltip content={<EquityTooltip />} />
                  <Area type="monotone" dataKey="portfolio_value" stroke="#c084fc" strokeWidth={2} fill="url(#rpGrad)" dot={false} />
                </AreaChart>
              </ResponsiveContainer>
            </div>
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
              <h2 className="text-xs text-gray-500 uppercase tracking-wider font-medium mb-4">
                Allocation History <span className="text-gray-700 font-normal">({rpResult.allocation_history.length} rebalances)</span>
              </h2>
              <div className="overflow-y-auto max-h-[240px]">
                <table className="w-full text-sm">
                  <thead className="sticky top-0 bg-gray-900">
                    <tr className="text-gray-600 text-xs border-b border-gray-800">
                      <th className="text-left pb-2 pr-3">Date</th>
                      {rpResult.symbols.map((s) => <th key={s} className="text-right pb-2 pr-3">{s}</th>)}
                    </tr>
                  </thead>
                  <tbody>
                    {rpResult.allocation_history.map((row, i) => (
                      <tr key={i} className="border-b border-gray-800/30 hover:bg-gray-800/20">
                        <td className="py-1.5 pr-3 font-mono text-gray-400 text-xs">{String(row.date).slice(0, 7)}</td>
                        {rpResult.symbols.map((s) => (
                          <td key={s} className="py-1.5 pr-3 text-right font-mono text-xs text-gray-300">
                            {((row[s] as number) * 100).toFixed(1)}%
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </>
      )}

      {/* ══ AUTO ANALYZER RESULTS ══ */}
      {autoResult && mode === 'auto' && (() => {
        const ar  = autoResult
        const rec = ar.recommendation
        const bh  = ar.buy_and_hold
        const stab = rec.stability ?? {}
        const rob  = rec.robustness ?? {}
        const confColor = rec.confidence === 'High' ? 'text-emerald-400 border-emerald-700 bg-emerald-900/20'
                        : rec.confidence === 'Medium' ? 'text-yellow-400 border-yellow-700 bg-yellow-900/20'
                        : 'text-red-400 border-red-700 bg-red-900/20'

        return (
          <>
            {/* Header */}
            <div className="flex items-center gap-3 flex-wrap">
              <span className="font-mono font-bold text-white text-lg">{ar.symbol}</span>
              <span className="text-gray-600">{ar.date_range.start} → {ar.date_range.end}</span>
              <span className="text-gray-700">·</span>
              <span className="text-violet-400 text-xs">{ar.n_strategies_tested} strategies · {ar.total_combos_tested} parameter combinations</span>
            </div>

            {/* No-winner banner */}
            {ar.no_strategy_beats_bh && (
              <div className="bg-yellow-900/20 border border-yellow-700 rounded-xl p-4 text-yellow-400 text-sm">
                No active strategy outperformed Buy &amp; Hold on a risk-adjusted basis for {ar.symbol} over this period.
                The recommendation below is the best available, but a passive strategy may be more suitable.
              </div>
            )}

            {/* Recommendation card */}
            <div className={`border rounded-xl p-5 ${confColor}`}>
              <div className="flex flex-wrap items-start justify-between gap-4">
                <div>
                  <div className="flex items-center gap-3 mb-2">
                    <span className="text-xs uppercase tracking-wider opacity-60">Recommended Strategy</span>
                    <span className={`text-xs font-bold border rounded px-2 py-0.5 ${confColor}`}>{rec.confidence} Confidence</span>
                  </div>
                  <div className="text-2xl font-bold text-white">{rec.strategy_name}</div>
                  <div className="text-xs opacity-60 mt-1 font-mono">
                    {Object.entries(rec.best_params).map(([k, v]) => `${k}=${v}`).join(' · ')}
                  </div>
                </div>
                <div className="text-right">
                  <div className="text-xs opacity-60 uppercase tracking-wider">Composite Score</div>
                  <div className="text-3xl font-mono font-bold text-white">{(rec.score * 100).toFixed(1)}</div>
                  <div className="text-xs opacity-50">out of 100</div>
                </div>
              </div>
              <p className="text-sm opacity-80 mt-4 leading-relaxed">{rec.reason}</p>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 mt-4">
                <div>
                  <div className="text-xs font-semibold uppercase tracking-wider opacity-60 mb-1">Performs well in</div>
                  <ul className="space-y-0.5">
                    {rec.performs_well_in.map((s, i) => <li key={i} className="text-xs opacity-80 flex gap-1.5"><span className="opacity-50">+</span>{s}</li>)}
                  </ul>
                </div>
                <div>
                  <div className="text-xs font-semibold uppercase tracking-wider opacity-60 mb-1">Fails in</div>
                  <ul className="space-y-0.5">
                    {rec.fails_in.map((s, i) => <li key={i} className="text-xs opacity-80 flex gap-1.5"><span className="opacity-50">−</span>{s}</li>)}
                  </ul>
                </div>
              </div>
              {rec.warnings.length > 0 && (
                <div className="mt-4 space-y-1">
                  {rec.warnings.map((w, i) => (
                    <div key={i} className="text-xs opacity-70 flex gap-1.5"><span>⚠</span>{w}</div>
                  ))}
                </div>
              )}
              {rec.key_risks.length > 0 && (
                <div className="mt-3 space-y-1">
                  {rec.key_risks.map((kr, i) => (
                    <div key={i} className="text-xs opacity-60 flex gap-1.5"><span>⛔</span>{kr}</div>
                  ))}
                </div>
              )}
              <div className="mt-4 border-t border-current/20 pt-3">
                <span className="text-xs font-semibold uppercase tracking-wider opacity-60 mr-2">Next action:</span>
                <span className="text-xs opacity-80">{rec.next_action}</span>
              </div>
            </div>

            {/* OOS metrics vs B&H */}
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
              {[
                { label: 'OOS Sharpe',    val: rec.oos_metrics.sharpe_ratio,     fmt: (v: number) => v.toFixed(2),        bhv: bh.metrics.sharpe_ratio,     better: 'high' as const },
                { label: 'OOS CAGR',      val: rec.oos_metrics.cagr_pct,         fmt: pct,                                bhv: bh.metrics.cagr_pct,         better: 'high' as const },
                { label: 'OOS Max DD',    val: rec.oos_metrics.max_drawdown_pct, fmt: (v: number) => `${v.toFixed(1)}%`,  bhv: bh.metrics.max_drawdown_pct, better: 'low'  as const },
                { label: 'OOS Win%',      val: rec.oos_metrics.win_rate_pct,     fmt: (v: number) => `${v.toFixed(1)}%`,  bhv: null,                        better: 'high' as const },
                { label: 'OOS Trades',    val: rec.oos_metrics.num_trades,       fmt: (v: number) => v.toFixed(0),        bhv: null,                        better: 'high' as const },
                { label: 'Robustness',    val: (rob.stability_score ?? 0) * 100, fmt: (v: number) => `${v.toFixed(0)}%`,  bhv: null,                        better: 'high' as const },
              ].map(({ label, val, fmt, bhv, better }) => {
                const beats = bhv == null ? null : better === 'high' ? val > bhv : val < bhv
                const accent = beats == null ? 'neutral' : beats ? 'green' : 'red'
                return (
                  <MetricCard key={label} label={label} value={fmt(val)}
                    sub={bhv != null ? `B&H: ${fmt(bhv)}${beats ? ' ✓' : ' ✗'}` : undefined}
                    accent={accent} />
                )
              })}
            </div>

            {/* Equity curve: winner vs B&H */}
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
              <h2 className="text-xs text-gray-500 uppercase tracking-wider font-medium mb-4">
                Full-Period Equity — {rec.strategy_name} vs Buy &amp; Hold
              </h2>
              <ResponsiveContainer width="100%" height={220}>
                <ComposedChart margin={{ top: 4, right: 8, left: 8, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                  <XAxis dataKey="date" stroke="#374151" tick={{ fill: '#6b7280', fontSize: 10 }}
                    tickLine={false} interval="preserveStartEnd" tickFormatter={(v: string) => v.slice(0, 7)} />
                  <YAxis stroke="#374151" tick={{ fill: '#6b7280', fontSize: 10 }} tickLine={false}
                    tickFormatter={(v: number) => `$${(v / 1000).toFixed(1)}k`} domain={['auto', 'auto']} width={60} />
                  <Tooltip content={<EquityTooltip />} />
                  <Line data={rec.equity_curve} type="monotone" dataKey="portfolio_value" name="Strategy"
                    stroke="#a78bfa" strokeWidth={2} dot={false} />
                  <Line data={bh.equity_curve} type="monotone" dataKey="portfolio_value" name="Buy & Hold"
                    stroke="#6b7280" strokeWidth={1.5} strokeDasharray="5 3" dot={false} />
                </ComposedChart>
              </ResponsiveContainer>
            </div>

            {/* Yearly performance + Rolling Sharpe */}
            {stab.yearly_performance && stab.yearly_performance.length > 0 && (
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
                  <h2 className="text-xs text-gray-500 uppercase tracking-wider font-medium mb-4">Annual Returns</h2>
                  <div className="space-y-1.5">
                    {stab.yearly_performance.map((y) => (
                      <div key={y.year} className="flex items-center gap-3">
                        <span className="text-gray-500 text-xs font-mono w-10">{y.year}</span>
                        <div className="flex-1 bg-gray-800 rounded-full h-2 overflow-hidden">
                          <div className={`h-full rounded-full ${y.return_pct >= 0 ? 'bg-emerald-500' : 'bg-red-500'}`}
                            style={{ width: `${Math.min(100, Math.abs(y.return_pct) * 2)}%`, marginLeft: y.return_pct < 0 ? 'auto' : undefined }} />
                        </div>
                        <span className={`text-xs font-mono w-16 text-right ${y.return_pct >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>{pct(y.return_pct)}</span>
                      </div>
                    ))}
                  </div>
                </div>
                {stab.rolling_sharpe && stab.rolling_sharpe.length > 0 && (
                  <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
                    <h2 className="text-xs text-gray-500 uppercase tracking-wider font-medium mb-4">Rolling 63-Day Sharpe</h2>
                    <ResponsiveContainer width="100%" height={180}>
                      <ComposedChart data={stab.rolling_sharpe} margin={{ top: 4, right: 8, left: 8, bottom: 4 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                        <XAxis dataKey="date" stroke="#374151" tick={{ fill: '#6b7280', fontSize: 9 }} tickLine={false}
                          interval="preserveStartEnd" tickFormatter={(v: string) => v.slice(0, 7)} />
                        <YAxis stroke="#374151" tick={{ fill: '#6b7280', fontSize: 9 }} tickLine={false} width={36} />
                        <Tooltip content={<OscTooltip />} />
                        <ReferenceLine y={0} stroke="#374151" />
                        <ReferenceLine y={1} stroke="#34d399" strokeDasharray="3 2" strokeOpacity={0.4} />
                        <Line type="monotone" dataKey="value" stroke="#818cf8" strokeWidth={1.5} dot={false} />
                      </ComposedChart>
                    </ResponsiveContainer>
                  </div>
                )}
              </div>
            )}

            {/* Market regime performance */}
            {stab.regime_performance && (
              <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
                <h2 className="text-xs text-gray-500 uppercase tracking-wider font-medium mb-4">Market Regime Performance</h2>
                <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
                  {[
                    { label: 'Bull Market',      val: stab.regime_performance.bull_return_pct,     sub: `${stab.regime_performance.time_in_bull_pct}% of days` },
                    { label: 'Bear Market',      val: stab.regime_performance.bear_return_pct,     sub: `${stab.regime_performance.time_in_bear_pct}% of days` },
                    { label: 'High Volatility',  val: stab.regime_performance.high_vol_return_pct, sub: 'vol > median' },
                    { label: 'Low Volatility',   val: stab.regime_performance.low_vol_return_pct,  sub: 'vol ≤ median' },
                    { label: 'Avg Hold',         val: null, sub: `${stab.avg_holding_days ?? '—'} days` },
                    { label: 'Total Trades',     val: null, sub: `${stab.num_trades ?? '—'}` },
                  ].map(({ label, val, sub }) => (
                    <MetricCard key={label} label={label}
                      value={val != null ? pct(val) : '—'}
                      sub={sub}
                      accent={val == null ? 'neutral' : val >= 0 ? 'green' : 'red'} />
                  ))}
                </div>
              </div>
            )}

            {/* Robustness table */}
            {rob.variations && rob.variations.length > 0 && (
              <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
                <h2 className="text-xs text-gray-500 uppercase tracking-wider font-medium mb-4">
                  Robustness Tests
                  <span className="ml-3 font-normal text-gray-600">stability score: {((rob.stability_score ?? 0) * 100).toFixed(0)}%</span>
                </h2>
                <div className="overflow-x-auto">
                  <table className="w-full text-sm">
                    <thead>
                      <tr className="text-gray-600 text-xs border-b border-gray-800">
                        <th className="text-left pb-2.5 pr-3">Test</th>
                        <th className="text-right pb-2.5 pr-3">Sharpe</th>
                        <th className="text-right pb-2.5 pr-3">CAGR</th>
                        <th className="text-right pb-2.5">Max DD</th>
                      </tr>
                    </thead>
                    <tbody>
                      {rob.baseline && (
                        <tr className="border-b border-gray-700 bg-gray-800/20">
                          <td className="py-2.5 pr-3 text-gray-300 font-medium text-xs">{rob.baseline.test}</td>
                          <td className={`py-2.5 pr-3 text-right font-mono text-xs ${mc(rob.baseline.sharpe, 'high')}`}>{rob.baseline.sharpe.toFixed(2)}</td>
                          <td className={`py-2.5 pr-3 text-right font-mono text-xs ${mc(rob.baseline.cagr_pct, 'high')}`}>{pct(rob.baseline.cagr_pct)}</td>
                          <td className={`py-2.5 text-right font-mono text-xs ${mc(rob.baseline.max_drawdown_pct, 'low')}`}>{rob.baseline.max_drawdown_pct.toFixed(1)}%</td>
                        </tr>
                      )}
                      {rob.variations.map((v, i) => (
                        <tr key={i} className="border-b border-gray-800/40 hover:bg-gray-800/20">
                          <td className="py-2 pr-3 text-gray-500 text-xs">{v.test}</td>
                          <td className={`py-2 pr-3 text-right font-mono text-xs ${mc(v.sharpe, 'high')}`}>{v.sharpe.toFixed(2)}</td>
                          <td className={`py-2 pr-3 text-right font-mono text-xs ${mc(v.cagr_pct, 'high')}`}>{pct(v.cagr_pct)}</td>
                          <td className={`py-2 text-right font-mono text-xs ${mc(v.max_drawdown_pct, 'low')}`}>{v.max_drawdown_pct.toFixed(1)}%</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            {/* All strategies ranking */}
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
              <h2 className="text-xs text-gray-500 uppercase tracking-wider font-medium mb-4">
                All Strategies — OOS Ranking
                <span className="ml-3 font-normal text-gray-600 text-xs">Weighted: 35% Sharpe · 25% CAGR · 20% DD · 10% PF · 10% Reliability</span>
              </h2>
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="text-gray-600 text-xs border-b border-gray-800">
                      <th className="text-left pb-2.5 pr-3">Rank</th>
                      <th className="text-left pb-2.5 pr-3">Strategy</th>
                      <th className="text-right pb-2.5 pr-3">Score</th>
                      <th className="text-right pb-2.5 pr-3">OOS Sharpe</th>
                      <th className="text-right pb-2.5 pr-3">OOS CAGR</th>
                      <th className="text-right pb-2.5 pr-3">OOS Max DD</th>
                      <th className="text-right pb-2.5 pr-3">OOS Win%</th>
                      <th className="text-right pb-2.5 pr-3">Trades</th>
                      <th className="text-right pb-2.5 pr-3">Folds</th>
                      <th className="text-right pb-2.5">Curve</th>
                    </tr>
                  </thead>
                  <tbody>
                    {ar.all_strategies.map((s) => (
                      <tr key={s.strategy_id} className={`border-b border-gray-800/40 hover:bg-gray-800/20 ${s.rank === 1 ? 'bg-violet-900/10' : ''}`}>
                        <td className="py-2.5 pr-3">
                          <span className={`inline-block font-bold text-xs px-2 py-0.5 rounded font-mono ${
                            s.rank === 1 ? 'bg-violet-400/20 text-violet-400' : s.rank === 2 ? 'bg-gray-400/20 text-gray-300' : s.rank === 3 ? 'bg-orange-700/20 text-orange-400' : 'bg-gray-800 text-gray-600'
                          }`}>#{s.rank}</span>
                        </td>
                        <td className="py-2.5 pr-3">
                          <div className="font-medium text-white text-sm">{s.strategy_name}</div>
                          <div className="text-gray-600 text-xs">{s.category}</div>
                          <div className="text-gray-700 text-xs font-mono">{Object.entries(s.best_params).map(([k, v]) => `${k}=${v}`).join(' ')}</div>
                        </td>
                        <td className="py-2.5 pr-3 text-right font-mono font-bold text-violet-400">{(s.score * 100).toFixed(1)}</td>
                        <td className={`py-2.5 pr-3 text-right font-mono text-xs ${mc(s.oos_metrics.sharpe_ratio, 'high')}`}>{s.oos_metrics.sharpe_ratio.toFixed(2)}</td>
                        <td className={`py-2.5 pr-3 text-right font-mono text-xs ${mc(s.oos_metrics.cagr_pct, 'high')}`}>{pct(s.oos_metrics.cagr_pct)}</td>
                        <td className={`py-2.5 pr-3 text-right font-mono text-xs ${mc(s.oos_metrics.max_drawdown_pct, 'low')}`}>{s.oos_metrics.max_drawdown_pct.toFixed(1)}%</td>
                        <td className={`py-2.5 pr-3 text-right font-mono text-xs ${mc(s.oos_metrics.win_rate_pct - 50, 'high')}`}>{s.oos_metrics.win_rate_pct.toFixed(1)}%</td>
                        <td className="py-2.5 pr-3 text-right font-mono text-gray-500 text-xs">{s.oos_metrics.num_trades}</td>
                        <td className="py-2.5 pr-3 text-right font-mono text-gray-600 text-xs">{s.n_folds}</td>
                        <td className="py-2.5"><Sparkline curve={s.equity_curve} /></td>
                      </tr>
                    ))}
                  </tbody>
                  <tbody>
                    <tr><td colSpan={10} className="pt-4 pb-1">
                      <div className="flex items-center gap-2"><div className="flex-1 h-px bg-gray-800" /><span className="text-gray-600 text-xs">Benchmark</span><div className="flex-1 h-px bg-gray-800" /></div>
                    </td></tr>
                    <tr className="text-gray-500">
                      <td className="py-2.5 pr-3"><span className="text-gray-700 text-xs font-mono">—</span></td>
                      <td className="py-2.5 pr-3"><div className="font-medium text-gray-400">Buy &amp; Hold</div></td>
                      <td className="py-2.5 pr-3 text-right text-gray-700 font-mono text-xs">—</td>
                      <td className={`py-2.5 pr-3 text-right font-mono text-xs ${mc(bh.metrics.sharpe_ratio, 'high')}`}>{bh.metrics.sharpe_ratio.toFixed(2)}</td>
                      <td className={`py-2.5 pr-3 text-right font-mono text-xs ${mc(bh.metrics.cagr_pct, 'high')}`}>{pct(bh.metrics.cagr_pct)}</td>
                      <td className={`py-2.5 pr-3 text-right font-mono text-xs ${mc(bh.metrics.max_drawdown_pct, 'low')}`}>{bh.metrics.max_drawdown_pct.toFixed(1)}%</td>
                      <td colSpan={4} className="text-center text-gray-700">—</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          </>
        )
      })()}

      {/* ══ ROTATION / PORTFOLIO RESEARCH RESULTS ══ */}
      {ptResult && mode === 'rotation' && (() => {
        const pr  = ptResult
        const pm  = pr.metrics
        const bm  = pr.benchmark_metrics
        const strats: Record<PtStrategy, string> = {
          momentum_rotation: 'Momentum Rotation',
          dual_momentum:     'Dual Momentum',
          risk_parity:       'Risk Parity',
          equal_weight:      'Equal Weight',
        }
        return (
          <>
            {/* Header */}
            <div className="flex items-center gap-3 flex-wrap text-sm">
              <span className="font-mono font-bold text-white">{pr.valid_symbols.join(' · ')}</span>
              <span className="text-gray-700">·</span>
              <span className="text-cyan-400 text-xs">{strats[pr.strategy as PtStrategy]}</span>
              <span className="text-gray-600 text-xs">{pr.date_range.start} → {pr.date_range.end}</span>
              <span className="text-gray-700">·</span>
              <span className="text-gray-500 text-xs">{pr.n_rebalances} rebalances · {pr.rebalance_freq}</span>
              {pr.failed_symbols.length > 0 && (
                <span className="text-yellow-600 text-xs">Skipped: {pr.failed_symbols.join(', ')}</span>
              )}
            </div>

            {/* KPIs */}
            <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-3">
              {[
                { label: 'Total Return', val: pct(pm.total_return_pct),    bh: pct(bm.total_return_pct),    acc: pm.total_return_pct >= 0 ? 'green' : 'red' },
                { label: 'CAGR',         val: pct(pm.cagr_pct),            bh: pct(bm.cagr_pct),            acc: pm.cagr_pct >= 0 ? 'green' : 'red' },
                { label: 'Sharpe',       val: pm.sharpe_ratio.toFixed(2),  bh: bm.sharpe_ratio.toFixed(2),  acc: pm.sharpe_ratio >= 1 ? 'green' : pm.sharpe_ratio >= 0 ? 'neutral' : 'red' },
                { label: 'Sortino',      val: pm.sortino_ratio.toFixed(2), bh: bm.sortino_ratio.toFixed(2), acc: pm.sortino_ratio >= 1 ? 'green' : 'neutral' },
                { label: 'Max DD',       val: `${pm.max_drawdown_pct.toFixed(1)}%`, bh: `${bm.max_drawdown_pct.toFixed(1)}%`, acc: pm.max_drawdown_pct > -15 ? 'green' : 'red' },
                { label: 'Volatility',   val: `${pm.volatility_pct.toFixed(1)}%`,   bh: `${bm.volatility_pct.toFixed(1)}%`,   acc: 'neutral' },
                { label: 'Turnover/reb', val: `${pr.turnover_pct.toFixed(1)}%`,     bh: '—',                                  acc: 'neutral' },
                { label: 'In Market',    val: `${pr.time_in_market_pct.toFixed(1)}%`, bh: '100%',                             acc: 'neutral' },
              ].map(({ label, val, bh: bhv, acc }) => (
                <MetricCard key={label} label={label} value={val}
                  sub={`B&H: ${bhv}`} accent={acc as 'green' | 'red' | 'neutral'} />
              ))}
            </div>

            {/* Equity curve vs benchmark */}
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
              <h2 className="text-xs text-gray-500 uppercase tracking-wider font-medium mb-4">
                Portfolio Equity vs {pr.benchmark}
                <span className="ml-3 text-gray-700 font-normal text-xs">
                  <span className="text-cyan-400">—</span> Strategy &nbsp;
                  <span className="text-gray-500">- - -</span> Benchmark
                </span>
              </h2>
              <ResponsiveContainer width="100%" height={240}>
                <ComposedChart margin={{ top: 4, right: 8, left: 8, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                  <XAxis dataKey="date" stroke="#374151" tick={{ fill: '#6b7280', fontSize: 10 }}
                    tickLine={false} interval="preserveStartEnd" tickFormatter={(v: string) => v.slice(0, 7)} />
                  <YAxis stroke="#374151" tick={{ fill: '#6b7280', fontSize: 10 }} tickLine={false}
                    tickFormatter={(v: number) => `$${(v / 1000).toFixed(1)}k`} domain={['auto', 'auto']} width={60} />
                  <Tooltip content={<EquityTooltip />} />
                  <Line data={pr.equity_curve} type="monotone" dataKey="portfolio_value" name="Strategy"
                    stroke="#22d3ee" strokeWidth={2} dot={false} />
                  <Line data={pr.benchmark_equity} type="monotone" dataKey="portfolio_value" name={pr.benchmark}
                    stroke="#6b7280" strokeWidth={1.5} strokeDasharray="5 3" dot={false} />
                </ComposedChart>
              </ResponsiveContainer>
            </div>

            {/* Allocation history */}
            {pr.alloc_history.length > 0 && (
              <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
                <h2 className="text-xs text-gray-500 uppercase tracking-wider font-medium mb-4">
                  Allocation History <span className="text-gray-700 font-normal">({pr.alloc_history.length} rebalances)</span>
                </h2>
                <div className="overflow-x-auto">
                  <table className="w-full text-sm">
                    <thead>
                      <tr className="text-gray-600 text-xs border-b border-gray-800">
                        <th className="text-left pb-2 pr-3">Date</th>
                        {pr.valid_symbols.map((s) => <th key={s} className="text-right pb-2 pr-3">{s}</th>)}
                        <th className="text-right pb-2">Turnover</th>
                      </tr>
                    </thead>
                    <tbody>
                      {pr.alloc_history.slice(-20).map((row, i) => {
                        const log = pr.rebal_log.find((r) => r.date === row.date)
                        return (
                          <tr key={i} className="border-b border-gray-800/30 hover:bg-gray-800/20">
                            <td className="py-1.5 pr-3 font-mono text-gray-400 text-xs">{String(row.date).slice(0, 7)}</td>
                            {pr.valid_symbols.map((s) => (
                              <td key={s} className="py-1.5 pr-3 text-right font-mono text-xs text-gray-300">
                                {row[s] != null ? `${((row[s] as number) * 100).toFixed(1)}%` : '—'}
                              </td>
                            ))}
                            <td className="py-1.5 text-right font-mono text-gray-500 text-xs">
                              {log ? `${log.turnover_pct.toFixed(1)}%` : '—'}
                            </td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                  {pr.alloc_history.length > 20 && (
                    <div className="text-center text-gray-700 text-xs pt-2">Showing last 20 of {pr.alloc_history.length} rebalances</div>
                  )}
                </div>
              </div>
            )}
          </>
        )
      })()}

      {/* ══ MONTE CARLO RESULTS ══ */}
      {mcResult && mode === 'monte-carlo' && (() => {
        const mr  = mcResult
        const tw  = mr.terminal_wealth
        const dd  = mr.drawdown
        const ic  = mr.initial_capital
        const pcts = mr.path_percentiles
        const pathLen = (pcts.p50 ?? []).length

        // Build chart data from percentile paths (same length)
        const chartData = Array.from({ length: pathLen }, (_, i) => ({
          i,
          p5:  (pcts.p5  ?? [])[i] ?? 0,
          p25: (pcts.p25 ?? [])[i] ?? 0,
          p50: (pcts.p50 ?? [])[i] ?? 0,
          p75: (pcts.p75 ?? [])[i] ?? 0,
          p95: (pcts.p95 ?? [])[i] ?? 0,
        }))

        const highRisk = dd.prob_dd_gt_25_pct > 30 || tw.prob_profit_pct < 40
        const strat    = STRATEGIES.find((s) => s.id === mr.strategy)

        return (
          <>
            <div className="flex items-center gap-3 flex-wrap text-sm">
              <span className="font-mono font-bold text-white">{mr.symbol}</span>
              <span className="text-cyan-400 text-xs">{strat?.name ?? mr.strategy}</span>
              <span className="text-gray-600 text-xs">{mr.n_simulations.toLocaleString()} simulations · {mr.n_days} trading days</span>
            </div>

            {highRisk && (
              <div className="bg-red-900/20 border border-red-800 rounded-xl p-4 text-red-400 text-sm">
                High risk detected: probability of loss is significant or max drawdown risk is severe.
                This strategy may not be suitable for risk-averse investors.
              </div>
            )}

            {/* Terminal wealth metrics */}
            <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-3">
              {[
                { label: '5th pct',       val: usd(tw.p5),                                 acc: 'red'     },
                { label: '25th pct',      val: usd(tw.p25),                                acc: tw.p25 > ic ? 'green' : 'red' },
                { label: 'Median',        val: usd(tw.p50),                                acc: tw.p50 > ic ? 'green' : 'red' },
                { label: '75th pct',      val: usd(tw.p75),                                acc: 'green'   },
                { label: '95th pct',      val: usd(tw.p95),                                acc: 'green'   },
                { label: 'P(profit)',      val: `${tw.prob_profit_pct.toFixed(1)}%`,        acc: tw.prob_profit_pct > 60 ? 'green' : 'red' },
                { label: 'P(beats B&H)',  val: `${tw.prob_beats_bh_pct.toFixed(1)}%`,      acc: tw.prob_beats_bh_pct > 50 ? 'green' : 'neutral' },
                { label: 'Exp. Shortfall',val: usd(tw.expected_shortfall),                 acc: 'neutral' },
              ].map(({ label, val, acc }) => (
                <MetricCard key={label} label={label} value={val} accent={acc as 'green' | 'red' | 'neutral'} />
              ))}
            </div>

            {/* Confidence band chart */}
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
              <h2 className="text-xs text-gray-500 uppercase tracking-wider font-medium mb-1">
                Equity Curve Confidence Bands
              </h2>
              <div className="flex gap-4 text-xs text-gray-500 mb-3">
                {[['p95','#34d399'], ['p75','#6ee7b7'], ['p50','#22d3ee'], ['p25','#fb923c'], ['p5','#f87171']].map(([k, c]) => (
                  <span key={k} className="flex items-center gap-1">
                    <span className="w-3 h-0.5 inline-block rounded" style={{ backgroundColor: c }} />
                    {k}
                  </span>
                ))}
                <span className="flex items-center gap-1 ml-2 text-gray-600">
                  <span className="w-3 h-0.5 inline-block bg-gray-600 rounded" style={{ borderTop: '1px dashed #4b5563' }} />
                  B&H: {usd(mr.buy_and_hold_final)}
                </span>
              </div>
              <ResponsiveContainer width="100%" height={260}>
                <ComposedChart data={chartData} margin={{ top: 4, right: 8, left: 8, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                  <XAxis dataKey="i" stroke="#374151" tick={{ fill: '#6b7280', fontSize: 10 }} tickLine={false}
                    tickFormatter={(v: number) => `${Math.round(v / pathLen * mr.n_days)}d`} />
                  <YAxis stroke="#374151" tick={{ fill: '#6b7280', fontSize: 10 }} tickLine={false}
                    tickFormatter={(v: number) => `$${(v / 1000).toFixed(1)}k`} domain={['auto', 'auto']} width={60} />
                  <Tooltip
                    // eslint-disable-next-line @typescript-eslint/no-explicit-any
                    content={({ active, payload }: any) => {
                      if (!active || !payload?.length) return null
                      return (
                        <div className="bg-gray-900 border border-gray-700 rounded-lg p-2 text-xs space-y-1">
                          {/* eslint-disable-next-line @typescript-eslint/no-explicit-any */}
                          {payload.map((p: any) => p.value != null && (
                            <div key={p.dataKey} className="flex justify-between gap-3">
                              <span style={{ color: p.color }}>{p.dataKey}</span>
                              <span className="font-mono text-white">{usd(p.value)}</span>
                            </div>
                          ))}
                        </div>
                      )
                    }}
                  />
                  <ReferenceLine y={mr.buy_and_hold_final} stroke="#6b7280" strokeDasharray="4 3" />
                  <ReferenceLine y={ic} stroke="#374151" />
                  <Line type="monotone" dataKey="p95" stroke="#34d399" strokeWidth={1.5} dot={false} />
                  <Line type="monotone" dataKey="p75" stroke="#6ee7b7" strokeWidth={1}   dot={false} strokeOpacity={0.7} />
                  <Line type="monotone" dataKey="p50" stroke="#22d3ee" strokeWidth={2}   dot={false} />
                  <Line type="monotone" dataKey="p25" stroke="#fb923c" strokeWidth={1}   dot={false} strokeOpacity={0.7} />
                  <Line type="monotone" dataKey="p5"  stroke="#f87171" strokeWidth={1.5} dot={false} />
                </ComposedChart>
              </ResponsiveContainer>
            </div>

            {/* Drawdown risk table */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
                <h2 className="text-xs text-gray-500 uppercase tracking-wider font-medium mb-3">Drawdown Risk</h2>
                <div className="space-y-3">
                  {[
                    { label: 'Median max drawdown',    val: `${dd.median_max_dd_pct.toFixed(1)}%`,  acc: dd.median_max_dd_pct < 15 ? 'green' : 'red' },
                    { label: '95th pct max drawdown',  val: `${dd.p95_max_dd_pct.toFixed(1)}%`,    acc: dd.p95_max_dd_pct < 25 ? 'neutral' : 'red'  },
                    { label: 'P(drawdown > 15%)',      val: `${dd.prob_dd_gt_15_pct.toFixed(1)}%`, acc: dd.prob_dd_gt_15_pct < 30 ? 'neutral' : 'red' },
                    { label: 'P(drawdown > 25%)',      val: `${dd.prob_dd_gt_25_pct.toFixed(1)}%`, acc: dd.prob_dd_gt_25_pct < 15 ? 'neutral' : 'red' },
                  ].map(({ label, val, acc }) => (
                    <div key={label} className="flex justify-between items-center">
                      <span className="text-gray-500 text-xs">{label}</span>
                      <span className={`font-mono text-sm font-semibold ${acc === 'green' ? 'text-emerald-400' : acc === 'red' ? 'text-red-400' : 'text-gray-300'}`}>{val}</span>
                    </div>
                  ))}
                </div>
              </div>
              <div className="bg-gray-900 border border-gray-800 rounded-xl p-4">
                <h2 className="text-xs text-gray-500 uppercase tracking-wider font-medium mb-3">Probability Summary</h2>
                <div className="space-y-3">
                  {[
                    { label: 'P(ending in profit)',       val: `${tw.prob_profit_pct.toFixed(1)}%`,    good: tw.prob_profit_pct > 60 },
                    { label: 'P(beats Buy & Hold)',       val: `${tw.prob_beats_bh_pct.toFixed(1)}%`,  good: tw.prob_beats_bh_pct > 50 },
                    { label: 'Buy & Hold final value',    val: usd(mr.buy_and_hold_final),              good: true },
                    { label: 'Expected shortfall (5%)',   val: usd(tw.expected_shortfall),              good: tw.expected_shortfall > ic * 0.8 },
                  ].map(({ label, val, good }) => (
                    <div key={label} className="flex justify-between items-center">
                      <span className="text-gray-500 text-xs">{label}</span>
                      <span className={`font-mono text-sm font-semibold ${good ? 'text-emerald-400' : 'text-red-400'}`}>{val}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </>
        )
      })()}

    </div>
  )
}

export default function BacktestPage() {
  return (
    <Suspense fallback={<div className="min-h-screen bg-gray-950 text-gray-500 p-6">Loading…</div>}>
      <BacktestPageInner />
    </Suspense>
  )
}
