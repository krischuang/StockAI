import { NextResponse } from 'next/server'
import { readFileSync, existsSync } from 'fs'
import path from 'path'

const PORTFOLIO_FILE = path.join(process.cwd(), '..', 'live_trader', 'state', 'portfolio.json')

export async function GET() {
  if (!existsSync(PORTFOLIO_FILE)) {
    return NextResponse.json({
      cash: 10000,
      starting_capital: 10000,
      peak_equity: 10000,
      positions: {},
      trades: [],
      equity_history: [],
    })
  }
  try {
    const data = JSON.parse(readFileSync(PORTFOLIO_FILE, 'utf-8'))
    return NextResponse.json(data)
  } catch {
    return NextResponse.json({ error: 'Failed to read portfolio' }, { status: 500 })
  }
}
