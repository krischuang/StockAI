import { NextResponse } from 'next/server'
import { readdirSync, readFileSync, existsSync } from 'fs'
import path from 'path'

const REPORTS_DIR = path.join(process.cwd(), '..', 'live_trader', 'reports')

export async function GET() {
  if (!existsSync(REPORTS_DIR)) {
    return NextResponse.json({ latest: null, dates: [] })
  }
  try {
    const files = readdirSync(REPORTS_DIR)
      .filter((f) => f.endsWith('.json'))
      .sort()

    if (files.length === 0) {
      return NextResponse.json({ latest: null, dates: [] })
    }

    const latestFile = files[files.length - 1]
    const latest = JSON.parse(readFileSync(path.join(REPORTS_DIR, latestFile), 'utf-8'))
    const dates = files.map((f) => f.replace('report_', '').replace('.json', ''))

    return NextResponse.json({ latest, dates })
  } catch {
    return NextResponse.json({ error: 'Failed to read reports' }, { status: 500 })
  }
}
