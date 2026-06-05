import { NextResponse } from 'next/server'
import { getRedis } from '@/lib/redis'

export async function GET() {
  try {
    const redis = getRedis()
    if (!redis) {
      return NextResponse.json({ prices: {}, source: 'unavailable' })
    }
    const raw = await redis.hgetall('prices:latest')
    if (!raw || Object.keys(raw).length === 0) {
      return NextResponse.json({ prices: {}, source: 'empty' })
    }
    const prices: Record<string, number> = {}
    for (const [symbol, value] of Object.entries(raw)) {
      const n = parseFloat(value)
      if (!isNaN(n)) prices[symbol] = n
    }
    return NextResponse.json({ prices, source: 'redis' })
  } catch {
    return NextResponse.json({ prices: {}, source: 'error' })
  }
}
