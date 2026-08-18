import { describe, expect, it } from 'vitest'
import {
  formatSydneyDate,
  formatSydneyDateTime,
  formatSydneyDateTimeShort,
  formatSydneyTime,
} from './datetime'

// Every case below passes an explicit, fixed instant, so the assertions are
// deterministic regardless of the machine/CI runner's local timezone or the
// wall-clock time the suite happens to run at.
const FIXED_INSTANT = '2026-01-15T03:04:05Z' // 2026-01-15 14:04:05 AEDT (Sydney, UTC+11 in January)

describe('formatSydneyDateTime', () => {
  it('renders the fixed instant in Australia/Sydney time, not UTC', () => {
    const out = formatSydneyDateTime(FIXED_INSTANT)
    expect(out).toContain('2026')
    expect(out).toContain('Jan')
    expect(out).toContain('15')
    expect(out).toContain('2:04:05')
    expect(out).toMatch(/pm/i)
  })

  it('accepts a Date instance identically to an ISO string', () => {
    expect(formatSydneyDateTime(new Date(FIXED_INSTANT))).toBe(formatSydneyDateTime(FIXED_INSTANT))
  })
})

describe('formatSydneyDate', () => {
  it('renders only the calendar date, no time-of-day', () => {
    const out = formatSydneyDate(FIXED_INSTANT)
    expect(out).toBe('15 Jan 2026')
  })
})

describe('formatSydneyTime', () => {
  it('renders only the Sydney time-of-day', () => {
    const out = formatSydneyTime(FIXED_INSTANT)
    expect(out).toMatch(/2:04:05\s*pm/i)
  })
})

describe('formatSydneyDateTimeShort', () => {
  it('renders a compact month/day/time form without seconds or year', () => {
    const out = formatSydneyDateTimeShort(FIXED_INSTANT)
    expect(out).toContain('Jan')
    expect(out).toContain('15')
    expect(out).not.toContain('2026')
    expect(out).not.toContain(':05')
  })
})
