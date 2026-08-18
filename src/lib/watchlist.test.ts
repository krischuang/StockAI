import { beforeEach, describe, expect, it } from 'vitest'
import { addToWatchlist, loadPinned, savePinned } from './watchlist'

// jsdom provides a real window.localStorage, so this exercises the actual
// persistence path — no mocking, no network, no backend required.
describe('watchlist localStorage helpers', () => {
  beforeEach(() => {
    localStorage.clear()
  })

  it('loadPinned returns an empty array when nothing has been saved', () => {
    expect(loadPinned()).toEqual([])
  })

  it('loadPinned returns an empty array for corrupted storage instead of throwing', () => {
    localStorage.setItem('pinned_stocks', '{not valid json')
    expect(loadPinned()).toEqual([])
  })

  it('savePinned persists symbols that loadPinned then reads back', () => {
    savePinned(['AAPL', 'MSFT'])
    expect(loadPinned()).toEqual(['AAPL', 'MSFT'])
  })

  it('addToWatchlist uppercases and trims the symbol, then persists it', () => {
    const result = addToWatchlist('  aapl ')
    expect(result).toEqual(['AAPL'])
    expect(loadPinned()).toEqual(['AAPL'])
  })

  it('addToWatchlist is a no-op when the symbol is already pinned', () => {
    savePinned(['AAPL'])
    const result = addToWatchlist('AAPL')
    expect(result).toEqual(['AAPL'])
  })

  it('addToWatchlist appends to, rather than replaces, the existing list', () => {
    savePinned(['AAPL'])
    const result = addToWatchlist('MSFT')
    expect(result).toEqual(['AAPL', 'MSFT'])
  })
})
