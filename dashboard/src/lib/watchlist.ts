const LS_KEY = 'pinned_stocks'

export function loadPinned(): string[] {
  if (typeof window === 'undefined') return []
  try { return JSON.parse(localStorage.getItem(LS_KEY) ?? '[]') } catch { return [] }
}

export function savePinned(symbols: string[]) {
  localStorage.setItem(LS_KEY, JSON.stringify(symbols))
}

export function addToWatchlist(symbol: string): string[] {
  const sym = symbol.toUpperCase().trim()
  const current = loadPinned()
  if (current.includes(sym)) return current
  const next = [...current, sym]
  savePinned(next)
  return next
}
