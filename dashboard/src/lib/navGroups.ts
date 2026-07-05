import type { GroupTab } from '@/components/GroupTabs'

export const RESEARCH_TABS: GroupTab[] = [
  { href: '/research', label: 'Lab' },
  { href: '/strategy-discovery', label: 'Discover' },
  { href: '/alpha-gen', label: 'Pipeline' },
  { href: '/alpha-lib', label: 'Library' },
  { href: '/alpha-factory', label: 'Factory' },
  { href: '/regime', label: 'Regime' },
  { href: '/decay', label: 'Decay' },
]

export const PORTFOLIO_TABS: GroupTab[] = [
  { href: '/fund', label: 'Overview' },
  { href: '/portfolio', label: 'Builder' },
  { href: '/portfolio-risk', label: 'Risk' },
  { href: '/governance', label: 'Governance' },
]

export const TRADING_TABS: GroupTab[] = [
  { href: '/paper', label: 'Paper' },
  { href: '/paper-trading', label: 'Simulation' },
  { href: '/ibkr', label: 'IBKR Paper' },
  { href: '/live', label: 'Live' },
  { href: '/supervisor', label: 'Supervisor' },
]

export const WATCHLIST_TABS: GroupTab[] = [
  { href: '/stocks', label: 'Stocks' },
  { href: '/crypto', label: 'Crypto' },
  { href: '/scanner', label: 'Scanner' },
]
