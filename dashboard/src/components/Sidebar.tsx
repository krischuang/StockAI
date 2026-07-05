'use client'

import Link from 'next/link'
import { usePathname } from 'next/navigation'

interface NavEntry {
  href: string
  label: string
  icon: string
  // Extra route prefixes that should also highlight this nav item
  // (the sibling pages reachable via this group's tab strip).
  matchPrefixes?: string[]
}

const NAV: NavEntry[] = [
  { href: '/', label: 'Dashboard', icon: '◈' },
  { href: '/autonomous-os', label: 'Autonomous OS', icon: '⊗' },
  { href: '/alpha', label: 'Opportunities', icon: '◎' },
  { href: '/registry', label: 'Strategies', icon: '◫', matchPrefixes: ['/registry'] },
  {
    href: '/fund',
    label: 'Portfolio',
    icon: '◉',
    matchPrefixes: ['/fund', '/portfolio', '/portfolio-risk', '/governance'],
  },
  {
    href: '/paper',
    label: 'Trading',
    icon: '▷',
    matchPrefixes: ['/paper', '/paper-trading', '/ibkr', '/live', '/supervisor'],
  },
  {
    href: '/research',
    label: 'Research',
    icon: '⚗',
    matchPrefixes: [
      '/research',
      '/strategy-discovery',
      '/alpha-gen',
      '/alpha-lib',
      '/alpha-factory',
      '/regime',
      '/decay',
      '/stocks',
      '/crypto',
      '/scanner',
    ],
  },
  { href: '/settings', label: 'Settings', icon: '⚙' },
]

function NavItem({ href, label, icon, matchPrefixes }: NavEntry) {
  const pathname = usePathname()
  const prefixes = matchPrefixes ?? [href]
  const active = prefixes.some(p => pathname === p || pathname.startsWith(`${p}/`))

  return (
    <Link
      href={href}
      className={`flex items-center gap-2.5 px-2.5 py-2 rounded text-sm transition-all ${
        active
          ? 'bg-blue-600/20 text-blue-400 font-medium'
          : 'text-gray-500 hover:text-gray-300 hover:bg-gray-800/60'
      }`}
    >
      <span className={`text-sm w-4 text-center shrink-0 ${active ? 'text-blue-400' : 'text-gray-600'}`}>
        {icon}
      </span>
      {label}
      {active && <span className="ml-auto w-0.5 h-3.5 bg-blue-500 rounded-full" />}
    </Link>
  )
}

export function Sidebar() {
  return (
    <aside className="w-48 shrink-0 bg-gray-950 border-r border-gray-800/60 flex flex-col h-screen sticky top-0 overflow-y-auto">
      {/* Logo */}
      <div className="px-3 py-3 border-b border-gray-800/60">
        <div className="text-white font-bold text-xs tracking-wide">QUANT OS</div>
        <div className="text-gray-600 text-xs mt-0.5">Autonomous Trading System</div>
      </div>

      <nav className="flex-1 px-1.5 py-3 space-y-0.5">
        {NAV.map(item => (
          <NavItem key={item.href} {...item} />
        ))}
      </nav>

      {/* Footer */}
      <div className="px-3 py-2 border-t border-gray-800/60">
        <div className="text-gray-700 text-xs">Supervise → Approve → Review</div>
      </div>
    </aside>
  )
}
