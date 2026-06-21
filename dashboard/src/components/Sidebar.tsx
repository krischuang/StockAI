'use client'

import Link from 'next/link'
import { usePathname } from 'next/navigation'

const WORKFLOW = [
  { href: '/', label: 'Dashboard', icon: '◈' },
]

const RESEARCH_WORKFLOW = [
  { href: '/research', label: 'Research Lab', icon: '⚗' },
  { href: '/strategy-discovery', label: 'Strategy Discovery', icon: '⊕' },
  { href: '/alpha', label: 'Alpha Rankings', icon: '◎' },
  { href: '/alpha-gen', label: 'Alpha Generator', icon: '⚙' },
  { href: '/alpha-lib', label: 'Alpha Library', icon: '◧' },
  { href: '/portfolio', label: 'Portfolio Builder', icon: '⬡' },
  { href: '/registry', label: 'Strategy Registry', icon: '◫' },
]

const ALPHA_INTELLIGENCE = [
  { href: '/alpha-factory', label: 'Alpha Factory', icon: '⊛' },
  { href: '/regime', label: 'Regime Detection', icon: '◈' },
  { href: '/decay', label: 'Alpha Decay', icon: '⊖' },
]

const PORTFOLIO_MGMT = [
  { href: '/fund', label: 'Fund Overview', icon: '◉' },
  { href: '/governance', label: 'Governance', icon: '⊟' },
]

const EXECUTION = [
  { href: '/paper', label: 'Paper Trading', icon: '▷' },
  { href: '/ibkr', label: 'IBKR Paper', icon: '⬡' },
  { href: '/supervisor', label: 'Supervisor', icon: '⊡' },
  { href: '/live', label: 'Live Trading', icon: '●' },
]

const TOOLS = [
  { href: '/scanner', label: 'Scanner', icon: '⊞' },
  { href: '/crypto', label: 'Crypto', icon: '₿' },
  { href: '/stocks', label: 'Stocks', icon: '↗' },
]

function NavItem({ href, label, icon }: { href: string; label: string; icon: string }) {
  const pathname = usePathname()
  const active = pathname === href

  return (
    <Link
      href={href}
      className={`flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm transition-all ${
        active
          ? 'bg-blue-600/20 text-blue-400 font-medium'
          : 'text-gray-500 hover:text-gray-300 hover:bg-gray-800/60'
      }`}
    >
      <span className={`text-xs w-4 text-center shrink-0 ${active ? 'text-blue-400' : 'text-gray-600'}`}>
        {icon}
      </span>
      {label}
      {active && <span className="ml-auto w-1 h-4 bg-blue-500 rounded-full" />}
    </Link>
  )
}

export function Sidebar() {
  return (
    <aside className="w-56 shrink-0 bg-gray-950 border-r border-gray-800/60 flex flex-col h-screen sticky top-0 overflow-y-auto">
      {/* Logo */}
      <div className="px-4 py-5 border-b border-gray-800/60">
        <div className="text-white font-bold text-sm tracking-wide">QUANT OS</div>
        <div className="text-gray-600 text-xs mt-0.5">Research Platform</div>
      </div>

      <nav className="flex-1 px-2 py-4 space-y-5">
        {/* Home */}
        <div>
          {WORKFLOW.map(item => (
            <NavItem key={item.href} {...item} />
          ))}
        </div>

        {/* Research Workflow */}
        <div>
          <div className="px-3 mb-1.5 text-gray-600 text-xs uppercase tracking-widest font-medium">
            Research Workflow
          </div>
          <div className="space-y-0.5">
            {RESEARCH_WORKFLOW.map(item => (
              <NavItem key={item.href} {...item} />
            ))}
          </div>
        </div>

        {/* Alpha Intelligence */}
        <div>
          <div className="px-3 mb-1.5 text-gray-600 text-xs uppercase tracking-widest font-medium">
            Alpha Intelligence
          </div>
          <div className="space-y-0.5">
            {ALPHA_INTELLIGENCE.map(item => (
              <NavItem key={item.href} {...item} />
            ))}
          </div>
        </div>

        {/* Portfolio Management */}
        <div>
          <div className="px-3 mb-1.5 text-gray-600 text-xs uppercase tracking-widest font-medium">
            Portfolio Mgmt
          </div>
          <div className="space-y-0.5">
            {PORTFOLIO_MGMT.map(item => (
              <NavItem key={item.href} {...item} />
            ))}
          </div>
        </div>

        {/* Execution */}
        <div>
          <div className="px-3 mb-1.5 text-gray-600 text-xs uppercase tracking-widest font-medium">
            Execution
          </div>
          <div className="space-y-0.5">
            {EXECUTION.map(item => (
              <NavItem key={item.href} {...item} />
            ))}
          </div>
        </div>

        {/* Tools */}
        <div>
          <div className="px-3 mb-1.5 text-gray-600 text-xs uppercase tracking-widest font-medium">
            Tools
          </div>
          <div className="space-y-0.5">
            {TOOLS.map(item => (
              <NavItem key={item.href} {...item} />
            ))}
          </div>
        </div>
      </nav>

      {/* Footer */}
      <div className="px-4 py-3 border-t border-gray-800/60">
        <div className="text-gray-700 text-xs">Research → Validate → Deploy</div>
      </div>
    </aside>
  )
}
