'use client'

import Link from 'next/link'
import { usePathname } from 'next/navigation'

export interface GroupTab {
  href: string
  label: string
}

export function GroupTabs({ tabs }: { tabs: GroupTab[] }) {
  const pathname = usePathname()

  return (
    <div className="flex items-center gap-1 border-b border-gray-800/60 overflow-x-auto -mt-1">
      {tabs.map(tab => {
        const active = pathname === tab.href
        return (
          <Link
            key={tab.href}
            href={tab.href}
            className={`px-3 py-2 text-xs font-medium whitespace-nowrap border-b-2 transition-colors ${
              active
                ? 'border-blue-500 text-blue-400'
                : 'border-transparent text-gray-500 hover:text-gray-300'
            }`}
          >
            {tab.label}
          </Link>
        )
      })}
    </div>
  )
}
