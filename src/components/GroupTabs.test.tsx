import { render, screen } from '@testing-library/react'
import type { ReactNode } from 'react'
import { describe, expect, it, vi } from 'vitest'
import { GroupTabs, type GroupTab } from './GroupTabs'

// GroupTabs only needs the current pathname and a link primitive — mock both
// so this test exercises GroupTabs' own active-tab logic in isolation, with
// no Next.js router, dev server, or network involved.
vi.mock('next/navigation', () => ({
  usePathname: () => '/research',
}))
vi.mock('next/link', () => ({
  default: ({ href, children, className }: { href: string; children: ReactNode; className?: string }) => (
    <a href={href} className={className}>
      {children}
    </a>
  ),
}))

const TABS: GroupTab[] = [
  { href: '/research', label: 'Lab' },
  { href: '/strategy-discovery', label: 'Discover' },
]

describe('GroupTabs', () => {
  it('renders one link per tab, with the label as its text', () => {
    render(<GroupTabs tabs={TABS} />)
    expect(screen.getByRole('link', { name: 'Lab' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Discover' })).toBeInTheDocument()
  })

  it('marks only the tab matching the current pathname as active', () => {
    render(<GroupTabs tabs={TABS} />)
    const active = screen.getByRole('link', { name: 'Lab' })
    const inactive = screen.getByRole('link', { name: 'Discover' })

    expect(active.className).toContain('border-blue-500')
    expect(inactive.className).not.toContain('border-blue-500')
    expect(inactive.className).toContain('border-transparent')
  })

  it('points each link at its own href', () => {
    render(<GroupTabs tabs={TABS} />)
    expect(screen.getByRole('link', { name: 'Lab' })).toHaveAttribute('href', '/research')
    expect(screen.getByRole('link', { name: 'Discover' })).toHaveAttribute('href', '/strategy-discovery')
  })
})
