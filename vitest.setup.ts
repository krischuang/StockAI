import { cleanup } from '@testing-library/react'
import { afterEach } from 'vitest'
import '@testing-library/jest-dom/vitest'

// Vitest doesn't auto-detect Testing Library the way Jest does, so unmount
// after every test explicitly — otherwise successive tests in the same file
// accumulate DOM from prior renders.
afterEach(() => {
  cleanup()
})
