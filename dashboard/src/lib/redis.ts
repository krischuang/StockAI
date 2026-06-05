import Redis from 'ioredis'

// Reuse the same connection across hot reloads in development
declare global {
  var _redis: Redis | undefined
}

function createClient(): Redis | null {
  try {
    const url = process.env.REDIS_URL ?? 'redis://localhost:6379'
    const client = new Redis(url, {
      maxRetriesPerRequest: 1,
      connectTimeout: 2000,
      lazyConnect: false,
    })
    client.on('error', () => {
      // suppress unhandled error events — callers handle null returns
    })
    return client
  } catch {
    return null
  }
}

export function getRedis(): Redis | null {
  if (process.env.NODE_ENV === 'production') {
    return createClient()
  }
  if (!global._redis) {
    global._redis = createClient() ?? undefined
  }
  return global._redis ?? null
}
