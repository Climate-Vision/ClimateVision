import { describe, it, expect, vi, afterEach } from 'vitest'
import { listRuns, type Run } from './api'

const sampleRun: Run = {
  id: 1,
  kind: 'demo',
  status: 'completed',
  analysis_type: 'deforestation',
  created_at: '2026-01-01T00:00:00Z',
  updated_at: '2026-01-01T00:00:00Z',
}

describe('listRuns', () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('unwraps the paginated envelope returned by GET /api/runs', async () => {
    // The backend wraps rows in pagination metadata rather than returning
    // a bare array: {total, limit, offset, runs: [...]}.
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue({
        ok: true,
        json: async () => ({ total: 1, limit: 50, offset: 0, runs: [sampleRun] }),
      }),
    )

    const runs = await listRuns()

    expect(Array.isArray(runs)).toBe(true)
    expect(runs).toEqual([sampleRun])
  })

  it('returns an empty array when there are no runs yet', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue({
        ok: true,
        json: async () => ({ total: 0, limit: 50, offset: 0, runs: [] }),
      }),
    )

    const runs = await listRuns()

    expect(runs).toEqual([])
  })
})
