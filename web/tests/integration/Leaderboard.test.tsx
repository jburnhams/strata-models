import { describe, expect, it } from 'vitest'
import App from '../../src/App'
import { mock } from '../utils/server'
import { screen, setup, waitFor, within } from '../utils/render'

const keys = () => screen.getAllByRole('row').filter(r => within(r).queryAllByRole('gridcell').length).map(r => ['qwen', 'haiku', 'kimi', 'idle'].find(k => r.textContent!.startsWith(k)))

describe('Leaderboard', () => {
  it('lists every model, busiest first, with the finding', async () => {
    setup(<App />, { route: '/leaderboard' })
    expect(await screen.findByText(/haiku was called most in the last 30 days: 200 calls of 330/)).toBeInTheDocument()
    expect(keys()).toEqual(['haiku', 'kimi', 'qwen', 'idle'])
    const haiku = screen.getAllByRole('row').find(r => r.textContent!.startsWith('haiku'))!
    expect(haiku).toHaveTextContent('Claude API')
    expect(haiku).toHaveTextContent('1%')
    expect(haiku).toHaveTextContent('3 better, 1 worse')
    expect(haiku).toHaveTextContent('$1 / $5')
    expect(within(screen.getAllByRole('row').find(r => r.textContent!.startsWith('qwen'))!).getByLabelText('default for text')).toBeInTheDocument()
  })

  it('sorts on a column when its header is pressed', async () => {
    const { user } = setup(<App />, { route: '/leaderboard' })
    await screen.findByText('kimi')
    await user.click(screen.getByRole('columnheader', { name: /Error rate/ }))
    await waitFor(() => expect(keys()[0]).toBe('haiku'))  // lowest error rate first; a model with none (idle) is last
    await user.click(screen.getByRole('columnheader', { name: /Spent/ }))
    await waitFor(() => expect(keys().slice(0, 2)).toEqual(['kimi', 'haiku']))
  })

  it('filters by where, cost, group, use and search, and says when nothing is left', async () => {
    const { user } = setup(<App />, { route: '/leaderboard?where=cloud' })
    await screen.findByText('haiku')
    expect(keys().sort()).toEqual(['haiku', 'kimi'])
    await user.selectOptions(screen.getByLabelText('Cost'), 'free')
    await waitFor(() => expect(keys()).toEqual(['kimi']))
    await user.selectOptions(screen.getByLabelText('Cost'), '')
    await user.selectOptions(screen.getByLabelText('Where'), '')
    await user.selectOptions(screen.getByLabelText('Group'), 'none')
    await waitFor(() => expect(keys()).toEqual(['idle']))
    await user.selectOptions(screen.getByLabelText('Group'), '')
    await user.selectOptions(screen.getByLabelText('Used'), '1')
    await waitFor(() => expect(keys()).not.toContain('idle'))
    await user.selectOptions(screen.getByLabelText('Runtime'), 'llama-server')
    await waitFor(() => expect(keys().sort()).toEqual(['haiku', 'kimi', 'qwen']))
    await user.type(screen.getByLabelText('Search'), 'nvidia')
    await waitFor(() => expect(keys()).toEqual(['kimi']))
    await user.clear(screen.getByLabelText('Search'))
    await user.type(screen.getByLabelText('Search'), 'zzz')
    expect(await screen.findByText('No model matches these filters')).toBeInTheDocument()
  })

  it('asks for the period chosen', async () => {
    const { user } = setup(<App />, { route: '/leaderboard' })
    await screen.findByText('kimi')
    await user.selectOptions(screen.getByLabelText('Period'), '7')
    expect(await screen.findByText(/in the last 7 days/)).toBeInTheDocument()
  })

  it('draws every row of a list past the 100 where tables virtualise, not a virtualised window with fixed-height rows that long cells spill out of', async () => {
    const base = (await (await fetch('/api/leaderboard?days=30')).json()).models[0]
    mock.leaderboard = { days: 30, since: 0, models: Array.from({ length: 120 }, (_, i) => ({ ...base, key: `model-${i}`, calls: 1000 - i })) }
    setup(<App />, { route: '/leaderboard' })
    await screen.findByText('model-119')
    expect(screen.getAllByRole('row').filter(r => r.textContent!.startsWith('model-'))).toHaveLength(120)
  }, 20_000)
})
