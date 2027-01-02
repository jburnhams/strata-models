import { describe, expect, it } from 'vitest'
import App from '../../src/App'
import { mock, server, http, HttpResponse, spendFixtures } from '../utils/server'
import { screen, setup, userEvent, waitFor, within } from '../utils/render'

describe('Cloud APIs', () => {
  it('says which paid key is nearest its budget and shows every key', async () => {
    setup(<App />, { route: '/cloud' })
    expect(await screen.findByText(/^Claude API: \$62\.50 of \$100\.00 spent, \$37\.50 left until/, { selector: 'p, span, div' })).toBeInTheDocument()
    expect(screen.getByRole('meter', { name: 'Claude API' })).toBeInTheDocument()
    expect(screen.getByText('No budget set: every call is refused')).toBeInTheDocument()
    expect(screen.getByText('Free, rate-limited: 5 calls so far.')).toBeInTheDocument()
    expect(screen.getByText('No key on this machine yet.')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Cloud' })).toBeInTheDocument()
  })

  it('groups the calls by the chosen attributes, with a missing app as a dash, and keeps the choice in the URL', async () => {
    setup(<App />, { route: '/cloud?by=app,model' })
    const table = await screen.findByRole('grid', { name: /Cloud calls from .* by app then model/ })
    expect(table).toHaveTextContent('scan')
    expect(table).toHaveTextContent('–') // the group with no app
    const user = userEvent.setup()
    await user.selectOptions(screen.getByLabelText('Group by'), 'size')
    expect(await screen.findByRole('grid', { name: /by size/ })).toBeInTheDocument()
  })

  it('says when no paid key has a budget, and a held reservation and one-pot budget', async () => {
    const s = spendFixtures.spend()
    mock.spend = { ...s, providers: [{ ...s.providers[0], budget: null, warn: 1, used_share: null }, s.providers[1], s.providers[3]] }
    const { unmount } = setup(<App />, { route: '/cloud' })
    expect(await screen.findByText('No budget is set for Claude API or Google AI Studio (paid key): their calls are refused until one is.', { selector: 'p, span, div' })).toBeInTheDocument()
    unmount()
    mock.spend = { ...s, providers: [{ ...s.providers[0], next_rollover: null, reserved: 0.25 }] }
    setup(<App />, { route: '/cloud' })
    expect(await screen.findByText(/one budget, no rollover · 1,200 calls · \$0\.25 held for calls under way/)).toBeInTheDocument()
  })

  it('shows a free daily allowance of Neurons before the paid budget, with or without a paid budget', async () => {
    const s = spendFixtures.spend()
    const free = { ...s.providers[0], provider: 'cloudflare' as const, label: 'Cloudflare Workers AI', free_neurons: 10000, free_used_neurons: 2500, free_left_neurons: 7500, free_resets: 1800000000 }
    mock.spend = { ...s, providers: [{ ...free, budget: null, spent: 0, calls: 3, left: 0.0825, used_share: null, warn: null }] }
    const { unmount } = setup(<App />, { route: '/cloud' })
    expect(await screen.findByRole('meter', { name: 'Cloudflare Workers AI: free Neurons today' })).toBeInTheDocument()
    expect(screen.getByText('No paid budget set: a call past the free Neurons is refused')).toBeInTheDocument()
    expect(screen.getByText(/7,500 Neurons left until 00:00 UTC/)).toBeInTheDocument()
    unmount()
    mock.spend = { ...s, providers: [{ ...free, budget: 5, spent: 1, left: 4.08 }] }
    setup(<App />, { route: '/cloud' })
    expect(await screen.findByRole('meter', { name: 'Cloudflare Workers AI: free Neurons today' })).toBeInTheDocument()
    expect(screen.getByRole('meter', { name: 'Cloudflare Workers AI' })).toBeInTheDocument()
  })

  it('shows the Token Pass with its 5-hour window, sets no budget for it, and says when Vercel cannot be read', async () => {
    const s = spendFixtures.spend()
    const pass = { ...s.providers[0], provider: 'vercel' as const, label: 'Vercel Token Pass', budget: 5, spent: 1, left: 0.6, rollover: null, used_share: 0.2, warn: null, plan: { window_limit: 1, window_used: 0.4, window_resets_at: 1800000000, checked_at: 1799999000 } }
    mock.spend = { ...s, providers: [s.providers[0], pass], keys: { claude: true, vercel: true } }
    const first = setup(<App />, { route: '/cloud' })
    expect(await screen.findByRole('meter', { name: 'Vercel Token Pass' })).toBeInTheDocument()
    expect(screen.getByRole('meter', { name: 'Vercel Token Pass: 5-hour window' })).toBeInTheDocument()
    expect(screen.getByText(/\$4\.00 left until/)).toBeInTheDocument()
    expect(screen.getByText(/Resets at/)).toBeInTheDocument()
    expect(screen.queryByRole('group', { name: 'Vercel Token Pass' })).not.toBeInTheDocument()
    first.unmount()
    mock.spend = { ...s, providers: [{ ...pass, next_rollover: null, plan: { ...pass.plan, window_resets_at: null } }], keys: { vercel: true } }
    const second = setup(<App />, { route: '/cloud' })
    expect(await screen.findByText('No window is running')).toBeInTheDocument()
    expect(screen.getByText(/\$4\.00 left this month/)).toBeInTheDocument()
    second.unmount()
    mock.spend = { ...s, providers: [{ ...pass, budget: null, plan: null }], keys: { vercel: true } }
    setup(<App />, { route: '/cloud' })
    expect(await screen.findByText('Vercel did not say what is left')).toBeInTheDocument()
  })

  it('splits out what went through the batch API, in the budget, the breakdown, a chart and the log', async () => {
    const s = spendFixtures.spend()
    mock.spend = { ...s, providers: [{ ...s.providers[0], batch_spent: 12.5, batch_calls: 900, batch_saved: 12.5 }] }
    const { user } = setup(<App />, { route: '/cloud' })
    expect(await screen.findByText('$12.50 of it in batches (900 calls), about $12.50 less than made at once')).toBeInTheDocument()
    expect(await screen.findByRole('img', { name: 'Spend in batches per day' })).toBeInTheDocument()
    const table = await screen.findByRole('grid', { name: 'Spend by key, model and app' })
    expect(within(table).getByText('$0.50 (6)')).toBeInTheDocument()
    const log = await screen.findByRole('grid', { name: 'Request log' })
    expect(within(log).getByText('In a batch')).toBeInTheDocument()
    expect(within(log).getByText('At once')).toBeInTheDocument()
    await user.click(within(log).getByRole('button', { name: /call #3/ }))
    expect(await screen.findByText('msgbatch_1')).toBeInTheDocument()
    await user.selectOptions(screen.getByLabelText('Sent'), 'false')
    await waitFor(() => expect(within(screen.getByRole('grid', { name: 'Request log' })).queryByText('In a batch')).not.toBeInTheDocument())
  })

  it('saves a budget and its rollover date, and says why a refusal failed', async () => {
    const { user } = setup(<App />, { route: '/cloud' })
    const claude = await screen.findByRole('group', { name: 'Claude API' })
    const budget = within(claude).getByLabelText('Budget (US$)')
    await user.clear(budget)
    await user.type(budget, '50')
    await user.click(screen.getByRole('button', { name: 'Save budgets' }))
    await waitFor(() => expect(mock.spend.providers[0].budget).toBe(50))
    expect(mock.spend.providers[0].rollover).toBe('2027-01-08')
    server.use(http.put('/api/settings', () => HttpResponse.json({ detail: 'claude_rollover must be a date, YYYY-MM-DD' }, { status: 400 })))
    await user.click(screen.getByRole('button', { name: 'Save budgets' }))
    expect(await screen.findByText('claude_rollover must be a date, YYYY-MM-DD')).toBeInTheDocument()
  })

  it('charts spend and calls, breaks them down and filters by key, model, app, outcome and period', async () => {
    const { user } = setup(<App />, { route: '/cloud' })
    expect(await screen.findByRole('img', { name: 'Spend per day' })).toBeInTheDocument()
    expect(screen.getByRole('img', { name: 'Calls per day' })).toBeInTheDocument()
    const table = await screen.findByRole('grid', { name: 'Spend by key, model and app' })
    expect(within(table).getByText('$1.50')).toBeInTheDocument()
    await user.selectOptions(screen.getByLabelText('Model'), 'claude-haiku-5-5')
    await user.selectOptions(screen.getByLabelText('App'), 'evals')
    await user.selectOptions(screen.getByLabelText('Period'), '1')
    expect(await screen.findByRole('img', { name: 'Calls per hour' })).toBeInTheDocument()
    await user.selectOptions(screen.getByLabelText('Period'), '30')
    await user.selectOptions(screen.getByLabelText('Key'), 'nim')
    await user.selectOptions(screen.getByLabelText('Outcome'), 'false')
    const log = await screen.findByRole('grid', { name: 'Request log' })
    await waitFor(() => expect(within(log).getAllByRole('row')).toHaveLength(2))
    expect(within(log).getByText('Failed')).toBeInTheDocument()
    await user.selectOptions(screen.getByLabelText('Outcome'), 'true')
    expect(await screen.findByText('No calls match')).toBeInTheDocument()
  })

  it('opens a call to show what was sent and what came back', async () => {
    const { user } = setup(<App />, { route: '/cloud' })
    const log = await screen.findByRole('grid', { name: 'Request log' })
    await user.click(within(log).getByRole('button', { name: /call #3/ }))
    expect(await screen.findByText('Describe the photo.')).toBeInTheDocument()
    expect(screen.getByText('Be brief.')).toBeInTheDocument()
    expect(screen.getByText('{"scene": "a beach"}')).toBeInTheDocument()
    expect(screen.getByText('/p/a.jpg')).toBeInTheDocument()
    expect(screen.getByText('evals, job #7')).toBeInTheDocument()
    await user.click(within(log).getByRole('button', { name: /call #2/ }))
    expect(await screen.findByText('HTTP 429: slow down')).toBeInTheDocument()
    expect(screen.getByText('No answer.')).toBeInTheDocument()
  })

  it('loads older calls, and shows a failure to load them', async () => {
    mock.callPages = 2
    const { user, unmount } = setup(<App />, { route: '/cloud' })
    await user.click(await screen.findByRole('button', { name: 'Show older calls' }))
    expect(await screen.findByText('claude-sonnet-5-5')).toBeInTheDocument()
    unmount()
    server.use(http.get('/api/spend/calls', ({ request }) => new URL(request.url).searchParams.get('before') ? HttpResponse.json({ detail: 'boom' }, { status: 500 }) : HttpResponse.json({ calls: spendFixtures.calls(), next: 2 })))
    const r = setup(<App />, { route: '/cloud' })
    await r.user.click(await screen.findByRole('button', { name: 'Show older calls' }))
    expect(await screen.findByRole('alert')).toBeInTheDocument()
  })
})
