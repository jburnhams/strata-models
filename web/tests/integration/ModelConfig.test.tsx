import { describe, expect, it } from 'vitest'
import App from '../../src/App'
import { mock } from '../utils/server'
import { screen, setup, waitFor, within } from '../utils/render'

describe('Model config', () => {
  it('shows each model with its group and what it takes, and saves a change', async () => {
    const { user } = setup(<App />, { route: '/model-config' })
    const haiku = (await screen.findByText('haiku')).closest('section')!
    expect(within(haiku).getByRole('checkbox', { name: 'Small (Haiku class)' })).toBeChecked()
    expect(within(haiku).getByRole('checkbox', { name: 'Small-fast (the quick end of small)' })).toBeChecked() // in two groups at once
    expect(within(haiku).getByRole('checkbox', { name: 'Large (Opus class)' })).not.toBeChecked()
    expect(screen.getByText(/1 small, 1 small-fast, 0 medium, 0 large/)).toBeInTheDocument()
    expect(within(haiku).getByRole('checkbox', { name: 'Tools' })).toBeChecked()
    expect(within(haiku).getByRole('button', { name: 'Save' })).toBeDisabled()

    await user.click(within(haiku).getByRole('checkbox', { name: 'Small-fast (the quick end of small)' }))
    await user.click(within(haiku).getByRole('checkbox', { name: 'Large (Opus class)' }))
    await user.click(within(haiku).getByRole('checkbox', { name: 'Pictures' }))
    const priority = within(haiku).getByRole('spinbutton', { name: 'Priority of haiku' })
    expect(priority).toHaveValue(10)
    await user.clear(priority)
    await user.type(priority, '5')
    await user.click(within(haiku).getByRole('button', { name: 'Save' }))
    await waitFor(() => expect(mock.modelConfig.models[0]).toMatchObject({ size: 'small,large', capabilities: ['tools'], priority: 5, edited: true }))
    // After the save the page re-reads the table and the row is drawn again with what the server kept: clean, with the new values
    await waitFor(() => {
      const row = screen.getByText('haiku').closest('section')!
      expect(within(row).queryByText('Not saved')).toBeNull()
      expect(within(row).getByRole('checkbox', { name: 'Large (Opus class)' })).toBeChecked()
      expect(within(row).getByRole('checkbox', { name: 'Small-fast (the quick end of small)' })).not.toBeChecked()
    })
  })
})

describe('Model config order', () => {
  it('lists each group in the order it is tried, and takes only whole numbers or none', async () => {
    const [haiku, qwen] = mock.modelConfig.models
    mock.modelConfig.models = [
      qwen,
      { ...haiku, key: 'none-b', priority: null },
      { ...haiku, key: 'none-a', priority: null },
      { ...haiku, key: 'second', priority: 20 },
      haiku,
      { ...haiku, key: 'big', size: 'large', priority: 1 },
    ]
    const { user } = setup(<App />, { route: '/model-config' })
    await screen.findByText('big')
    const order = screen.getAllByRole('spinbutton').map(i => i.getAttribute('aria-label')!.replace('Priority of ', ''))
    expect(order).toEqual(['haiku', 'second', 'none-a', 'none-b', 'big', 'qwen'])

    const row = screen.getByText('haiku').closest('section')!
    const input = within(row).getByRole('spinbutton')
    await user.clear(input)
    expect(within(row).getByRole('button', { name: 'Save' })).toBeEnabled() // none: follow the catalogue
    await user.type(input, '1.5')
    expect(within(row).getByText('A whole number from 1 to 9999')).toBeInTheDocument()
    expect(within(row).getByRole('button', { name: 'Save' })).toBeDisabled()
  })
})
