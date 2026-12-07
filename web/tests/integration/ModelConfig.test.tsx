import { describe, expect, it } from 'vitest'
import App from '../../src/App'
import { mock } from '../utils/server'
import { screen, setup, waitFor, within } from '../utils/render'

describe('Model config', () => {
  it('shows each model with its group and what it takes, and saves a change', async () => {
    const { user } = setup(<App />, { route: '/model-config' })
    const haiku = (await screen.findByText('haiku')).closest('section')!
    expect(within(haiku).getByRole('combobox', { name: 'Size group of haiku' })).toHaveValue('small')
    expect(within(haiku).getByRole('checkbox', { name: 'Tools' })).toBeChecked()
    expect(within(haiku).getByRole('button', { name: 'Save' })).toBeDisabled()

    await user.selectOptions(within(haiku).getByRole('combobox', { name: 'Size group of haiku' }), 'large')
    await user.click(within(haiku).getByRole('checkbox', { name: 'Pictures' }))
    await user.click(within(haiku).getByRole('button', { name: 'Save' }))
    await waitFor(() => expect(mock.modelConfig.models[0]).toMatchObject({ size: 'large', capabilities: ['tools'], edited: true }))
    // After the save the page re-reads the table and the row is drawn again with what the server kept: clean, with the new values
    await waitFor(() => {
      const row = screen.getByText('haiku').closest('section')!
      expect(within(row).queryByText('Not saved')).toBeNull()
      expect(within(row).getByRole('combobox', { name: 'Size group of haiku' })).toHaveValue('large')
    })
  })
})
