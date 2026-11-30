import { describe, expect, it } from 'vitest'
import App from '../../src/App'
import { paramsOf, sizeLike } from '../../src/components/GeneratePage'
import { mock } from '../utils/server'
import { fireEvent } from '@testing-library/react'
import { screen, setup, waitFor } from '../utils/render'
import { http, HttpResponse, server } from '../utils/server'

describe('Generate', () => {
  it('needs only a prompt, keeps the settings under Advanced, and shows the picture', async () => {
    const { user } = setup(<App />, { route: '/generate' })
    expect(await screen.findByText('No pictures yet')).toBeInTheDocument()
    const go = screen.getByRole('button', { name: 'Generate' }); expect(go).toBeDisabled()
    expect(screen.queryByLabelText('Seed')).not.toBeInTheDocument()
    await user.type(screen.getByLabelText('What should the picture show?'), 'a hare')
    await user.click(go)
    expect(await screen.findByRole('img', { name: 'a hare' })).toBeInTheDocument()
    expect(screen.getByText(/seed 5 .* prompt expanded by flux3-klein-pup in 4.8/)).toBeInTheDocument()
    expect(screen.getByText('The prompt as expanded')).toBeInTheDocument()
    expect(mock.calls).toEqual(['generate a hare'])
  })
  it('opens Advanced for model, size, seed and steps, and adds a reference picture', async () => {
    const { user } = setup(<App />, { route: '/generate' })
    await user.click(await screen.findByRole('button', { name: 'Advanced' }))
    expect(await screen.findByRole('option', { name: 'Default (flux3-klein)' })).toBeInTheDocument()
    const expand = screen.getByRole('checkbox', { name: /Expand the prompt/ }); expect(expand).toBeChecked()
    await user.click(expand); expect(expand).not.toBeChecked()
    await user.selectOptions(screen.getByLabelText('Size and shape'), '832x1216')
    await user.type(screen.getByLabelText('Seed'), '42')
    expect(screen.getByRole('button', { name: 'Add more pictures' })).toBeDisabled()
  })
  it('takes a main picture and more pictures, in order, and keeps the main picture\'s shape', async () => {
    let sent: Record<string, unknown> = {}
    server.use(http.post('/api/jobs', async ({ request }) => { sent = ((await request.json()) as { params: Record<string, unknown> }).params; return HttpResponse.json({ id: 99, status: 'queued' }, { status: 201 }) }))
    let n = 0
    server.use(http.post('/api/images/upload', () => HttpResponse.json({ path: `/d/uploads/${++n}.png` }, { status: 201 })))
    const { user } = setup(<App />, { route: '/generate' })
    const inputs = () => document.querySelectorAll('input[type=file]') as NodeListOf<HTMLInputElement>
    const png = (name: string) => new File(['png'], name, { type: 'image/png' })
    await screen.findByText('Add the main picture')
    await user.upload(inputs()[0], png('main.png'))
    const main = await screen.findByRole('img', { name: 'Image 1, the main picture' })
    Object.defineProperties(main, { naturalWidth: { value: 1200 }, naturalHeight: { value: 1800 }, complete: { value: true } })
    fireEvent.load(main)
    await user.upload(inputs()[1], [png('a.png'), png('b.png')])
    expect(await screen.findByRole('img', { name: 'Image 3' })).toBeInTheDocument()
    expect(screen.getByText(/3\spictures of 10/)).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Remove image 2' }))
    await user.click(screen.getByRole('button', { name: 'Advanced' }))
    expect(await screen.findByText('Now 832 × 1248.')).toBeInTheDocument()
    await user.type(screen.getByLabelText('What should the picture show?'), 'put the dog from image 2 in image 1')
    await user.click(screen.getByRole('button', { name: 'Generate' }))
    expect(await screen.findByRole('img', { name: 'a hare' })).toBeInTheDocument()
    expect(sent).toMatchObject({ prompt: 'put the dog from image 2 in image 1', width: 832, height: 1248, ref_images: ['/d/uploads/1.png', '/d/uploads/3.png'] })
    await user.upload(inputs()[0], png('main2.png'))
    expect(await screen.findByText(/2\spictures of 10/)).toBeInTheDocument()
    expect(screen.getByText('Now 1024 × 1024.')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Remove image 1, the main picture' }))
    expect(screen.getByRole('img', { name: 'Image 1, the main picture' })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Clear pictures' }))
    expect(screen.getByText('Add the main picture')).toBeInTheDocument()
  })
  it('sizes like the main picture', () => {
    expect(sizeLike(1200, 1800)).toBe('832x1248')
    expect(sizeLike(4000, 3000)).toBe('1184x880')
    expect(sizeLike(100, 10000)).toBe('256x2048')
    expect(sizeLike(0, 0)).toBe('1024x1024')
  })
  it('says why when it fails, and lists earlier pictures', async () => {
    mock.images = [{ id: 1, app: 'web', model: 'flux3-klein', prompt: 'an owl', finished_at: 1, path: '/d/g/o.png', width: 1024, height: 1024, seed: 1, steps: 16, seconds: 9, peak_vram_mb: 6000 }]
    const { user } = setup(<App />, { route: '/generate' })
    expect(await screen.findByText('an owl')).toBeInTheDocument()
    await user.type(screen.getByLabelText('What should the picture show?'), 'fail')
    await user.click(screen.getByRole('button', { name: 'Generate' }))
    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('stable-diffusion.cpp is not installed'))
  })
  it('sends only the settings that were set', () => {
    expect(paramsOf({ prompt: ' a ', size: '1216x832', seed: '', steps: '', guidance: '', refs: [] })).toEqual({ prompt: 'a', width: 1216, height: 832 })
    expect(paramsOf({ prompt: 'a', size: '768x768', seed: '3', steps: '8', guidance: '1.5', refs: ['/r.png'] })).toEqual({ prompt: 'a', width: 768, height: 768, seed: 3, steps: 8, cfg_scale: 1.5, ref_images: ['/r.png'] })
    expect(paramsOf({ prompt: 'a', size: '768x768', seed: '', steps: '', guidance: '', refs: [], expand: false })).toEqual({ prompt: 'a', width: 768, height: 768, upsample: false })
  })
})

import { imagesApi, evalsApi } from '../../src/api'
describe('API errors', () => {
  it('turns refusals into sentences', async () => {
    server.use(http.post('/api/images/upload', () => HttpResponse.json({ detail: 'a reference is a .png' }, { status: 400 })), http.post('/api/images/upload?x', () => HttpResponse.text('x')))
    await expect(imagesApi.upload(new File(['x'], 'a.exe'))).rejects.toThrow('a reference is a .png')
    server.use(http.post('/api/images/upload', () => new HttpResponse('boom', { status: 500, statusText: 'Server Error' })))
    await expect(imagesApi.upload(new File(['x'], 'a.png'))).rejects.toThrow('500 Server Error')
    server.use(http.get('/api/evals/:name/report', () => new HttpResponse('no', { status: 404, statusText: 'Not Found' })))
    await expect(evalsApi.report('x')).rejects.toThrow('404 Not Found')
    server.use(http.post('/api/evals/:name/run', () => new HttpResponse('x', { status: 409, statusText: 'Conflict' })))
    await expect(evalsApi.run('x')).rejects.toThrow('409 Conflict')
    expect(evalsApi.mediaUrl('a b', 'c')).toBe('/api/evals/a%20b/media/c')
    expect((await imagesApi.list(5)).items).toEqual([])
  })
  it('stops waiting when a job is withdrawn', async () => {
    server.use(http.get('/api/jobs/99', () => HttpResponse.json({ id: 99, status: 'cancelled', error: null })))
    await expect(imagesApi.generate(undefined, { prompt: 'x' })).rejects.toThrow('the job was cancelled')
  })
})
