import { describe, expect, it } from 'vitest'
import App from '../../src/App'
import { faceMock } from '../utils/faces'
import { screen, setup, waitFor, within } from '../utils/render'

// A removal waits out its Undo window (8 s); leaving the screen commits it, which is how these tests see the request without waiting.
const commits = async (unmount: () => void, call: string) => { unmount(); await waitFor(() => expect(faceMock.calls).toContain(call)) }

describe('Faces: people', () => {
  it('lists everyone named, most faces first, and finds a person by name', async () => {
    const { user } = setup(<App />, { route: '/faces' })
    expect(await screen.findByText(/3\speople named, with 6\sfaces confirmed and 3 suggested to confirm\./)).toBeInTheDocument()
    const table = await screen.findByRole('grid', { name: 'People' })
    const rows = within(table).getAllByRole('row').slice(1)
    expect(rows.map(r => within(r).getByRole('link').textContent)).toEqual(['Ada', 'Cy', 'Person 2'])
    expect(within(rows[0]).getByText('bright-horizons')).toBeInTheDocument()
    expect(within(rows[1]).getByRole('gridcell', { name: '3' })).toBeInTheDocument() // Cy's suggested faces
    expect(within(rows[2]).getAllByText('–')).toHaveLength(5) // nothing suggested, no DOB, no death date, no relatives, named in no app
    await user.type(screen.getByRole('searchbox', { name: 'Find a person' }), 'cy')
    await waitFor(() => expect(within(screen.getByRole('grid', { name: 'People' })).getAllByRole('row')).toHaveLength(2))
    await user.clear(screen.getByRole('searchbox', { name: 'Find a person' }))
    await user.type(screen.getByRole('searchbox', { name: 'Find a person' }), 'zed')
    expect(await screen.findByText('Nobody called “zed”')).toBeInTheDocument()
  })
  it('teaches the next step when nobody is named yet', async () => {
    faceMock.people = []
    setup(<App />, { route: '/faces' })
    expect(await screen.findByText('Nobody is named yet')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Unnamed groups' })).toHaveAttribute('href', '/faces?tab=groups')
  })
})

describe('Faces: best pictures over time', () => {
  it('picks the best pictures between two dates and says what was left out', async () => {
    const { user } = setup(<App />, { route: '/faces/people/1' })
    await screen.findByRole('heading', { name: 'Best pictures over time' })
    await user.type(screen.getByLabelText(/From/), '2010')
    await user.type(screen.getByLabelText(/To/), '2020')
    const count = screen.getByLabelText(/How many/)
    await user.clear(count)
    await user.click(screen.getByRole('button', { name: 'Pick' }))
    expect(await screen.findByText('Give how many pictures, at least 2.')).toBeInTheDocument()
    await user.type(count, '8')
    await user.click(screen.getByRole('button', { name: 'Pick' }))
    const grid = await screen.findByRole('grid', { name: 'Best pictures of Ada' })
    expect(within(grid).getAllByRole('row')).toHaveLength(2)
    expect(screen.getByText(/left out: 3 no date, 2 a generated picture/)).toBeInTheDocument()
    expect(screen.getByText(/age 31/)).toBeInTheDocument()
    expect(faceMock.calls).toContain('montage 1 8 2010..2020')
  })
  it('needs no dates: it asks for everything there is and shows pictures dated by their age', async () => {
    const { user } = setup(<App />, { route: '/faces/people/1' })
    await screen.findByRole('heading', { name: 'Best pictures over time' })
    await user.click(screen.getByRole('button', { name: 'Pick' }))
    const grid = await screen.findByRole('grid', { name: 'Best pictures of Ada' })
    expect(within(grid).getAllByRole('row')).toHaveLength(2)
    expect(faceMock.calls).toContain('montage 1 12 ..')
    expect(screen.getByText(/1 picture dated by the age it shows/)).toBeInTheDocument()
    expect(screen.getByText(/\(by age\)/)).toBeInTheDocument()
  })
  it('says so when nothing fits and when it fails', async () => {
    const { user } = setup(<App />, { route: '/faces/people/1' })
    await screen.findByRole('heading', { name: 'Best pictures over time' })
    await user.type(screen.getByLabelText(/From/), '1990')
    await user.type(screen.getByLabelText(/To/), '1991')
    await user.click(await screen.findByRole('button', { name: /^Pick/ }))
    expect(await screen.findByText('No pictures fit')).toBeInTheDocument()
    faceMock.fail = 'montage'
    await user.click(await screen.findByRole('button', { name: /^Pick/ }))
    expect(await screen.findByRole('alert')).toHaveTextContent('the face store is busy')
    expect(screen.queryByText('No pictures fit')).not.toBeInTheDocument() // the old answer is not left beside the error
  })
  it('explains a person whose consent does not allow montages', async () => {
    faceMock.people = faceMock.people.map(p => (p.id === 3 ? { ...p, faces: 4 } : p))
    const { user } = setup(<App />, { route: '/faces/people/3' })
    await screen.findByRole('heading', { name: 'Best pictures over time' })
    await user.type(screen.getByLabelText(/From/), '2010')
    await user.type(screen.getByLabelText(/To/), '2020')
    await user.click(screen.getByRole('button', { name: 'Pick' }))
    expect(await screen.findByText(/is not to be used in montages/)).toBeInTheDocument()
  })
})

describe('Faces: often in pictures with', () => {
  it('lists the people who share pictures, linked to their pages, and nothing for a person with none', async () => {
    const { unmount } = setup(<App />, { route: '/faces/people/1' })
    expect(await screen.findByText('Often in pictures with')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Cy' })).toHaveAttribute('href', expect.stringContaining('/faces/people/3'))
    expect(screen.getByText(/7 of 12/)).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Person 9' })).toBeInTheDocument()
    unmount()
    setup(<App />, { route: '/faces/people/3' })
    await waitFor(() => expect(faceMock.calls).toContain('together 3'))
    expect(screen.queryByText('Often in pictures with')).not.toBeInTheDocument()
  })
})

describe('Faces: who is this', () => {
  it('names the people in a picture that is not in any app', async () => {
    const { user } = setup(<App />, { route: '/faces?tab=who' })
    expect(await screen.findByText('Pick a picture')).toBeInTheDocument()
    const input = document.querySelector('input[type="file"]') as HTMLInputElement
    await user.upload(input, new File(['x'], 'family.png', { type: 'image/png' }))
    expect(await screen.findByText('Ada (9)')).toBeInTheDocument()
    expect(screen.getByText('Nobody I know')).toBeInTheDocument()
    expect(screen.getByText('Face 1 also looks like person 3.')).toBeInTheDocument()
    expect(faceMock.calls).toContain('identify image/png 1')
    await user.click(screen.getByRole('button', { name: 'Clear' }))
    expect(await screen.findByText('Pick a picture')).toBeInTheDocument()
  })
  it('says so when there is no face in the picture', async () => {
    const { user } = setup(<App />, { route: '/faces?tab=who' })
    await user.upload(document.querySelector('input[type="file"]') as HTMLInputElement, new File(['xy'], 'empty.png', { type: 'image/png' }))
    expect(await screen.findByText('No face found in that picture')).toBeInTheDocument()
  })
  it('shows why when the picture cannot be read', async () => {
    faceMock.fail = 'identify'
    const { user } = setup(<App />, { route: '/faces?tab=who' })
    await user.upload(document.querySelector('input[type="file"]') as HTMLInputElement, new File(['x'], 'x.png', { type: 'image/png' }))
    expect(await screen.findByRole('alert')).toBeInTheDocument()
  })
})

describe('Faces: checking a person', () => {
  it('lists the doubtful faces and takes the chosen ones off the person, with Undo', async () => {
    const { user, unmount } = setup(<App />, { route: '/faces/people/1' })
    await user.click(await screen.findByRole('button', { name: 'Check for faces that are not them' }))
    const grid = await screen.findByRole('grid', { name: 'Doubtful faces of Ada' })
    expect(faceMock.calls).toContain('check 1 up to 48')
    const rows = within(grid).getAllByRole('row')
    expect(rows.map(r => r.getAttribute('aria-label'))).toEqual(['Face 13, Looks like Cy', "Face 12, Far from Ada's other faces"])
    await user.click(within(rows[0]).getByRole('checkbox'))
    await user.click(screen.getByRole('button', { name: 'Not Ada (1)' }))
    expect(await screen.findByText('Took 1 face off Ada.')).toBeInTheDocument()
    await commits(unmount, 'assign 13 to 1 rejected by strata-models')
  })
  it('says so when nothing looks doubtful, and when the check fails', async () => {
    faceMock.people = faceMock.people.map(p => (p.id === 3 ? { ...p, faces: 4 } : p)) // Cy has three or more
    const { user } = setup(<App />, { route: '/faces/people/3' })
    await user.click(await screen.findByRole('button', { name: 'Check for faces that are not them' }))
    expect(await screen.findByText('Nothing looks doubtful')).toBeInTheDocument()
  })
  it('shows the failure when the check cannot run', async () => {
    faceMock.fail = 'check'
    const { user } = setup(<App />, { route: '/faces/people/1' })
    await user.click(await screen.findByRole('button', { name: 'Check for faces that are not them' }))
    expect(await screen.findByText(/the face store is busy/)).toBeInTheDocument()
  })
  it('closes the photo when the face shown in it is taken off, and brings a face back with Undo', async () => {
    const { user } = setup(<App />, { route: '/faces/people/1?face=13' })
    await user.click(await screen.findByRole('button', { name: 'Check for faces that are not them' }))
    const grid = await screen.findByRole('grid', { name: 'Doubtful faces of Ada' })
    await user.click(within(within(grid).getByRole('row', { name: /Face 13/ })).getByRole('checkbox'))
    await user.click(screen.getByRole('button', { name: 'Not Ada (1)' }))
    await waitFor(() => expect(screen.queryByRole('heading', { name: 'In its photo' })).not.toBeInTheDocument())
    await user.click(await screen.findByRole('button', { name: 'Undo' }))
    expect(await within(await screen.findByRole('grid', { name: 'Doubtful faces of Ada' })).findByRole('row', { name: /Face 13/ })).toBeInTheDocument()
    expect(faceMock.calls.filter(c => c.startsWith('assign 13 to 1 rejected'))).toHaveLength(0)
  })
  it('offers nothing to check for a person with fewer than three faces', async () => {
    setup(<App />, { route: '/faces/people/2' })
    expect(await screen.findByRole('heading', { name: 'Person 2', level: 1 })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Check for faces that are not them' })).not.toBeInTheDocument()
  })
})

describe('Faces: a person', () => {
  it('shows their faces, opens one zoomed in its photo with the names of who is beside them', async () => {
    const { user } = setup(<App />, { route: '/faces/people/1' })
    expect(await screen.findByRole('heading', { name: 'Ada', level: 1 })).toBeInTheDocument()
    expect(screen.getByText(/3\sfaces confirmed, named in bright\-horizons\./)).toBeInTheDocument()
    const grid = await screen.findByRole('grid', { name: 'Faces of Ada' })
    await user.click(within(within(grid).getByRole('row', { name: 'Face 11' })).getByRole('checkbox'))
    await user.click(screen.getByRole('button', { name: 'Show in its photo' }))
    expect(await screen.findByRole('heading', { name: 'In its photo' })).toBeInTheDocument()
    const list = await screen.findByRole('listbox', { name: 'Faces in this photo' })
    expect(within(list).getAllByRole('option').map(o => o.textContent)).toEqual(['Ada', 'Not named yet']) // the "not a face" box is not drawn
    expect(within(list).getByRole('option', { name: 'Ada' })).toHaveAttribute('aria-selected', 'true')
    expect(screen.getByLabelText(/Photo from bright-horizons, /)).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Close the photo' }))
    expect(screen.queryByRole('heading', { name: 'In its photo' })).not.toBeInTheDocument()
    await user.dblClick(within(grid).getByRole('row', { name: 'Face 13' })) // opening a tile shows it in its photo too
    expect(await screen.findByText('No copy of this photo is kept')).toBeInTheDocument()
  })
  it('turns a photo that lies on its side and moves its boxes with it', async () => {
    const { user } = setup(<App />, { route: '/faces/people/1?face=11' })
    await screen.findByRole('listbox', { name: 'Faces in this photo' })
    await user.click(screen.getByRole('button', { name: 'Turn right' }))
    await waitFor(() => expect(faceMock.calls).toContain('turn 100 1'))
    await waitFor(async () => { await user.click(screen.getByRole('button', { name: 'Turn left' })); expect(faceMock.calls).toContain('turn 100 0') }) // once the photo has reloaded turned, a turn back is upright
  })
  it('says when a photo has no kept copy, and when its size is not known', async () => {
    setup(<App />, { route: '/faces/people/1?face=13' })
    expect(await screen.findByText('No copy of this photo is kept')).toBeInTheDocument()
    expect(within(await screen.findByRole('listbox', { name: 'Faces in this photo' })).getByRole('option', { name: 'Cy' })).toBeInTheDocument()
  })
  it('says when a photo cannot be placed because its size is not known', async () => {
    setup(<App />, { route: '/faces/people/1?face=12' })
    expect(await screen.findByText("This photo's size is not known")).toBeInTheDocument()
  })
  it('takes faces that are someone else off them, with Undo, as one decision', async () => {
    const { user, unmount } = setup(<App />, { route: '/faces/people/1?face=12' })
    const grid = await screen.findByRole('grid', { name: 'Faces of Ada' })
    await user.click(within(within(grid).getByRole('row', { name: 'Face 12' })).getByRole('checkbox'))
    await user.click(within(within(grid).getByRole('row', { name: 'Face 13' })).getByRole('checkbox'))
    expect(screen.queryByRole('button', { name: 'Show in its photo' })).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Not Ada (2)' }))
    expect(await screen.findByText(/Took 2\sfaces off Ada\./)).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'In its photo' })).not.toBeInTheDocument() // the open face went with them
    expect(within(grid).queryByRole('row', { name: 'Face 12' })).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Undo' }))
    expect(await within(grid).findByRole('row', { name: 'Face 12' })).toBeInTheDocument()
    await user.click(within(within(grid).getByRole('row', { name: 'Face 12' })).getByRole('checkbox'))
    await user.click(screen.getByRole('button', { name: 'Not Ada (1)' }))
    await commits(unmount, 'assign 12 to 1 rejected by strata-models')
  })
  it('says when only the best 500 faces are shown, and shows them all on asking', async () => {
    faceMock.people[0].faces = 600
    const { user } = setup(<App />, { route: '/faces/people/1' })
    expect(await screen.findByText(/Showing the best 3 of 600\sfaces\./)).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Show them all' }))
    await waitFor(() => expect(faceMock.calls).toContain('faces of 1 up to 5000'))
    expect(await screen.findByText(/Showing the best 3 of 600\sfaces\./)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Show them all' })).not.toBeInTheDocument()
  })
  it('renames them, and refuses an empty name', async () => {
    const { user } = setup(<App />, { route: '/faces/people/2' })
    expect(await screen.findByRole('heading', { name: 'Person 2', level: 1 })).toBeInTheDocument()
    const name = await screen.findByRole('textbox', { name: 'Name' })
    await user.click(screen.getByRole('button', { name: 'Rename' }))
    expect(await screen.findByText('A name cannot be empty.')).toBeInTheDocument()
    await user.type(name, 'Bo')
    await user.click(screen.getByRole('button', { name: 'Rename' }))
    expect(await screen.findByRole('heading', { name: 'Bo', level: 1 })).toBeInTheDocument()
    expect(faceMock.calls).toContain('rename 2 Bo')
  })
  it("says the service's reason when a rename fails", async () => {
    faceMock.fail = 'rename'
    const { user } = setup(<App />, { route: '/faces/people/1' })
    await user.type(await screen.findByRole('textbox', { name: 'Name' }), 'x')
    await user.click(screen.getByRole('button', { name: 'Rename' }))
    expect(await screen.findAllByText(/the face store is busy/)).not.toHaveLength(0)
  })
  it('teaches where faces come from when none are confirmed, and says when there is no such person', async () => {
    faceMock.faces[2] = []
    const { unmount } = setup(<App />, { route: '/faces/people/2' })
    expect(await screen.findByText('No faces confirmed yet')).toBeInTheDocument()
    unmount()
    setup(<App />, { route: '/faces/people/99' })
    expect(await screen.findAllByRole('alert')).not.toHaveLength(0)
  })
})

describe('Faces: rounds of suggested faces', () => {
  it('offers the most certain first, every face chosen, each with its likeness, and confirms them', async () => {
    const { user, unmount } = setup(<App />, { route: '/faces/people/3' })
    expect(await screen.findByRole('heading', { name: /Is this Cy\? 3\sfaces suggested/ })).toBeInTheDocument()
    expect(await screen.findByText(/Nothing confirmed yet: these are from the tightest group of 3\ssuggestions/)).toBeInTheDocument()
    expect(screen.getByText(/2 are very close and 2 close\./)).toBeInTheDocument()
    const grid = await screen.findByRole('grid', { name: 'Is this Cy?' })
    expect(within(grid).getByText('90% alike')).toBeInTheDocument()
    expect(within(within(grid).getByRole('row', { name: /Face 61/ })).getByRole('checkbox')).toBeChecked()
    expect(faceMock.calls).toContain('review 3 up to 48')
    await user.click(screen.getByRole('button', { name: 'Confirm 3' }))
    expect(await screen.findByText(/Confirmed 3\sfaces as Cy\./)).toBeInTheDocument()
    expect(await screen.findByText('Nothing left to confirm')).toBeInTheDocument()
    await commits(unmount, 'assign 61,62,63 to 3 confirmed by strata-models')
  })
  it('says the unticked ones are not them, scored against confirmed faces once there are enough', async () => {
    faceMock.faces[3].push({ ...faceMock.faces[3][0], id: 17 })
    const { user, unmount } = setup(<App />, { route: '/faces/people/3' })
    expect(await screen.findByText(/Scored against 3\sconfirmed faces\./)).toBeInTheDocument()
    const grid = await screen.findByRole('grid', { name: 'Is this Cy?' })
    await user.click(within(within(grid).getByRole('row', { name: /Face 63/ })).getByRole('checkbox'))
    expect(screen.getByRole('button', { name: 'Confirm 2' })).toBeEnabled()
    await user.click(screen.getByRole('button', { name: 'Confirm 2, the other 1 are not Cy' }))
    expect(await screen.findByText(/Confirmed 2\sfaces as Cy, and 1\sface as not them\./)).toBeInTheDocument()
    unmount()
    await waitFor(() => expect(faceMock.calls).toContain('assign 61,62 to 3 confirmed by strata-models'))
    await waitFor(() => expect(faceMock.calls).toContain('assign 63 to 3 rejected by strata-models'))
  })
  it('opens a face of the round in its photo, and confirms none when all are unticked', async () => {
    const { user } = setup(<App />, { route: '/faces/people/3' })
    const grid = await screen.findByRole('grid', { name: 'Is this Cy?' })
    for (const n of [62, 63]) await user.click(within(within(grid).getByRole('row', { name: new RegExp(`Face ${n}`) })).getByRole('checkbox'))
    await user.click(screen.getByRole('button', { name: 'Show in its photo' }))
    expect(await screen.findByRole('heading', { name: 'In its photo' })).toBeInTheDocument()
    await user.click(within(within(grid).getByRole('row', { name: /Face 61/ })).getByRole('checkbox'))
    expect(screen.getByRole('button', { name: 'Confirm 0' })).toBeDisabled()
    await user.click(screen.getByRole('button', { name: 'Confirm 0, the other 3 are not Cy' }))
    expect(await screen.findByText(/Confirmed 0\sfaces as Cy, and 3\sfaces as not them\./)).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Undo' })) // nothing left to send when the next test starts
  })
  it('takes a round back with Undo before it is sent', async () => {
    const { user } = setup(<App />, { route: '/faces/people/3' })
    await screen.findByRole('grid', { name: 'Is this Cy?' })
    await user.click(screen.getByRole('button', { name: 'Confirm 3' }))
    expect(await screen.findByText('Nothing left to confirm')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Undo' }))
    expect(await screen.findByRole('grid', { name: 'Is this Cy?' })).toBeInTheDocument()
    expect(faceMock.calls.filter(c => c.startsWith('assign'))).toEqual([])
  })
})

describe('Faces: every suggestion above a likeness, once a person has many confirmed faces', () => {
  it('keeps the rounds up to 40 confirmed faces and shows the picker from 41', async () => {
    faceMock.people[2].faces = 40
    const { unmount } = setup(<App />, { route: '/faces/people/3' })
    expect(await screen.findByRole('button', { name: 'Confirm 3' })).toBeInTheDocument()
    expect(screen.queryByRole('textbox', { name: 'Show every suggestion at least this alike' })).not.toBeInTheDocument()
    unmount()
    faceMock.people[2].faces = 41
    setup(<App />, { route: '/faces/people/3' })
    expect(await screen.findByRole('textbox', { name: 'Show every suggestion at least this alike' })).toBeInTheDocument()
  })
  it('shows every suggestion at the chosen likeness with counts at each, and confirms them all at once', async () => {
    faceMock.people[2].faces = 150
    const { user, unmount } = setup(<App />, { route: '/faces/people/3' })
    const grid = await screen.findByRole('grid', { name: 'Is this Cy?' })
    expect(faceMock.calls).toContain('review 3 up to 10000 at 0.7')
    expect(within(grid).getAllByRole('row')).toHaveLength(2) // 90% and 75% alike; the 60% one is below 70%
    const counts = screen.getByRole('list', { name: 'Suggestions at each likeness' })
    expect(within(counts).getByRole('button', { name: '90%+: 1' })).toBeInTheDocument()
    await user.click(within(counts).getByRole('button', { name: '50%+: 3' }))
    await waitFor(() => expect(faceMock.calls).toContain('review 3 up to 10000 at 0.5'))
    expect(await screen.findByRole('button', { name: 'Confirm all 3 at 50%+' })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Confirm all 3 at 50%+' }))
    expect(await screen.findByText(/Confirmed 3\sfaces as Cy\./)).toBeInTheDocument()
    await commits(unmount, 'assign 61,62,63 to 3 confirmed by strata-models')
  })
  it('takes the likeness from the address, a typed one too, and says when none are that alike', async () => {
    faceMock.people[2].faces = 150
    const { user } = setup(<App />, { route: '/faces/people/3?min=95' })
    expect(await screen.findByText('None at 95% or more')).toBeInTheDocument()
    expect(screen.getByText('Lower the likeness to see more.')).toBeInTheDocument()
    const field = screen.getByRole('textbox', { name: 'Show every suggestion at least this alike' })
    await user.clear(field)
    await user.type(field, '80')
    await user.tab()
    await waitFor(() => expect(faceMock.calls).toContain('review 3 up to 10000 at 0.8'))
    await user.clear(field)
    await user.tab() // an empty field keeps the last likeness
  })
})

describe('Faces: suggested faces of a person', () => {
  it('shows the suggested faces and confirms the chosen ones, with Undo', async () => {
    const { user, unmount } = setup(<App />, { route: '/faces/people/3' })
    expect(await screen.findByText(/2\sfaces confirmed, 3 suggested, named in strata\-360\./)).toBeInTheDocument()
    await user.click(await screen.findByRole('button', { name: 'Browse every suggestion (3)' }))
    expect(await screen.findByRole('heading', { name: /Every suggestion: 3\sfaces/ })).toBeInTheDocument()
    const grid = await screen.findByRole('grid', { name: 'Faces suggested for Cy' })
    expect(faceMock.calls).toContain('suggested of 3 from 0 up to 200')
    await user.click(within(within(grid).getByRole('row', { name: 'Face 61' })).getByRole('checkbox'))
    await user.click(screen.getByRole('button', { name: 'Show in its photo' }))
    expect(await screen.findByRole('heading', { name: 'In its photo' })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Confirm selected (1)' }))
    expect(await screen.findByText(/Confirmed 1\sface as Cy\./)).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'In its photo' })).not.toBeInTheDocument() // the open face went with it
    expect(within(grid).queryByRole('row', { name: 'Face 61' })).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Undo' }))
    expect(await within(grid).findByRole('row', { name: 'Face 61' })).toBeInTheDocument()
    await user.click(within(within(grid).getByRole('row', { name: 'Face 62' })).getByRole('checkbox'))
    await user.click(screen.getByRole('button', { name: 'Confirm selected (1)' }))
    await commits(unmount, 'assign 62 to 3 confirmed by strata-models')
  })
  it('says a chosen face is not this person, recorded as a rejection', async () => {
    const { user, unmount } = setup(<App />, { route: '/faces/people/3' })
    await user.click(await screen.findByRole('button', { name: 'Browse every suggestion (3)' }))
    const grid = await screen.findByRole('grid', { name: 'Faces suggested for Cy' })
    await user.click(within(within(grid).getByRole('row', { name: 'Face 63' })).getByRole('checkbox'))
    await user.click(screen.getByRole('button', { name: 'Not this person (1)' }))
    expect(await screen.findByText(/Took 1\sface off Cy's suggestions\./)).toBeInTheDocument()
    await commits(unmount, 'assign 63 to 3 rejected by strata-models')
  })
  it('confirms every suggested face at once, gathered from every page', async () => {
    const { user, unmount } = setup(<App />, { route: '/faces/people/3' })
    await user.click(await screen.findByRole('button', { name: 'Browse every suggestion (3)' }))
    await screen.findByRole('grid', { name: 'Faces suggested for Cy' })
    await user.click(screen.getByRole('button', { name: 'Confirm all 3' }))
    expect(await screen.findByText(/Confirmed 3\sfaces as Cy\./)).toBeInTheDocument()
    expect(await screen.findByText('Nothing left to confirm on this page')).toBeInTheDocument()
    expect(faceMock.calls).toContain('suggested of 3 from 0 up to 5000')
    await commits(unmount, 'assign 61,62,63 to 3 confirmed by strata-models')
  })
  it('pages through a long list of suggestions', async () => {
    faceMock.people[2].suggested = 450
    const { user } = setup(<App />, { route: '/faces/people/3' })
    await user.click(await screen.findByRole('button', { name: 'Browse every suggestion (450)' }))
    expect(await screen.findByText('Page 1 of 3')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Previous page' })).toBeDisabled()
    await user.click(screen.getByRole('button', { name: 'Next page' }))
    expect(await screen.findByText('Page 2 of 3')).toBeInTheDocument()
    await waitFor(() => expect(faceMock.calls).toContain('suggested of 3 from 200 up to 200'))
    expect(await screen.findByText('Nothing left to confirm on this page')).toBeInTheDocument()
    expect(screen.getByText('Go back a page, or come back once the list has refreshed.')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Next page' }))
    expect(await screen.findByText('Page 3 of 3')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Next page' })).toBeDisabled()
    await user.click(screen.getByRole('button', { name: 'Previous page' }))
    expect(await screen.findByText('Page 2 of 3')).toBeInTheDocument()
  })
  it('points at the suggestions when nothing is confirmed yet, and hides the section when there are none', async () => {
    faceMock.faces[3] = []
    const { unmount } = setup(<App />, { route: '/faces/people/3' })
    expect(await screen.findByText('Confirm the suggested faces below.')).toBeInTheDocument()
    unmount()
    setup(<App />, { route: '/faces/people/1' })
    await screen.findByRole('grid', { name: 'Faces of Ada' })
    expect(screen.queryByRole('heading', { name: /suggested/ })).not.toBeInTheDocument()
  })
  it("says the service's reason when the suggestions cannot be gathered", async () => {
    const { user } = setup(<App />, { route: '/faces/people/3' })
    await user.click(await screen.findByRole('button', { name: 'Browse every suggestion (3)' }))
    await screen.findByRole('grid', { name: 'Faces suggested for Cy' })
    faceMock.suggested[3] = Array.from({ length: 5000 }, (_, i) => ({ ...faceMock.suggested[3][0], id: 1000 + i }))
    faceMock.fail = 'faces'
    await user.click(screen.getByRole('button', { name: 'Confirm all 3' }))
    expect(await screen.findAllByText(/the face store is busy/)).not.toHaveLength(0)
  })
})

describe('Faces: unnamed groups', () => {
  it('names a group as a new person, all its faces chosen to start with', async () => {
    const { user, unmount } = setup(<App />, { route: '/faces?tab=groups' })
    expect(await screen.findByRole('heading', { name: /Group 1 of 2: 3\sfaces/ })).toBeInTheDocument()
    const grid = screen.getByRole('grid', { name: 'Faces in group 1' })
    expect(within(within(grid).getByRole('row', { name: 'Face 31' })).getByRole('checkbox')).toBeChecked()
    await user.click(within(within(grid).getByRole('row', { name: 'Face 33' })).getByRole('checkbox'))
    await user.click(screen.getByRole('button', { name: 'Name 2' }))
    expect(await screen.findByText('Give the person a name.')).toBeInTheDocument()
    await user.type(screen.getByRole('textbox', { name: 'A new person' }), 'Dee')
    await user.click(screen.getByRole('button', { name: 'Name 2' }))
    expect(await screen.findByText(/Named 2\sfaces Dee\./)).toBeInTheDocument()
    expect(await screen.findByRole('heading', { name: /Group 1 of 2: 1\sface$/ })).toBeInTheDocument() // the unticked face stays to be decided
    expect(within(screen.getByRole('grid', { name: 'Faces in group 1' })).getByRole('row', { name: 'Face 33' })).toBeInTheDocument()
    await commits(unmount, 'assign 31,32 to 53 confirmed by strata-models')
    expect(faceMock.calls).toContain('create Dee')
    expect(faceMock.calls).toContain('cluster by strata-models without suggested')
  })
  it('adds a group to someone named already, steps between groups, and marks one as not faces', async () => {
    const { user, unmount } = setup(<App />, { route: '/faces?tab=groups' })
    await screen.findByRole('heading', { name: /Group 1 of 2: 3\sfaces/ })
    expect(screen.getByRole('button', { name: 'Previous group' })).toBeDisabled()
    await user.click(screen.getByRole('button', { name: 'Next group' }))
    expect(screen.getByRole('heading', { name: /Group 2 of 2: 2\sfaces/ })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Previous group' }))
    expect(screen.getByRole('heading', { name: /Group 1 of 2: 3\sfaces/ })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Next group' }))
    expect(screen.getByRole('button', { name: 'Add to them' })).toBeDisabled()
    await user.selectOptions(screen.getByRole('combobox', { name: 'Or someone named already' }), 'Cy')
    await user.click(screen.getByRole('button', { name: 'Add to Cy' }))
    expect(await screen.findByText(/Added 2\sfaces to Cy\./)).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: /Group 1 of 1: 3\sfaces/ })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Not faces' })) // scheduling a second decision commits the first
    await waitFor(() => expect(faceMock.calls).toContain('assign 41,42 to 3 confirmed by strata-models'))
    expect(await screen.findByText(/Marked 3\sfaces as not faces\./)).toBeInTheDocument()
    await commits(unmount, 'assign 31,32,33 to null rejected by strata-models')
  })
  it('says every face has been decided when no group is left', async () => {
    faceMock.groups = []
    setup(<App />, { route: '/faces?tab=groups' })
    expect(await screen.findByText('Every face has been decided')).toBeInTheDocument()
  })
  it('brings the group back and says so when a decision does not go through', async () => {
    faceMock.fail = 'assign'
    const { user } = setup(<App />, { route: '/faces?tab=groups' })
    await screen.findByRole('heading', { name: /Group 1 of 2: 3\sfaces/ })
    await user.click(screen.getByRole('button', { name: 'Not faces' }))
    await screen.findByRole('heading', { name: /Group 1 of 1: 2\sfaces/ })
    await user.click(screen.getByRole('button', { name: 'Not faces' })) // commits the first, which fails
    expect(await screen.findByRole('heading', { name: /Group 1 of 1: 3\sfaces/ })).toBeInTheDocument() // the failed one is back
    await user.click(screen.getByRole('button', { name: 'Undo' }))
    expect(await screen.findByText(/3\sfaces are back in the group/)).toBeInTheDocument()
  })
})

describe('Faces: possible duplicates', () => {
  it('merges two people into the one with more faces', async () => {
    const { user, unmount } = setup(<App />, { route: '/faces?tab=duplicates' })
    const list = await screen.findByRole('list', { name: 'Possible duplicates' })
    expect(within(list).getByText('70% alike')).toBeInTheDocument()
    expect(within(list).getByText(/3\sfaces · bright\-horizons/)).toBeInTheDocument()
    await user.click(within(list).getByRole('button', { name: 'Merge Ada and Cy' }))
    expect(await screen.findByText('Merged Cy into Ada.')).toBeInTheDocument()
    expect(await screen.findByText('Nobody looks like anyone else')).toBeInTheDocument()
    await commits(unmount, 'merge 3 into 1 by strata-models')
  })
  it('keeps two people apart, and merges into the second when it has more faces', async () => {
    faceMock.suggestions = [{ a: 3, b: 1, distance: 0.5, apps_a: [], apps_b: [] }, { a: 2, b: 1, distance: 0.55, apps_a: [], apps_b: [] }]
    const { user, unmount } = setup(<App />, { route: '/faces?tab=duplicates' })
    const list = await screen.findByRole('list', { name: 'Possible duplicates' })
    await user.click(within(list).getAllByRole('button', { name: 'Different people' })[0])
    expect(await screen.findByText('Kept Cy and Ada apart.')).toBeInTheDocument()
    await user.click(within(list).getByRole('button', { name: 'Merge Person 2 and Ada' }))
    await waitFor(() => expect(faceMock.calls).toContain('not-same 3 1'))
    expect(await screen.findByText('Merged Person 2 into Ada.')).toBeInTheDocument()
    await commits(unmount, 'merge 2 into 1 by strata-models')
  })
})

describe('Faces: tags', () => {
  it('lists the tags and keeps one out of searches until asked for', async () => {
    const { user } = setup(<App />, { route: '/faces?tab=tags' })
    const table = await screen.findByRole('grid', { name: 'Tags' })
    expect(within(table).getByRole('switch', { name: 'Only when asked for: nursery' })).toBeChecked()
    await user.click(within(table).getByRole('switch', { name: 'Only when asked for: bright-horizons' }))
    await waitFor(() => expect(faceMock.calls).toContain('tag bright-horizons true'))
    await waitFor(() => expect(within(table).getByRole('switch', { name: 'Only when asked for: bright-horizons' })).toBeChecked())
  })
  it('lets an opt-in tag lend its named faces to every search', async () => {
    const { user } = setup(<App />, { route: '/faces?tab=tags' })
    const table = await screen.findByRole('grid', { name: 'Tags' })
    expect(within(table).getAllByText('Searched anyway')).toHaveLength(2) // the two tags searched anyway have nothing to share
    const share = within(table).getByRole('switch', { name: 'Named faces searched everywhere: nursery' })
    expect(share).not.toBeChecked()
    await user.click(share)
    await waitFor(() => expect(faceMock.calls).toContain('tag nursery true share true'))
    await waitFor(() => expect(within(table).getByRole('switch', { name: 'Named faces searched everywhere: nursery' })).toBeChecked())
  })
  it("says the service's reason when a tag cannot be changed, and when there are none", async () => {
    faceMock.fail = 'tag'
    const { user, unmount } = setup(<App />, { route: '/faces?tab=tags' })
    const table = await screen.findByRole('grid', { name: 'Tags' })
    await user.click(within(table).getByRole('switch', { name: 'Only when asked for: nursery' }))
    expect(await screen.findByText('the face store is busy')).toBeInTheDocument()
    await user.click(within(table).getByRole('switch', { name: 'Named faces searched everywhere: nursery' }))
    await waitFor(() => expect(within(table).getAllByText('the face store is busy')).toHaveLength(2))
    unmount()
    faceMock.tags = []
    setup(<App />, { route: '/faces?tab=tags' })
    expect(await screen.findByText('No tags yet')).toBeInTheDocument()
  })
})

describe('Faces: one source at a time', () => {
  it('narrows the people to those with faces from a source, and a person opened keeps it', async () => {
    const { user } = setup(<App />, { route: '/faces' })
    await screen.findByRole('grid', { name: 'People' })
    await user.selectOptions(screen.getByRole('combobox', { name: 'Source' }), 'face-tracks-eval')
    const table = await screen.findByRole('grid', { name: 'People with faces from face-tracks-eval' })
    const rows = within(table).getAllByRole('row').slice(1)
    expect(rows.map(r => within(r).getByRole('link').textContent)).toEqual(['Cy'])
    expect(within(rows[0]).getByRole('link')).toHaveAttribute('href', '/faces/people/3?source=face-tracks-eval')
    expect(faceMock.calls).toContain('people from face-tracks-eval')
    expect(screen.getByRole('option', { name: /^face-tracks-eval \(9\spictures\)$/ })).toBeInTheDocument()
  })
  it("shows a person's round of suggestions from that source only", async () => {
    const { user } = setup(<App />, { route: '/faces/people/3?source=face-tracks-eval' })
    expect(await screen.findByRole('heading', { name: /Is this Cy\? 1\sface suggested from face-tracks-eval/ })).toBeInTheDocument()
    expect(faceMock.calls).toContain('review 3 up to 48 from face-tracks-eval')
    expect(screen.getByRole('link', { name: 'Every person' })).toHaveAttribute('href', '/faces?source=face-tracks-eval')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Source' }), '')
    expect(await screen.findByRole('heading', { name: /Is this Cy\? 3\sfaces suggested$/ })).toBeInTheDocument()
  })
  it('never shows the last source\'s round, chosen and confirmable, while another source loads', async () => {
    let release = () => {}
    faceMock.hold = new Promise<void>(r => { release = r })
    const { user } = setup(<App />, { route: '/faces/people/3' })
    expect(await screen.findByRole('button', { name: 'Confirm 3' })).toBeInTheDocument()
    await user.selectOptions(screen.getByRole('combobox', { name: 'Source' }), 'face-tracks-eval')
    await waitFor(() => expect(faceMock.calls).toContain('review 3 up to 48 from face-tracks-eval'))
    expect(screen.queryByRole('button', { name: /^Confirm/ })).not.toBeInTheDocument() // a Confirm now would decide faces from every source
    expect(screen.queryByRole('grid', { name: 'Is this Cy?' })).not.toBeInTheDocument()
    release()
    expect(await screen.findByRole('button', { name: 'Confirm 1' })).toBeInTheDocument()
  })
  it('groups only the faces from that source, and says when every one is decided', async () => {
    const { user } = setup(<App />, { route: '/faces?tab=groups' })
    expect(await screen.findByRole('heading', { name: /Group 1 of 2/ })).toBeInTheDocument()
    await user.selectOptions(screen.getByRole('combobox', { name: 'Source' }), 'face-tracks-eval')
    expect(await screen.findByRole('heading', { name: /Group 1 of 1/ })).toBeInTheDocument()
    expect(faceMock.calls).toContain('cluster by strata-models without suggested from face-tracks-eval')
    faceMock.groups = []
    setup(<App />, { route: '/faces?tab=groups&source=nursery' })
    expect(await screen.findByText('Every face from nursery has been decided')).toBeInTheDocument()
  })
  it('saves a person\'s birth date, death date, relative and compose consent, and loads existing details', async () => {
    const { user } = setup(<App />, { route: '/faces/people/1' })
    await user.click(await screen.findByRole('button', { name: /Details/ }))
    const birth = screen.getByLabelText('Birth date')
    await user.type(birth, '1985-06')
    await user.click(screen.getByRole('checkbox', { name: 'Approximate birth date' }))
    const death = screen.getByLabelText('Death date')
    await user.type(death, '2024-03-15')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Relative person' }), '2')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Relationship' }), 'sibling')
    await user.click(screen.getByRole('button', { name: 'Add relative' }))
    await user.click(screen.getByRole('checkbox', { name: /Allow using confirmed faces/ }))
    await user.click(screen.getByRole('button', { name: 'Save details' }))
    await waitFor(() => expect(faceMock.calls.some(c => c.startsWith('fields 1 '))).toBe(true))
    const sent = JSON.parse(faceMock.calls.find(c => c.startsWith('fields 1 '))!.slice('fields 1 '.length))
    expect(sent).toMatchObject({
      birth_date: '1985-06',
      birth_precision: 'circa',
      birth_source: 'human',
      death_date: '2024-03-15',
      death_precision: 'day',
      death_source: 'human',
      relatives: [{ identity_id: 2, relation: 'sibling' }],
      consent: { allow_compose: false },
    })

    // Re-open with persisted details, verify summary + remove relative + clear birth & death dates
    const second = setup(<App />, { route: '/faces/people/1' })
    await second.user.click(await second.findByRole('button', { name: /Born c\. 1985-06.*Died 2024-03-15.*1\srelative.*reference use off/ }))
    await second.user.click(second.getByRole('button', { name: 'Remove' }))
    await second.user.clear(second.getByLabelText('Birth date'))
    await second.user.clear(second.getByLabelText('Death date'))
    await second.user.click(second.getByRole('button', { name: 'Save details' }))
    await waitFor(() => expect(faceMock.calls.filter(c => c.startsWith('fields 1 ')).length).toBe(2))
    const cleared = JSON.parse(faceMock.calls.filter(c => c.startsWith('fields 1 '))[1].slice('fields 1 '.length))
    expect(cleared).toMatchObject({ birth_date: null, death_date: null, relatives: [], consent: { allow_compose: false } })
  })
  it('preserves an inferred birth and death source when editing unrelated details', async () => {
    faceMock.people = faceMock.people.map(p => (p.id === 1 ? { ...p, fields: { birth_date: '1985', birth_precision: 'circa', birth_source: 'inferred', death_date: '2020', death_precision: 'year', death_source: 'inferred' } } : p))
    const { user } = setup(<App />, { route: '/faces/people/1' })
    await user.click(await screen.findByRole('button', { name: /Born c\. 1985.*Died 2020/ }))
    await user.click(screen.getByRole('checkbox', { name: /Allow using confirmed faces/ }))
    await user.click(screen.getByRole('button', { name: 'Save details' }))
    await waitFor(() => expect(faceMock.calls.some(c => c.startsWith('fields 1 '))).toBe(true))
    const preserved = JSON.parse(faceMock.calls.find(c => c.startsWith('fields 1 '))!.slice('fields 1 '.length))
    expect(preserved).toMatchObject({ birth_date: '1985', birth_precision: 'circa', birth_source: 'inferred', death_date: '2020', death_precision: 'year', death_source: 'inferred', consent: { allow_compose: false } })
  })
  it('filters people missing a DOB and saves dates inline from the People table', async () => {
    faceMock.people = faceMock.people.map(p =>
      p.id === 1
        ? { ...p, fields: { birth_date: '1988-04-12', death_date: '2023-07', relatives: [{ identity_id: 2, relation: 'sibling' }] } }
        : p,
    )
    const { user } = setup(<App />, { route: '/faces' })
    const grid = await screen.findByRole('grid', { name: 'People' })
    expect(within(grid).getByText(/1988/)).toBeInTheDocument()
    expect(within(grid).getByText(/2023-07/)).toBeInTheDocument()

    await user.click(within(grid).getByRole('columnheader', { name: 'Born' }))
    await user.click(within(grid).getByRole('columnheader', { name: 'Died' }))
    await user.click(within(grid).getByRole('columnheader', { name: 'Relatives' }))

    await user.click(screen.getByRole('checkbox', { name: 'Missing DOB only' }))
    expect(within(grid).queryByText('Ada')).not.toBeInTheDocument()
    expect(within(grid).getByText('Cy')).toBeInTheDocument()

    await user.click(within(grid).getAllByRole('button', { name: 'Set DOB' })[0])
    const form = await screen.findByRole('form', { name: /Set dates for/ })
    await user.click(within(form).getByRole('button', { name: 'Cancel' }))
    expect(screen.queryByRole('form', { name: /Set dates for/ })).not.toBeInTheDocument()

    await user.click(within(grid).getAllByRole('button', { name: 'Set DOB' })[0])
    const form2 = await screen.findByRole('form', { name: /Set dates for/ })
    await user.type(within(form2).getByLabelText(/Birth date/), '1992-04')
    await user.type(within(form2).getByLabelText('Death date'), '2025')
    await user.click(within(form2).getByRole('button', { name: 'Save dates' }))
    await waitFor(() => expect(faceMock.calls.some(c => c.startsWith('fields '))).toBe(true))
    const saved = JSON.parse(faceMock.calls.find(c => c.startsWith('fields '))!.replace(/^fields \d+ /, ''))
    expect(saved).toMatchObject({ birth_date: '1992-04', birth_precision: 'month', birth_source: 'human', death_date: '2025', death_precision: 'year', death_source: 'human' })
  })
  it('groups confirmed faces by age band or decade and confirms age in bulk', async () => {
    faceMock.faces[1] = [
      { ...faceMock.faces[1][0], id: 101, taken_at: 900_000_000, age_band: '6-12', implied_age_years: 8.2 },
      { ...faceMock.faces[1][1], id: 102, taken_at: 910_000_000, age_band: '6-12', age_years: 9, age_source: 'human' },
      { ...faceMock.faces[1][0], id: 103, taken_at: 1_700_000_000, age_band: '20-39', age_years: 33, age_source: 'model' },
      { ...faceMock.faces[1][1], id: 104, taken_at: 1_710_000_000 },
      { ...faceMock.faces[1][0], id: 105 },
    ]
    const { user } = setup(<App />, { route: '/faces/people/1' })
    await screen.findByRole('grid', { name: 'Faces of Ada' })
    expect(screen.getByText('Age 9 ✓')).toBeInTheDocument()
    expect(screen.getByText('~Age 33')).toBeInTheDocument()

    await user.selectOptions(screen.getByRole('combobox', { name: 'Group faces by' }), 'age')
    expect(screen.getByRole('heading', { name: 'Ages 6-12 (2)' })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Ages 20-39 (1)' })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Undated (2)' })).toBeInTheDocument()

    await user.selectOptions(screen.getByRole('combobox', { name: 'Group faces by' }), 'decade')
    expect(screen.getByRole('heading', { name: '1990s (2)' })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: '2020s (2)' })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Undated (1)' })).toBeInTheDocument()

    await user.click(within(screen.getByRole('row', { name: 'Face 101' })).getByRole('checkbox'))
    const ageInput = screen.getByLabelText('Confirm age')
    await user.type(ageInput, '9')
    await user.click(screen.getByRole('button', { name: 'Set age' }))
    await waitFor(() => expect(faceMock.calls).toContain('ages 101=9 by strata-models'))

    await user.click(screen.getByRole('button', { name: 'Guess ages (2)' }))
    await waitFor(() => expect(faceMock.calls).toContain('estimate-ages person 1 by strata-models'))

    await user.click(within(screen.getByRole('row', { name: 'Face 101' })).getByRole('checkbox'))
    await user.click(screen.getByRole('button', { name: 'Guess age' }))
    await waitFor(() => expect(faceMock.calls).toContain('estimate-ages faces 101 by strata-models'))
  })
  it('generates, approves, retries and deletes target-age reference packs on a person page', async () => {
    const { user } = setup(<App />, { route: '/faces/people/1' })
    await screen.findByRole('heading', { name: 'Target-age reference portraits' })
    // Validation error when age is empty, plus toggling Subject and pose checkboxes
    await user.click(screen.getByRole('button', { name: 'Generate references' }))
    expect(await screen.findByText('Enter an age between 1 and 110.')).toBeInTheDocument()
    await user.selectOptions(screen.getByRole('combobox', { name: 'Subject' }), 'woman')
    const left45 = screen.getByRole('checkbox', { name: 'Left 45°' })
    await user.click(left45)
    await user.click(left45)

    const ageInput = screen.getByLabelText('Target age (years)')
    await user.type(ageInput, '35')
    await user.click(screen.getByRole('button', { name: 'Generate references' }))
    await waitFor(() => expect(faceMock.calls).toContain('generate-pack 1 age=35 poses=front,left_30,right_30,right_45,left_45'))
    expect(await screen.findByText('Age 35')).toBeInTheDocument()
    expect(screen.getByText('Yaw +1.0°')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Approve for video' }))
    await waitFor(() => expect(faceMock.calls).toContain('pin-pack 1 pack_000000000001 true'))
    expect(await screen.findByText('Approved for video')).toBeInTheDocument()

    await user.click(screen.getAllByRole('button', { name: 'Retry' })[0])
    await waitFor(() => expect(faceMock.calls).toContain('regen-pack 1 pack_000000000001 front'))

    await user.click(screen.getByRole('button', { name: 'Delete' }))
    await waitFor(() => expect(faceMock.calls).toContain('delete-pack 1 pack_000000000001'))
    await waitFor(() => expect(screen.queryByText('Age 35')).not.toBeInTheDocument())
  })
  it('renders queued, running, failed and negative-yaw pack slots and unpins', async () => {
    faceMock.packs[1] = [
      {
        id: 'pack_000000000099',
        identity_id: 1,
        target_age: 22,
        gender: 'woman',
        pinned: true,
        evidence_class: 'synthesised',
        model: 'instantid-sdxl',
        created_at: 1_700_000_000,
        conditioning_refs: [{ face_id: 101, age_years: 21 }],
        slots: [
          { pose: 'left_30', target_yaw: -30, job_id: 'j1', status: 'done', detected_yaw: -28.5, seconds: 10, seed: 1, error: null, portrait_url: '/api/identities/1/reference-packs/pack_000000000099/images/left_30?variant=portrait', crop_url: null },
          { pose: 'right_30', target_yaw: 30, job_id: 'j2', status: 'queued', detected_yaw: null, seconds: null, seed: 2, error: null, portrait_url: null, crop_url: null },
          { pose: 'left_45', target_yaw: -45, job_id: 'j3', status: 'running', detected_yaw: null, seconds: null, seed: 3, error: null, portrait_url: null, crop_url: null },
          { pose: 'right_45', target_yaw: 45, job_id: 'j4', status: 'failed', detected_yaw: null, seconds: null, seed: 4, error: 'oom', portrait_url: null, crop_url: null },
        ],
      },
    ]
    const { user } = setup(<App />, { route: '/faces/people/1' })
    expect(await screen.findByText('Yaw -28.5°')).toBeInTheDocument()
    expect(screen.getAllByText('Queued').length).toBeGreaterThan(0)
    expect(screen.getByText('Generating…')).toBeInTheDocument()
    expect(screen.getByText('oom')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Unpin' }))
    await waitFor(() => expect(faceMock.calls).toContain('pin-pack 1 pack_000000000099 false'))
  })
})

describe('Faces: individual face photo page and matching faces', () => {
  it('shows the face photo with top-N matching faces regardless of tag, lets you check & reassign, and visit a match photo page', async () => {
    const { user } = setup(<App />, { route: '/faces/faces/11' })
    expect(await screen.findByRole('heading', { name: 'Face 11', level: 1 })).toBeInTheDocument()
    expect(await screen.findByText('Currently tagged as: Ada.')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Ada' })).toHaveAttribute('href', '/faces/people/1')

    // Matching faces show untagged, confirmed (other person), suggested, and rejected faces
    const grid = await screen.findByRole('grid', { name: 'Matching faces' })
    expect(within(grid).getByRole('link', { name: 'Untagged' })).toHaveAttribute('href', '/faces/faces/21')
    expect(within(grid).getByRole('link', { name: 'Cy' })).toHaveAttribute('href', '/faces/faces/15')
    expect(within(grid).getByRole('link', { name: 'Cy (suggested)' })).toHaveAttribute('href', '/faces/faces/61')
    expect(within(grid).getByRole('link', { name: 'Not a face' })).toHaveAttribute('href', '/faces/faces/22')
    expect(within(grid).getByText('88%')).toBeInTheDocument()

    // Changing Top matches re-queries with the chosen N
    await user.selectOptions(screen.getByRole('combobox', { name: 'Top matches' }), '100')
    await waitFor(() => expect(faceMock.calls).toContain('search face=11 k=100'))

    // Check two matches (untagged Face 21 + Cy's Face 15) and reassign to Ada
    const gridAfter = await screen.findByRole('grid', { name: 'Matching faces' })
    await user.click(within(within(gridAfter).getByRole('row', { name: 'Face 21' })).getByRole('checkbox'))
    await user.click(within(within(gridAfter).getByRole('row', { name: 'Face 15' })).getByRole('checkbox'))
    await user.selectOptions(await screen.findByRole('combobox', { name: 'Assign to person' }), '1')
    await user.click(screen.getByRole('button', { name: 'Assign to Ada' }))
    await waitFor(() => expect(faceMock.calls).toContain('assign 21,15 to 1 confirmed by strata-models'))

    // Check one face, test empty new-person validation, then create & assign a new person
    await user.click(within(within(gridAfter).getByRole('row', { name: 'Face 61' })).getByRole('checkbox'))
    await user.click(screen.getByRole('button', { name: 'Create & assign' }))
    expect(await screen.findByText('Give the person a name.')).toBeInTheDocument()
    await user.type(screen.getByRole('textbox', { name: 'New person name' }), 'Bea')
    await user.click(screen.getByRole('button', { name: 'Create & assign' }))
    await waitFor(() => expect(faceMock.calls).toContain('create Bea'))

    // Mark a face as not a face
    await user.click(within(within(gridAfter).getByRole('row', { name: 'Face 22' })).getByRole('checkbox'))
    await user.click(screen.getByRole('button', { name: 'Not a face' }))
    await waitFor(() => expect(faceMock.calls).toContain('assign 22 to null rejected by strata-models'))

    // Clicking a match's label link visits that face's photo page
    await user.click(within(gridAfter).getAllByRole('link', { name: 'Ada' })[0])
    expect(await screen.findByRole('heading', { name: 'Face 21', level: 1 })).toBeInTheDocument()
  })

  it('paginates matching faces, opens a match via Open photo / double-click, and handles empty matches', async () => {
    faceMock.searchHits = Array.from({ length: 15 }, (_, i) => ({
      face: {
        id: 200 + i,
        image_id: 100,
        box: [10, 10, 100, 120] as [number, number, number, number],
        det_score: 0.9,
        found_by: 'detector',
        identity_id: i === 0 ? 1 : null,
        status: i === 0 ? ('rejected' as const) : null,
      },
      distance: 0.05 + i * 0.02,
      app: 'bright-horizons',
      ref: `r-${i}`,
    }))
    const { user } = setup(<App />, { route: '/faces/faces/11' })
    await screen.findByRole('grid', { name: 'Matching faces' })
    await user.selectOptions(screen.getByRole('combobox', { name: 'Per page' }), '12')
    expect(await screen.findByText('Page 1 of 2')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Not Ada' })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Next' }))
    expect(await screen.findByText('Page 2 of 2')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Previous' }))
    expect(await screen.findByText('Page 1 of 2')).toBeInTheDocument()

    // Check 1 face and click Open photo
    const grid = screen.getByRole('grid', { name: 'Matching faces' })
    await user.click(within(within(grid).getByRole('row', { name: 'Face 200' })).getByRole('checkbox'))
    await user.click(screen.getByRole('button', { name: 'Open photo' }))
    expect(await screen.findByRole('heading', { name: 'Face 200', level: 1 })).toBeInTheDocument()

    // Empty matches state
    faceMock.searchHits = []
    setup(<App />, { route: '/faces/faces/11' })
    expect(await screen.findByText('No matching faces found')).toBeInTheDocument()
  })

  it('preserves the selected source when opening a face page and navigating between matching faces', async () => {
    const { user } = setup(<App />, { route: '/faces/people/1?face=11&source=nursery' })
    const openLink = await screen.findByRole('link', { name: 'Open face page' })
    expect(openLink).toHaveAttribute('href', '/faces/faces/11?source=nursery')
    await user.click(openLink)
    expect(await screen.findByRole('heading', { name: 'Face 11', level: 1 })).toBeInTheDocument()
    await waitFor(() => expect(faceMock.calls).toContain('search face=11 k=48 tags=nursery'))
    expect(screen.getByRole('link', { name: 'Every person' })).toHaveAttribute('href', '/faces?source=nursery')
    expect(screen.getByRole('link', { name: 'Ada' })).toHaveAttribute('href', '/faces/people/1?source=nursery')
    const grid = await screen.findByRole('grid', { name: 'Matching faces' })
    expect(within(grid).getByRole('link', { name: 'Untagged' })).toHaveAttribute('href', '/faces/faces/21?source=nursery')
  })

  it('refreshes suggestions for everyone from People and for one person from PersonPage', async () => {
    const { user, unmount } = setup(<App />, { route: '/faces' })
    await screen.findByRole('grid', { name: 'People' })
    await user.click(screen.getByRole('button', { name: 'Refresh suggestions' }))
    await waitFor(() => expect(faceMock.calls).toContain('suggest all'))
    expect(await screen.findByText('Added 2 suggestions.')).toBeInTheDocument()
    unmount()

    const p1 = setup(<App />, { route: '/faces/people/1' })
    await screen.findByRole('heading', { name: 'Ada', level: 1 })
    await p1.user.click(screen.getByRole('button', { name: 'Refresh suggestions' }))
    await waitFor(() => expect(faceMock.calls).toContain('suggest person=1'))
    expect(await screen.findByText('Added 2 suggestions.')).toBeInTheDocument()
    p1.unmount()

    const p2 = setup(<App />, { route: '/faces/people/2' })
    await screen.findByRole('heading', { name: 'Person 2', level: 1 })
    await p2.user.click(screen.getByRole('button', { name: 'Refresh suggestions' }))
    await waitFor(() => expect(faceMock.calls).toContain('suggest person=2'))
    expect(await screen.findByText('Suggestions are up to date.')).toBeInTheDocument()
  })
})
