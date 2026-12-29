import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { HashRouter } from 'react-router'
import { StrataQueryProvider, ThemeProvider, startClientLog } from 'strata-react'
import './index.css'
import App from './App'

// Browser errors and slow or failed requests go to the site's one collector.
startClientLog({ app: 'models' })

createRoot(document.getElementById('root')!).render(
  <StrictMode><ThemeProvider><StrataQueryProvider><HashRouter><App /></HashRouter></StrataQueryProvider></ThemeProvider></StrictMode>,
)
