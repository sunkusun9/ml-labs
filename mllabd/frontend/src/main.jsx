import { createTheme, MantineProvider } from '@mantine/core'
import { createRoot } from 'react-dom/client'
import '@mantine/core/styles.css'
import 'pretendard/dist/web/variable/pretendardvariable-dynamic-subset.css'
import App from './App.jsx'
import './style.css'

const font = '"Pretendard Variable", Pretendard, system-ui, sans-serif'
const theme = createTheme({
  primaryColor: 'blue',
  fontFamily: font,
  headings: { fontFamily: font },
  defaultRadius: 'sm',
})

createRoot(document.getElementById('root')).render(
  <MantineProvider theme={theme} defaultColorScheme="auto"><App /></MantineProvider>,
)
