import { createContext, useContext } from 'react'
import { Switch } from '@mantine/core'
import { useLocalStorage } from '@mantine/hooks'

const Settings = createContext(true)

const useChosen = () => useLocalStorage({ key: 'chart-settings', defaultValue: false, getInitialValueInEffect: false })

export const useChartSettings = () => useContext(Settings)

export function FollowSwitch({ children }) {
  const [shown] = useChosen()
  return <Settings.Provider value={shown}>{children}</Settings.Provider>
}

export function SettingsSwitch() {
  const [shown, setShown] = useChosen()
  return <Switch size="xs" ml="auto" label="Chart settings" checked={shown} onChange={(e) => setShown(e.currentTarget.checked)} />
}
