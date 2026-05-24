import { AppShell, Title, Group, Tabs } from '@mantine/core';
import { useState, useEffect } from 'react';
import Dashboard from './components/Dashboard';
import Backtest from './components/Backtest';

export default function App() {
  const [userId, setUserId] = useState<number | null>(null);
  const [tab, setTab] = useState<string | null>('live');

  useEffect(() => {
    fetch('http://localhost:8000/users/', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username: 'trader_1' }),
    })
      .then(res => res.json())
      .then(data => setUserId(data.id));
  }, []);

  return (
    <AppShell header={{ height: 60 }} padding="md">
      <AppShell.Header>
        <Group h="100%" px="md" justify="space-between">
          <Group>
            <Title order={3}>SMC Dashboard</Title>
          </Group>
          <Tabs value={tab} onChange={setTab} variant="pills">
            <Tabs.List>
              <Tabs.Tab value="live">Live</Tabs.Tab>
              <Tabs.Tab value="backtest">Backtest</Tabs.Tab>
            </Tabs.List>
          </Tabs>
        </Group>
      </AppShell.Header>

      <AppShell.Main>
        {userId && tab === 'live' && <Dashboard userId={userId} />}
        {tab === 'backtest' && <Backtest />}
      </AppShell.Main>
    </AppShell>
  );
}
