import {
  Card,
  Grid,
  Text,
  Group,
  Badge,
  Button,
  Stack,
  Center,
  Switch,
  TextInput,
  NumberInput,
  MultiSelect,
  ScrollArea,
  ActionIcon,
  Divider,
  Title,
  SimpleGrid,
  Table,
  SegmentedControl,
  Alert,
} from '@mantine/core';
import { PieChart } from '@mantine/charts';
import '@mantine/charts/styles.css';
import { useMemo } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import TradingChart from './TradingChart';

interface DashboardProps {
  userId: number;
}

interface UserSettings {
  binance_api_key: string | null;
  binance_secret_key: string | null;
  is_simulation: boolean;
  bid_amount: number;
  sim_balance: number;
  real_balance: number;
}

interface UserPair {
  symbol: string;
  active: boolean;
}

interface Trade {
  id: number;
  symbol: string;
  side: string;
  entry_price: number;
  exit_price: number | null;
  status: 'OPEN' | 'WON' | 'LOST' | string;
  is_simulation: boolean;
  timestamp: string | null;
}

interface OpenTradeLite {
  symbol: string;
  side: string;
  entry_price: number;
  timestamp: string | null;
  allocated: number;
}

interface Portfolio {
  mode: 'simulation' | 'real';
  is_simulation: boolean;
  bid_amount: number;
  total_balance: number;
  sim_balance: number;
  real_balance: number;
  bank: number;
  rotation: number;
  rotation_target: number;
  rotation_overflow: number;
  in_trades: number;
  free_in_rotation: number;
  active_pairs: number;
  open_trades_count: number;
  open_trades: OpenTradeLite[];
}

const API = 'http://localhost:8000';

// Default chart view = last 24 hours of 1h candles.
const CHART_TIMEFRAME = '1h' as const;
const CHART_BARS = 24;

const PIE_COLORS = [
  'indigo.6',
  'teal.6',
  'orange.6',
  'pink.6',
  'cyan.6',
  'lime.6',
  'grape.6',
  'yellow.6',
  'blue.6',
  'red.6',
];

interface EngineStatus {
  running: boolean;
  started_at: number | null;
  last_tick_at: number | null;
  last_error: string | null;
}

export default function Dashboard({ userId }: DashboardProps) {
  const qc = useQueryClient();

  const engineQuery = useQuery({
    queryKey: ['engine-status', userId],
    queryFn: () =>
      fetch(`${API}/engine/${userId}/status`).then(r => r.json() as Promise<EngineStatus>),
    refetchInterval: 5_000,
  });
  const engine = engineQuery.data;
  const engineRunning = !!engine?.running;

  const userQuery = useQuery({
    queryKey: ['user', userId],
    queryFn: () => fetch(`${API}/users/${userId}`).then(r => r.json()),
  });

  const user = userQuery.data;
  const isSim = user?.is_simulation ?? true;

  const symbolsQuery = useQuery({
    queryKey: ['symbols'],
    queryFn: () => fetch(`${API}/symbols/`).then(r => r.json() as Promise<string[]>),
    staleTime: 10 * 60 * 1000,
  });

  const pairsQuery = useQuery({
    queryKey: ['user-pairs', userId],
    queryFn: () =>
      fetch(`${API}/users/${userId}/pairs`).then(r => r.json() as Promise<UserPair[]>),
  });

  const tradesQuery = useQuery({
    queryKey: ['trades', userId, isSim],
    queryFn: () =>
      fetch(
        `${API}/users/${userId}/trades?is_simulation=${isSim}`,
      ).then(r => r.json() as Promise<Trade[]>),
    refetchInterval: 15_000,
    enabled: userQuery.isSuccess,
  });

  const portfolioQuery = useQuery({
    queryKey: ['portfolio', userId],
    queryFn: () =>
      fetch(`${API}/users/${userId}/portfolio`).then(r => r.json() as Promise<Portfolio>),
    refetchInterval: 15_000,
  });

  const updateUser = useMutation({
    mutationFn: (patch: Partial<UserSettings>) =>
      fetch(`${API}/users/${userId}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(patch),
      }).then(r => r.json()),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['user', userId] });
      qc.invalidateQueries({ queryKey: ['portfolio', userId] });
    },
  });

  const updatePairs = useMutation({
    mutationFn: (pairs: UserPair[]) =>
      fetch(`${API}/users/${userId}/pairs`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(pairs),
      }).then(r => r.json() as Promise<UserPair[]>),
    onSuccess: data => {
      qc.setQueryData(['user-pairs', userId], data);
      qc.invalidateQueries({ queryKey: ['portfolio', userId] });
    },
  });

  const pairs = pairsQuery.data ?? [];
  const trades = tradesQuery.data ?? [];
  const portfolio = portfolioQuery.data;
  const symbols = useMemo(() => pairs.map(p => p.symbol), [pairs]);

  const openBySymbol = useMemo(() => {
    const map = new Map<string, Trade>();
    for (const t of trades) {
      if (t.status === 'OPEN' && !map.has(t.symbol)) map.set(t.symbol, t);
    }
    return map;
  }, [trades]);

  const setSelectedSymbols = (next: string[]) => {
    const map = new Map(pairs.map(p => [p.symbol, p]));
    const merged: UserPair[] = next.map(
      s => map.get(s) ?? { symbol: s, active: true },
    );
    updatePairs.mutate(merged);
  };

  const togglePair = (symbol: string, active: boolean) => {
    updatePairs.mutate(pairs.map(p => (p.symbol === symbol ? { ...p, active } : p)));
  };

  const removePair = (symbol: string) => {
    updatePairs.mutate(pairs.filter(p => p.symbol !== symbol));
  };

  const engineMutation = useMutation({
    mutationFn: (action: 'start' | 'stop') =>
      fetch(`${API}/engine/${userId}/${action}`, { method: 'POST' }).then(r => r.json()),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['engine-status', userId] });
    },
  });

  const toggleEngine = () => {
    engineMutation.mutate(engineRunning ? 'stop' : 'start');
  };

  const hasActivePair = pairs.some(p => p.active);
  const inTradesPie = useMemo(() => {
    if (!portfolio) return [];
    const data = portfolio.open_trades.map((t, i) => ({
      name: t.symbol,
      value: Number(t.allocated.toFixed(2)),
      color: PIE_COLORS[i % PIE_COLORS.length],
    }));
    if (portfolio.free_in_rotation > 0) {
      data.push({
        name: 'Free (idle)',
        value: Number(portfolio.free_in_rotation.toFixed(2)),
        color: 'gray.5',
      });
    }
    return data;
  }, [portfolio]);

  // Pie 2: Rotation vs Bank.
  const rotationPie = useMemo(() => {
    if (!portfolio) return [];
    return [
      {
        name: 'In Rotation',
        value: Number(portfolio.rotation.toFixed(2)),
        color: 'indigo.6',
      },
      {
        name: 'In Bank',
        value: Number(portfolio.bank.toFixed(2)),
        color: 'teal.6',
      },
    ];
  }, [portfolio]);

  return (
    <Grid>
      {/* LEFT: Charts */}
      <Grid.Col span={{ base: 12, lg: 8 }}>
        <Card shadow="sm" p="lg" radius="md" withBorder>
          <Stack>
            <Group justify="space-between">
              <Title order={5}>Live Charts</Title>
              <Group gap="xs">
                <Badge color={isSim ? 'teal' : 'red'}>
                  {isSim ? 'SIMULATION' : 'REAL MONEY'}
                </Badge>
                <Badge variant="light">{symbols.length} pairs</Badge>
                <Badge variant="light" color="grape">
                  Last 24h · 1h
                </Badge>
              </Group>
            </Group>
            {symbols.length === 0 ? (
              <Center mih={300}>
                <Stack align="center">
                  <Text fw={500}>No trading pair selected</Text>
                  <Text size="sm" c="dimmed">
                    Pick at least one Binance pair on the right.
                  </Text>
                </Stack>
              </Center>
            ) : (
              <SimpleGrid
                cols={{
                  base: 1,
                  md: symbols.length === 1 ? 1 : 2,
                }}
                spacing="md"
              >
                {pairs.map(p => (
                  <Card
                    key={p.symbol}
                    withBorder
                    radius="md"
                    p="xs"
                    style={{ height: 380, display: 'flex', flexDirection: 'column' }}
                  >
                    <Group justify="space-between" mb={4}>
                      <Text fw={600} size="sm">
                        {p.symbol}
                      </Text>
                      <Group gap={4}>
                        <Badge size="xs" color={p.active ? 'green' : 'gray'}>
                          {p.active ? 'AUTO' : 'OFF'}
                        </Badge>
                        {openBySymbol.get(p.symbol) && (
                          <Badge size="xs" color="blue">
                            IN TRADE
                          </Badge>
                        )}
                      </Group>
                    </Group>
                    <div style={{ flex: 1, minHeight: 0 }}>
                      <TradingChart
                        symbol={p.symbol}
                        timeframe={CHART_TIMEFRAME}
                        defaultBarsToShow={CHART_BARS}
                      />
                    </div>
                  </Card>
                ))}
              </SimpleGrid>
            )}
          </Stack>
        </Card>
      </Grid.Col>

      {/* RIGHT: Statistics + Settings */}
      <Grid.Col span={{ base: 12, lg: 4 }}>
        <Stack>
          {/* Settings */}
          <Card shadow="sm" p="lg" radius="md" withBorder>
            <Stack>
              <Group justify="space-between">
                <Text fw={600}>Algorithm Settings</Text>
                <Badge color={engineRunning ? 'green' : 'red'}>
                  {engineRunning ? 'Running' : 'Stopped'}
                </Badge>
              </Group>

              <div>
                <Text size="sm" fw={500} mb={4}>
                  Trading Mode
                </Text>
                <SegmentedControl
                  fullWidth
                  value={isSim ? 'sim' : 'real'}
                  onChange={value =>
                    updateUser.mutate({ is_simulation: value === 'sim' })
                  }
                  data={[
                    { label: 'Simulation', value: 'sim' },
                    { label: 'Real Money', value: 'real' },
                  ]}
                  color={isSim ? 'teal' : 'red'}
                />
                <Text size="xs" c="dimmed" mt={4}>
                  {isSim
                    ? 'Paper trading. No real orders are placed.'
                    : 'LIVE trading with your Binance account.'}
                </Text>
              </div>

              {!isSim && (
                <Alert color="red" variant="light" title="Real money mode">
                  Orders will be sent to Binance using your API keys. Double-check
                  bid amount and active pairs.
                </Alert>
              )}

              <NumberInput
                label="Bid Amount (USDT) per trade"
                value={user?.bid_amount ?? 100}
                min={0}
                onChange={value => updateUser.mutate({ bid_amount: Number(value) })}
              />

              {isSim ? (
                <NumberInput
                  label="Simulation Capital (USDT)"
                  description="Total virtual money available in simulation"
                  value={user?.sim_balance ?? 1000}
                  min={0}
                  onChange={value =>
                    updateUser.mutate({ sim_balance: Number(value) })
                  }
                />
              ) : (
                <NumberInput
                  label="Real Capital (USDT)"
                  description="Total real capital allocated to this bot"
                  value={user?.real_balance ?? 0}
                  min={0}
                  onChange={value =>
                    updateUser.mutate({ real_balance: Number(value) })
                  }
                />
              )}

              <Divider label="Binance API" labelPosition="center" />

              <TextInput
                label="Binance API Key"
                value={user?.binance_api_key ?? ''}
                onChange={e => updateUser.mutate({ binance_api_key: e.target.value })}
              />

              <TextInput
                label="Binance Secret Key"
                type="password"
                value={user?.binance_secret_key ?? ''}
                onChange={e => updateUser.mutate({ binance_secret_key: e.target.value })}
              />

              <Divider />

              <MultiSelect
                label="Trading Pairs"
                placeholder="Pick pairs from Binance"
                data={symbolsQuery.data ?? []}
                value={symbols}
                onChange={setSelectedSymbols}
                searchable
                hidePickedOptions
                limit={50}
                nothingFoundMessage="No pairs"
              />

              {pairs.length > 0 && (
                <ScrollArea.Autosize mah={200}>
                  <Stack gap="xs">
                    {pairs.map(p => (
                      <Group key={p.symbol} justify="space-between" wrap="nowrap">
                        <Switch
                          label={p.symbol}
                          checked={p.active}
                          onChange={e => togglePair(p.symbol, e.currentTarget.checked)}
                        />
                        <ActionIcon
                          variant="subtle"
                          color="red"
                          onClick={() => removePair(p.symbol)}
                          aria-label={`Remove ${p.symbol}`}
                        >
                          ×
                        </ActionIcon>
                      </Group>
                    ))}
                  </Stack>
                </ScrollArea.Autosize>
              )}

              <Button
                onClick={toggleEngine}
                color={engineRunning ? 'red' : 'blue'}
                fullWidth
                disabled={!hasActivePair || engineMutation.isPending}
                loading={engineMutation.isPending}
              >
                {engineRunning ? 'Stop Engine' : 'Start Engine'}
              </Button>

              {engine?.last_error && (
                <Alert color="red" variant="light" title="Engine error">
                  <Text size="xs">{engine.last_error}</Text>
                </Alert>
              )}

              {engineRunning && (
                <Text size="xs" c="dimmed">
                  {engine?.last_tick_at
                    ? `Last tick: ${new Date(
                        engine.last_tick_at * 1000,
                      ).toLocaleTimeString()}`
                    : 'Waiting for first tick…'}
                </Text>
              )}
            </Stack>
          </Card>

          {/* Pies */}
          <SimpleGrid cols={{ base: 1, sm: 2, lg: 1, xl: 2 }} spacing="md">
            <Card shadow="sm" p="md" radius="md" withBorder>
              <Stack gap="xs">
                <Group justify="space-between">
                  <Title order={6}>Money in Trades</Title>
                  <Badge variant="light">
                    {portfolio ? `${portfolio.open_trades_count} open` : '—'}
                  </Badge>
                </Group>
                {inTradesPie.length > 0 ? (
                  <Center>
                    <PieChart
                      data={inTradesPie}
                      size={150}
                      withLabelsLine
                      withLabels
                      labelsType="percent"
                      withTooltip
                      tooltipDataSource="segment"
                    />
                  </Center>
                ) : (
                  <Center mih={150}>
                    <Text c="dimmed" size="sm">
                      No active rotation
                    </Text>
                  </Center>
                )}
              </Stack>
            </Card>

            <Card shadow="sm" p="md" radius="md" withBorder>
              <Stack gap="xs">
                <Group justify="space-between">
                  <Title order={6}>Rotation vs Bank</Title>
                  <Badge variant="light" color={isSim ? 'teal' : 'red'}>
                    {portfolio
                      ? `${portfolio.total_balance.toFixed(0)} ${
                          isSim ? 'SIM' : 'REAL'
                        }`
                      : '—'}
                  </Badge>
                </Group>
                {portfolio && portfolio.rotation_overflow > 0 && (
                  <Alert color="yellow" variant="light" p="xs">
                    <Text size="xs">
                      Bid × active pairs ({portfolio.rotation_target.toFixed(0)})
                      exceeds capital by{' '}
                      <b>{portfolio.rotation_overflow.toFixed(0)}</b>. Lower bid
                      or capital is fully allocated.
                    </Text>
                  </Alert>
                )}
                {portfolio && portfolio.total_balance > 0 ? (
                  <Center>
                    <PieChart
                      data={rotationPie}
                      size={150}
                      withLabelsLine
                      withLabels
                      labelsType="value"
                      withTooltip
                      tooltipDataSource="segment"
                    />
                  </Center>
                ) : (
                  <Center mih={150}>
                    <Text c="dimmed" size="sm">
                      Set capital for {isSim ? 'simulation' : 'real'} mode
                    </Text>
                  </Center>
                )}
              </Stack>
            </Card>
          </SimpleGrid>

          {/* Per-pair overview */}
          <Card shadow="sm" p="lg" radius="md" withBorder>
            <Stack>
              <Group justify="space-between">
                <Title order={6}>Per-pair Overview</Title>
                <Badge variant="light">{pairs.length}</Badge>
              </Group>
              {pairs.length === 0 ? (
                <Text c="dimmed" size="sm">
                  Add pairs to see status here.
                </Text>
              ) : (
                <Table striped highlightOnHover withTableBorder fz="xs">
                  <Table.Thead>
                    <Table.Tr>
                      <Table.Th>Pair</Table.Th>
                      <Table.Th>Auto</Table.Th>
                      <Table.Th>Position</Table.Th>
                      <Table.Th>Side</Table.Th>
                      <Table.Th>Entry</Table.Th>
                    </Table.Tr>
                  </Table.Thead>
                  <Table.Tbody>
                    {pairs.map(p => {
                      const open = openBySymbol.get(p.symbol);
                      return (
                        <Table.Tr key={p.symbol}>
                          <Table.Td fw={600}>{p.symbol}</Table.Td>
                          <Table.Td>
                            <Badge size="xs" color={p.active ? 'green' : 'gray'}>
                              {p.active ? 'ON' : 'OFF'}
                            </Badge>
                          </Table.Td>
                          <Table.Td>
                            <Badge size="xs" color={open ? 'blue' : 'gray'} variant="light">
                              {open ? 'IN' : 'FLAT'}
                            </Badge>
                          </Table.Td>
                          <Table.Td>
                            {open ? (
                              <Badge size="xs" color={open.side === 'LONG' ? 'teal' : 'pink'}>
                                {open.side}
                              </Badge>
                            ) : (
                              '—'
                            )}
                          </Table.Td>
                          <Table.Td>{open ? open.entry_price : '—'}</Table.Td>
                        </Table.Tr>
                      );
                    })}
                  </Table.Tbody>
                </Table>
              )}
            </Stack>
          </Card>

          {/* Trade history */}
          <Card shadow="sm" p="lg" radius="md" withBorder>
            <Stack>
              <Group justify="space-between">
                <Title order={6}>Trade History</Title>
                <Badge variant="light">{trades.length}</Badge>
              </Group>
              {trades.length === 0 ? (
                <Text c="dimmed" size="sm">
                  No trades yet.
                </Text>
              ) : (
                <ScrollArea.Autosize mah={320}>
                  <Table striped highlightOnHover stickyHeader fz="xs">
                    <Table.Thead>
                      <Table.Tr>
                        <Table.Th>Time</Table.Th>
                        <Table.Th>Pair</Table.Th>
                        <Table.Th>Side</Table.Th>
                        <Table.Th>Status</Table.Th>
                      </Table.Tr>
                    </Table.Thead>
                    <Table.Tbody>
                      {trades.map(t => (
                        <Table.Tr key={t.id}>
                          <Table.Td>
                            {t.timestamp
                              ? new Date(t.timestamp).toLocaleString()
                              : '—'}
                          </Table.Td>
                          <Table.Td fw={600}>{t.symbol}</Table.Td>
                          <Table.Td>
                            <Badge
                              size="xs"
                              color={t.side === 'LONG' ? 'teal' : 'pink'}
                              variant="light"
                            >
                              {t.side}
                            </Badge>
                          </Table.Td>
                          <Table.Td>
                            <Badge
                              size="xs"
                              color={
                                t.status === 'OPEN'
                                  ? 'blue'
                                  : t.status === 'WON'
                                  ? 'green'
                                  : t.status === 'LOST'
                                  ? 'red'
                                  : 'gray'
                              }
                            >
                              {t.status}
                            </Badge>
                          </Table.Td>
                        </Table.Tr>
                      ))}
                    </Table.Tbody>
                  </Table>
                </ScrollArea.Autosize>
              )}
            </Stack>
          </Card>
        </Stack>
      </Grid.Col>
    </Grid>
  );
}
