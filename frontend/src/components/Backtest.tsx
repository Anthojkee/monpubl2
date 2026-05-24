import {
  Card,
  Grid,
  Text,
  Group,
  Badge,
  Button,
  Stack,
  Center,
  NumberInput,
  MultiSelect,
  Select,
  ScrollArea,
  Divider,
  Title,
  Table,
  Alert,
  Progress,
  Tooltip,
  Switch,
  TextInput,
  ActionIcon,
} from '@mantine/core';
import { useEffect, useMemo, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import BacktestStreamPanel from './BacktestStreamPanel';
import BacktestQuietPanel, { type QuietRunRequest } from './BacktestQuietPanel';
import BacktestAutoSetupPanel from './BacktestAutoSetupPanel';

const API = 'http://localhost:8000';
const FOREX_SYMBOLS = [
  'FX:EUR/USD',
  'FX:GBP/USD',
  'FX:USD/JPY',
  'FX:USD/CHF',
  'FX:AUD/USD',
  'FX:USD/CAD',
  'FX:NZD/USD',
  'FX:EUR/JPY',
  'FX:EUR/GBP',
  'FX:GBP/JPY',
  'FX:AUD/JPY',
  'FX:CHF/JPY',
  'FX:EUR/CHF',
  'FX:EUR/AUD',
  'FX:EUR/CAD',
  'FX:GBP/CHF',
  'FX:GBP/AUD',
  'FX:CAD/JPY',
];

interface DataStatus {
  symbol: string;
  have_months: string[];
  missing_months: string[];
}

interface DownloadJob {
  job_id: string;
  symbol: string;
  months_total: number;
  months_done: number;
  months_skipped: number;
  failed: string[];
  status: 'running' | 'done' | 'error';
  error: string | null;
  current_month: string | null;
  current_bytes: number;
  current_total_bytes: number;
  total_bytes: number;
}

interface BacktestTrade {
  symbol: string;
  side: string;
  entry_time: string;
  entry_price: number;
  sl: number;
  tp: number;
  exit_time: string | null;
  exit_price: number | null;
  status: string;
  pnl_pct: number;
}

interface SymbolResult {
  symbol: string;
  trades: BacktestTrade[];
  wins: number;
  losses: number;
  total_trades: number;
  win_rate: number;
  final_balance: number;
  max_drawdown: number;
  equity_curve: { time: string; balance: number }[];
  candles: { time: number; o: number; h: number; l: number; c: number }[];
  timeframe: string;
  error: string | null;
}

interface BacktestResult {
  run_id: string;
  params: Record<string, unknown>;
  summary: { total_trades: number; wins: number; losses: number; win_rate: number };
  symbols: SymbolResult[];
  ran_at: string;
}

const LS_KEY = 'smc.backtest.config.v1';
const LS_PARAMS_KEY = 'smc.backtest.strategy_params.v1';

interface StrategyParamDecl {
  name: string;
  type: 'int' | 'float' | 'bool' | 'string' | 'select';
  default: unknown;
  label: string;
  description?: string | null;
  min?: number | null;
  max?: number | null;
  step?: number | null;
  choices?: unknown[] | null;
  optional?: boolean;
}

interface StrategyDecl {
  id: string;
  name: string;
  description?: string;
  tags?: string[];
  params?: StrategyParamDecl[];
}

interface InventoryEntry {
  symbol: string;
  display_symbol?: string;
  source?: string;
  months: string[];
  first_month: string;
  last_month: string;
  month_count: number;
}

function defaultRange(years = 1) {
  const today = new Date();
  const end = today.toISOString().slice(0, 10);
  const startDate = new Date(today);
  startDate.setFullYear(startDate.getFullYear() - years);
  return { start: startDate.toISOString().slice(0, 10), end };
}

function loadPersisted() {
  try {
    const raw = localStorage.getItem(LS_KEY);
    if (!raw) return null;
    return JSON.parse(raw) as {
      selected: string[];
      start: string;
      end: string;
      capital: number;
      positionSize?: number;
      strategyId?: string;
      htf?: string;
      ltf?: string;
    };
  } catch {
    return null;
  }
}

/** Convert an inventory months[] ("YYYY-MM") to an inclusive contiguous range,
 * or null if the symbol has gaps inside its first..last range. */
function monthsContiguous(months: string[]): boolean {
  if (months.length <= 1) return true;
  for (let i = 1; i < months.length; i++) {
    const [py, pm] = months[i - 1].split('-').map(Number);
    const [cy, cm] = months[i].split('-').map(Number);
    const expected = pm === 12 ? `${py + 1}-01` : `${py}-${String(pm + 1).padStart(2, '0')}`;
    if (months[i] !== expected) return false;
  }
  return true;
}

function firstDayOfMonth(ym: string): string {
  return `${ym}-01`;
}

function lastDayOfMonth(ym: string): string {
  const [y, m] = ym.split('-').map(Number);
  const last = new Date(y, m, 0);
  return last.toISOString().slice(0, 10);
}

function isForexSymbol(symbol: string): boolean {
  return symbol.toUpperCase().startsWith('FX:') || symbol.toUpperCase().startsWith('FX_');
}

function toApiSymbol(symbol: string): string {
  const upper = symbol.trim().toUpperCase();
  if (upper.startsWith('FX:')) {
    return `FX_${upper.slice(3).replace('/', '').replace('-', '')}`;
  }
  if (upper.startsWith('FX_')) {
    return `FX_${upper.slice(3).replace('/', '').replace('-', '')}`;
  }
  return upper.replace('/', '');
}

function displaySymbol(symbol: string, fallback?: string): string {
  if (fallback) return fallback;
  const upper = symbol.trim().toUpperCase();
  if (upper.startsWith('FX_')) {
    const code = upper.slice(3);
    return code.length === 6 ? `FX:${code.slice(0, 3)}/${code.slice(3)}` : `FX:${code}`;
  }
  if (upper.startsWith('FX:')) return upper;
  if (upper.endsWith('USDT') && upper.length > 4) {
    return `${upper.slice(0, -4)}/${upper.slice(-4)}`;
  }
  return symbol;
}

function withForexFallback(symbols: string[]): string[] {
  return Array.from(new Set([...symbols, ...FOREX_SYMBOLS])).sort();
}

export default function Backtest() {
  const qc = useQueryClient();
  const persisted = useMemo(() => loadPersisted(), []);
  const initial = useMemo(() => defaultRange(1), []);

  const [selected, setSelected] = useState<string[]>(persisted?.selected ?? []);
  const [start, setStart] = useState(persisted?.start ?? initial.start);
  const [end, setEnd] = useState(persisted?.end ?? initial.end);
  const [capital, setCapital] = useState(persisted?.capital ?? 10_000);
  const [positionSize, setPositionSize] = useState<number>(
    persisted?.positionSize ?? 100,
  );
  const [htf, setHtf] = useState<string>(persisted?.htf ?? '1d');
  const [ltf, setLtf] = useState<string>(persisted?.ltf ?? '15m');
  const [strategyId, setStrategyId] = useState<string>(
    persisted?.strategyId ?? 'smc_fixed_tp',
  );

  // Per-strategy parameter overrides. We persist a {strategyId -> params} map
  // so switching strategies preserves user tuning.
  const [paramOverrides, setParamOverrides] = useState<
    Record<string, Record<string, unknown>>
  >(() => {
    try {
      const raw = localStorage.getItem(LS_PARAMS_KEY);
      return raw ? JSON.parse(raw) : {};
    } catch {
      return {};
    }
  });
  useEffect(() => {
    try {
      localStorage.setItem(LS_PARAMS_KEY, JSON.stringify(paramOverrides));
    } catch {
      /* quota / privacy mode */
    }
  }, [paramOverrides]);
  const [activeJobs, setActiveJobs] = useState<Record<string, string>>({}); // symbol -> job_id
  const [result, setResult] = useState<BacktestResult | null>(null);
  const [activeSymbol, setActiveSymbol] = useState<string | null>(null);
  const [streamSymbols, setStreamSymbols] = useState<string[]>([]);
  const [streamRunKey, setStreamRunKey] = useState(0);
  const [quietRunKey, setQuietRunKey] = useState(0);
  const [quietRequest, setQuietRequest] = useState<QuietRunRequest | null>(null);
  const [mode, setMode] = useState<'live' | 'quiet' | 'auto'>('live');

  // Persist UI state across reloads.
  useEffect(() => {
    localStorage.setItem(
      LS_KEY,
      JSON.stringify({
        selected,
        start,
        end,
        capital,
        positionSize,
        strategyId,
        htf,
        ltf,
      }),
    );
  }, [selected, start, end, capital, positionSize, strategyId, htf, ltf]);

  const symbolsQuery = useQuery({
    queryKey: ['symbols', 'with-fx'],
    queryFn: async () => {
      const symbols = await fetch(`${API}/symbols/`).then(r => r.json() as Promise<string[]>);
      return withForexFallback(symbols);
    },
    staleTime: 10 * 60 * 1000,
  });

  // Available strategies declared by the backend registry.
  const strategiesQuery = useQuery({
    queryKey: ['strategies'],
    queryFn: () =>
      fetch(`${API}/strategies`).then(r => r.json() as Promise<StrategyDecl[]>),
    staleTime: 10 * 60 * 1000,
  });

  // Recover in-flight downloads after a page reload. Job IDs live only in
  // backend memory, so we ask the server for every job it currently tracks
  // and rebuild the symbol -> job_id map from running ones.
  useQuery({
    queryKey: ['bt-jobs-all'],
    queryFn: async () => {
      const r = await fetch(`${API}/backtest/data/jobs`);
      const all = (await r.json()) as DownloadJob[];
      setActiveJobs(prev => {
        const next = { ...prev };
        for (const job of all) {
          if (job.status === 'running') {
            // The backend stores the canonical symbol (e.g. BTCUSDT). Match it
            // against any selected pair regardless of formatting.
            const display =
              (symbolsQuery.data ?? []).find(
                s => toApiSymbol(s) === job.symbol.toUpperCase(),
              ) ?? job.symbol;
            next[display] = job.job_id;
          }
        }
        return next;
      });
      return all;
    },
    // Run once on mount and whenever the symbol list arrives.
    enabled: !!symbolsQuery.data,
    staleTime: 0,
    refetchOnWindowFocus: true,
  });

  // Inventory: every symbol we already have on disk and which months.
  const inventoryQuery = useQuery({
    queryKey: ['bt-inventory'],
    queryFn: () =>
      fetch(`${API}/backtest/data/inventory`).then(
        r => r.json() as Promise<InventoryEntry[]>,
      ),
    refetchInterval: 5_000,
  });

  // Status per selected symbol.
  const statusQueries = useQuery({
    queryKey: ['bt-status', selected.join(','), start, end],
    queryFn: async () => {
      const out: Record<string, DataStatus> = {};
      await Promise.all(
        selected.map(async sym => {
          const norm = toApiSymbol(sym);
          const r = await fetch(
            `${API}/backtest/data/${norm}/status?start=${start}&end=${end}`,
          );
          out[sym] = await r.json();
        }),
      );
      return out;
    },
    enabled: selected.length > 0,
    refetchInterval: Object.keys(activeJobs).length > 0 ? 1500 : false,
  });

  // Poll active download jobs.
  const jobsQuery = useQuery({
    queryKey: ['bt-jobs', Object.values(activeJobs).join(',')],
    queryFn: async () => {
      const out: Record<string, DownloadJob> = {};
      const stale: string[] = [];
      await Promise.all(
        Object.entries(activeJobs).map(async ([sym, id]) => {
          const r = await fetch(`${API}/backtest/data/jobs/${id}`);
          if (r.ok) {
            out[sym] = await r.json();
          } else if (r.status === 404) {
            stale.push(sym);
          }
        }),
      );
      if (stale.length > 0) {
        // Backend forgot the job (e.g. auto-reload). Drop it so the UI
        // stops polling forever and re-enables the Download button.
        setActiveJobs(prev => {
          const next = { ...prev };
          for (const s of stale) delete next[s];
          return next;
        });
        qc.invalidateQueries({ queryKey: ['bt-status'] });
        qc.invalidateQueries({ queryKey: ['bt-inventory'] });
      }
      return out;
    },
    enabled: Object.keys(activeJobs).length > 0,
    refetchInterval: 750,
  });

  // When all jobs done, refresh status.
  if (
    jobsQuery.data &&
    Object.values(jobsQuery.data).length > 0 &&
    Object.values(jobsQuery.data).every(j => j.status !== 'running')
  ) {
    setTimeout(() => {
      qc.invalidateQueries({ queryKey: ['bt-status'] });
      qc.invalidateQueries({ queryKey: ['bt-inventory'] });
      setActiveJobs({});
    }, 0);
  }

  const downloadMut = useMutation({
    mutationFn: async (symbol: string) => {
      const r = await fetch(`${API}/backtest/data/download`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ symbol, start, end }),
      });
      return (await r.json()) as DownloadJob;
    },
    onSuccess: (job, symbol) => {
      setActiveJobs(prev => ({ ...prev, [symbol]: job.job_id }));
    },
  });

  const runMut = useMutation({
    mutationFn: async () => {
      const r = await fetch(`${API}/backtest/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          symbols: selected,
          start,
          end,
          htf,
          ltf,
          starting_capital: capital,
          risk_per_trade: 0.01,
          fee: 0.0,
        }),
      });
      return (await r.json()) as BacktestResult;
    },
    onSuccess: r => {
      setResult(r);
      setActiveSymbol(r.symbols[0]?.symbol ?? null);
    },
  });

  const allDataReady = useMemo(() => {
    if (!statusQueries.data || selected.length === 0) return false;
    // A selected date range should run on that selected date range, not on a
    // silent partial overlap. Candle caches are still built lazily from these
    // raw aggTrade months when the run starts.
    return selected.every(s => (statusQueries.data?.[s]?.missing_months.length ?? 0) === 0);
  }, [statusQueries.data, selected]);

  // Find the maximum range fully cached on disk for ALL selected symbols
  // (intersection of available months). Returns null if no overlap.
  const commonRange = useMemo(() => {
    if (!inventoryQuery.data || selected.length === 0) return null;
    const bySymbol = new Map(inventoryQuery.data.map(e => [e.symbol, e.months]));
    const sets = selected.map(s => bySymbol.get(toApiSymbol(s)));
    if (sets.some(s => !s || s.length === 0)) return null;
    const intersection = sets.reduce<string[]>((acc, cur) => {
      if (!cur) return [];
      const set = new Set(cur);
      return acc.filter(m => set.has(m));
    }, [...(sets[0] as string[])]);
    if (intersection.length === 0) return null;
    intersection.sort();
    return {
      first: intersection[0],
      last: intersection[intersection.length - 1],
      count: intersection.length,
    };
  }, [inventoryQuery.data, selected]);

  const activeResult = useMemo(
    () => result?.symbols.find(s => s.symbol === activeSymbol) ?? null,
    [result, activeSymbol],
  );

  return (
    <Grid>
      {/* LEFT — config */}
      <Grid.Col span={{ base: 12, lg: 4 }}>
        <Card shadow="sm" p="lg" radius="md" withBorder>
          <Stack>
            <Title order={5}>Backtest Configuration</Title>

            <MultiSelect
              label="Trading Pairs / FX"
              placeholder="Pick one or more"
              data={symbolsQuery.data ?? []}
              value={selected}
              onChange={setSelected}
              searchable
              hidePickedOptions
              limit={50}
            />

            <Select
              label="Strategy"
              placeholder={strategiesQuery.isLoading ? 'Loading…' : 'Pick a strategy'}
              data={(strategiesQuery.data ?? []).map(s => ({
                value: s.id,
                label: s.name,
              }))}
              value={strategyId}
              onChange={v => v && setStrategyId(v)}
              searchable
              nothingFoundMessage="No strategies registered"
              description={
                strategiesQuery.data?.find(s => s.id === strategyId)?.description
              }
            />

            <StrategyParamsForm
              decl={strategiesQuery.data?.find(s => s.id === strategyId)}
              values={paramOverrides[strategyId] ?? {}}
              onChange={next =>
                setParamOverrides(prev => ({ ...prev, [strategyId]: next }))
              }
            />

            <Group grow>
              <Select
                label="HTF"
                data={['1d', '4h', '1h']}
                value={htf}
                onChange={v => v && setHtf(v)}
              />
              <Select
                label="LTF"
                data={['1m', '5m', '15m', '30m', '1h', '4h']}
                value={ltf}
                onChange={v => v && setLtf(v)}
              />
            </Group>

            <Group grow>
              <div>
                <Text size="sm" fw={500} mb={4}>
                  Start
                </Text>
                <input
                  type="date"
                  value={start}
                  max={end}
                  onChange={e => setStart(e.target.value)}
                  style={{
                    width: '100%',
                    padding: 8,
                    borderRadius: 4,
                    border: '1px solid var(--mantine-color-gray-3)',
                  }}
                />
              </div>
              <div>
                <Text size="sm" fw={500} mb={4}>
                  End
                </Text>
                <input
                  type="date"
                  value={end}
                  min={start}
                  onChange={e => setEnd(e.target.value)}
                  style={{
                    width: '100%',
                    padding: 8,
                    borderRadius: 4,
                    border: '1px solid var(--mantine-color-gray-3)',
                  }}
                />
              </div>
            </Group>

            <Group grow>
              <NumberInput
                label="Bank ($)"
                value={capital}
                min={100}
                onChange={v => setCapital(Number(v))}
              />
              <NumberInput
                label="Per trade ($)"
                value={positionSize}
                min={1}
                step={10}
                onChange={v => setPositionSize(Number(v))}
              />
            </Group>

            {commonRange ? (
              <Tooltip
                label={`Data overlap: ${commonRange.first} → ${commonRange.last} (${commonRange.count} months)`}
              >
                <Button
                  variant="light"
                  color="grape"
                  size="xs"
                  onClick={() => {
                    setStart(firstDayOfMonth(commonRange.first));
                    setEnd(lastDayOfMonth(commonRange.last));
                  }}
                >
                  {`Use max data range · ${commonRange.count}m`}
                </Button>
              </Tooltip>
            ) : selected.length > 0 ? (
              <Text size="xs" c="dimmed">
                No fully overlapping months for selected pairs yet.
              </Text>
            ) : null}

            <Divider label="Data" labelPosition="center" />

            {selected.length === 0 && (
              <Text c="dimmed" size="sm">
                Pick at least one pair.
              </Text>
            )}

            {selected.map(sym => {
              const st = statusQueries.data?.[sym];
              const job = jobsQuery.data?.[sym];
              const missing = st?.missing_months.length ?? 0;
              const have = st?.have_months.length ?? 0;
              return (
                <Card key={sym} withBorder p="xs" radius="sm">
                  <Group justify="space-between" mb={4}>
                    <Text fw={600} size="sm">
                      {sym}
                    </Text>
                    <Badge
                      size="xs"
                      color={missing === 0 ? 'green' : missing < have ? 'yellow' : 'red'}
                    >
                      {have}/{have + missing} months
                    </Badge>
                  </Group>
                  {job ? (
                    <Stack gap={4}>
                      <Progress
                        value={
                          job.months_total
                            ? ((job.months_done + job.months_skipped) / job.months_total) * 100
                            : 0
                        }
                        animated={job.status === 'running'}
                        color={job.status === 'error' ? 'red' : 'blue'}
                      />
                      <Text size="xs" c="dimmed">
                        {job.status === 'running'
                          ? job.current_month
                            ? `Downloading ${job.current_month} — ${(
                                job.current_bytes /
                                1024 /
                                1024
                              ).toFixed(1)}${
                                job.current_total_bytes
                                  ? `/${(job.current_total_bytes / 1024 / 1024).toFixed(1)}`
                                  : ''
                              } MB · ${job.months_done}/${job.months_total} done${
                                job.months_skipped
                                  ? ` (${job.months_skipped} cached)`
                                  : ''
                              }`
                            : `${job.months_done}/${job.months_total} done${
                                job.months_skipped
                                  ? `, ${job.months_skipped} cached`
                                  : ''
                              }`
                          : job.status === 'done'
                          ? `Done. ${job.failed.length} failed.`
                          : `Error: ${job.error}`}
                      </Text>
                    </Stack>
                  ) : missing > 0 ? (
                    <Button
                      size="xs"
                      variant="light"
                      onClick={() => downloadMut.mutate(sym)}
                      loading={downloadMut.isPending}
                    >
                      Download {missing} missing months
                    </Button>
                  ) : (
                    <Text size="xs" c="green">
                      {isForexSymbol(sym)
                        ? 'Forex 1m candles cached.'
                        : 'Raw trades cached; candles build on run.'}
                    </Text>
                  )}
                </Card>
              );
            })}

            <Button
              fullWidth
              color="indigo"
              disabled={!allDataReady || selected.length === 0}
              onClick={() => {
                setStreamSymbols([...selected]);
                setMode('live');
                setStreamRunKey(k => k + 1);
              }}
            >
              {!allDataReady
                ? 'Pick at least one pair with cached data'
                : selected.length > 1
                ? `Run live on ${selected.length} symbols`
                : 'Run live backtest'}
            </Button>

            <Button
              fullWidth
              color="teal"
              variant="light"
              disabled={!allDataReady || selected.length === 0}
              onClick={() => {
                const apiSymbols = selected.map(toApiSymbol);
                setStreamSymbols([...selected]);
                setMode('quiet');
                setQuietRequest({
                  symbols: apiSymbols,
                  start,
                  end,
                  htf,
                  ltf,
                  starting_capital: capital,
                  position_size: positionSize,
                  strategy_id: strategyId,
                  strategy_config: paramOverrides[strategyId] ?? {},
                  fee: 0,
                  lookahead: 5,
                  include_candles: true,
                });
                setQuietRunKey(k => k + 1);
              }}
            >
              {`Run quiet (${selected.length} symbol${selected.length === 1 ? '' : 's'})`}
            </Button>

            <Button
              fullWidth
              color="violet"
              variant="light"
              disabled={!allDataReady || selected.length === 0}
              onClick={() => {
                setStreamSymbols([...selected]);
                setMode('auto');
              }}
            >
              {`Auto setup (GA on ${selected.length} symbol${selected.length === 1 ? '' : 's'})`}
            </Button>
          </Stack>
        </Card>

        {/* Cached data inventory — independent of current selection. */}
        <Card shadow="sm" p="lg" radius="md" withBorder mt="md">
          <Stack>
            <Group justify="space-between">
              <Title order={6}>Cached Data on Disk</Title>
              <Badge variant="light">
                {inventoryQuery.data?.length ?? 0} symbols
              </Badge>
            </Group>
            {(!inventoryQuery.data || inventoryQuery.data.length === 0) ? (
              <Text size="sm" c="dimmed">
                Nothing downloaded yet.
              </Text>
            ) : (
              <ScrollArea.Autosize mah={280}>
                <Table fz="xs" striped highlightOnHover>
                  <Table.Thead>
                    <Table.Tr>
                      <Table.Th>Symbol</Table.Th>
                      <Table.Th>From</Table.Th>
                      <Table.Th>To</Table.Th>
                      <Table.Th>Months</Table.Th>
                      <Table.Th>Use</Table.Th>
                    </Table.Tr>
                  </Table.Thead>
                  <Table.Tbody>
                    {inventoryQuery.data.map(e => {
                      const contiguous = monthsContiguous(e.months);
                      const display = displaySymbol(e.symbol, e.display_symbol);
                      return (
                        <Table.Tr key={e.symbol}>
                          <Table.Td fw={600}>{display}</Table.Td>
                          <Table.Td>{e.first_month}</Table.Td>
                          <Table.Td>{e.last_month}</Table.Td>
                          <Table.Td>
                            <Badge
                              size="xs"
                              color={contiguous ? 'green' : 'yellow'}
                              variant="light"
                              title={contiguous ? '' : 'Has gaps inside range'}
                            >
                              {e.month_count}
                            </Badge>
                          </Table.Td>
                          <Table.Td>
                            <Button
                              size="compact-xs"
                              variant="subtle"
                              onClick={() => {
                                if (!selected.includes(display)) {
                                  setSelected([...selected, display]);
                                }
                                setStart(firstDayOfMonth(e.first_month));
                                setEnd(lastDayOfMonth(e.last_month));
                              }}
                            >
                              load
                            </Button>
                          </Table.Td>
                        </Table.Tr>
                      );
                    })}
                  </Table.Tbody>
                </Table>
              </ScrollArea.Autosize>
            )}
          </Stack>
        </Card>
      </Grid.Col>

      {/* RIGHT — results */}
      <Grid.Col span={{ base: 12, lg: 8 }}>
        <Card shadow="sm" p="lg" radius="md" withBorder>
          <Stack>
            <Group justify="space-between">
              <Title order={5}>
                {mode === 'quiet' && quietRunKey > 0
                  ? `Quiet Backtest · ${streamSymbols.length} symbol${streamSymbols.length === 1 ? '' : 's'}`
                  : streamRunKey > 0
                  ? `Live Backtest · ${streamSymbols.length} symbol${streamSymbols.length === 1 ? '' : 's'}`
                  : 'Results'}
              </Title>
            </Group>

            {streamRunKey === 0 && quietRunKey === 0 && mode !== 'auto' ? (
              <Center mih={300}>
                <Stack align="center">
                  <Text fw={500}>No backtest run yet</Text>
                  <Text size="sm" c="dimmed">
                    Configure on the left and click Run.
                  </Text>
                </Stack>
              </Center>
            ) : mode === 'auto' ? (
              <BacktestAutoSetupPanel
                base={{
                  symbols: selected.map(toApiSymbol),
                  start,
                  end,
                  htf,
                  ltf,
                  starting_capital: capital,
                  position_size: positionSize,
                  strategy_id: strategyId,
                  current_params: paramOverrides[strategyId] ?? {},
                  decls:
                    (strategiesQuery.data?.find(s => s.id === strategyId)
                      ?.params as never) ?? [],
                }}
                onApplyBest={mergedParams => {
                  setParamOverrides(prev => ({
                    ...prev,
                    [strategyId]: mergedParams,
                  }));
                }}
              />
            ) : mode === 'quiet' ? (
              <BacktestQuietPanel
                request={quietRequest}
                runKey={quietRunKey}
              />
            ) : (
              <BacktestStreamPanel
                symbols={streamSymbols}
                start={start}
                end={end}
                htf={htf}
                ltf={ltf}
                capital={capital}
                positionSize={positionSize}
                strategyId={strategyId}
                strategyConfig={paramOverrides[strategyId] ?? {}}
                runKey={streamRunKey}
              />
            )}
          </Stack>
        </Card>
      </Grid.Col>
    </Grid>
  );
}

// --------------------------------------------------------------------------
// Generic dynamic form rendered from a strategy's declared params.
// --------------------------------------------------------------------------

function StrategyParamsForm({
  decl,
  values,
  onChange,
}: {
  decl: StrategyDecl | undefined;
  values: Record<string, unknown>;
  onChange: (next: Record<string, unknown>) => void;
}) {
  if (!decl || !decl.params || decl.params.length === 0) return null;

  const update = (name: string, v: unknown) => {
    const next = { ...values };
    if (v === null || v === undefined || v === '') {
      // Distinguish "explicitly disabled" (null) from "not set" (key absent).
      // We send `null` over the wire so the backend can detect optional-off.
      next[name] = null;
    } else {
      next[name] = v;
    }
    onChange(next);
  };

  /** Drop the override entirely so the declared default kicks back in. */
  const clearOverride = (name: string) => {
    const next = { ...values };
    delete next[name];
    onChange(next);
  };

  const reset = () => onChange({});

  const effective = (p: StrategyParamDecl): unknown =>
    Object.prototype.hasOwnProperty.call(values, p.name) ? values[p.name] : p.default;

  return (
    <Card withBorder radius="sm" p="xs">
      <Group justify="space-between" mb={6}>
        <Text size="xs" fw={600} c="dimmed">
          Strategy parameters
        </Text>
        <Tooltip label="Reset all parameters to declared defaults">
          <ActionIcon
            size="xs"
            variant="subtle"
            color="gray"
            onClick={reset}
            disabled={Object.keys(values).length === 0}
          >
            ↺
          </ActionIcon>
        </Tooltip>
      </Group>
      <Stack gap={6}>
        {decl.params.map(p => {
          const cur = effective(p);
          const isOverridden = Object.prototype.hasOwnProperty.call(values, p.name);
          const isOptional = Boolean(p.optional);
          const isDisabled = isOptional && isOverridden && cur === null;
          const labelNode = (
            <Group gap={4} wrap="nowrap">
              <Text size="xs" span>
                {p.label}
              </Text>
              {isOptional && (
                <Badge size="xs" color="gray" variant="light">
                  optional
                </Badge>
              )}
              {isOverridden && !isDisabled && (
                <Badge size="xs" color="indigo" variant="light">
                  custom
                </Badge>
              )}
              {isDisabled && (
                <Badge size="xs" color="red" variant="light">
                  off
                </Badge>
              )}
            </Group>
          );
          // Per-optional-param enable/disable switch. Toggling it OFF stores
          // an explicit `null` so the backend treats the feature as disabled.
          const optionalToggle = isOptional ? (
            <Switch
              size="xs"
              checked={!isDisabled}
              onChange={e => {
                if (e.currentTarget.checked) {
                  // Re-enable: drop the override so the declared default applies.
                  clearOverride(p.name);
                } else {
                  // Disable: send explicit null.
                  update(p.name, null);
                }
              }}
              aria-label={`Enable ${p.label}`}
            />
          ) : null;
          if (p.type === 'bool') {
            return (
              <Group key={p.name} gap="xs" wrap="nowrap" align="center">
                {optionalToggle}
                <Switch
                  size="xs"
                  checked={Boolean(cur)}
                  onChange={e => update(p.name, e.currentTarget.checked)}
                  label={labelNode}
                  description={p.description ?? undefined}
                  disabled={isDisabled}
                />
              </Group>
            );
          }
          if (p.type === 'select' && Array.isArray(p.choices)) {
            return (
              <Group key={p.name} gap="xs" wrap="nowrap" align="flex-end">
                {optionalToggle}
                <Select
                  flex={1}
                  size="xs"
                  label={labelNode}
                  description={p.description ?? undefined}
                  data={p.choices.map(c => ({ value: String(c), label: String(c) }))}
                  value={cur != null ? String(cur) : null}
                  onChange={v => update(p.name, v)}
                  clearable
                  disabled={isDisabled}
                />
              </Group>
            );
          }
          if (p.type === 'string') {
            return (
              <Group key={p.name} gap="xs" wrap="nowrap" align="flex-end">
                {optionalToggle}
                <TextInput
                  flex={1}
                  size="xs"
                  label={labelNode}
                  description={p.description ?? undefined}
                  value={cur != null ? String(cur) : ''}
                  onChange={e => update(p.name, e.currentTarget.value)}
                  disabled={isDisabled}
                />
              </Group>
            );
          }
          // int / float -> NumberInput.
          return (
            <Group key={p.name} gap="xs" wrap="nowrap" align="flex-end">
              {optionalToggle}
              <NumberInput
                flex={1}
                size="xs"
                label={labelNode}
                description={p.description ?? undefined}
                value={isDisabled ? '' : (cur as number | undefined)}
                min={p.min ?? undefined}
                max={p.max ?? undefined}
                step={p.step ?? (p.type === 'int' ? 1 : 0.1)}
                decimalScale={p.type === 'int' ? 0 : undefined}
                allowDecimal={p.type === 'float'}
                onChange={v => update(p.name, v === '' ? null : Number(v))}
                disabled={isDisabled}
                placeholder={isDisabled ? 'disabled' : undefined}
              />
            </Group>
          );
        })}
      </Stack>
    </Card>
  );
}
