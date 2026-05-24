/**
 * Renders the result of a quiet (non-streaming) backend backtest.
 *
 * Displays the same artefacts as the live streaming panel (bank summary,
 * equity curve, per-symbol trades, excursion analytics) but populated
 * from a single `/backtest/quiet` JSON response instead of a WebSocket
 * tick feed. The schemas of the embedded "Copy JSON" payloads match the
 * ones produced by the streaming panel so the user can compare runs.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Card,
  Group,
  Text,
  Badge,
  Button,
  Stack,
  Tabs,
  Table,
  ScrollArea,
  Center,
  Progress,
} from '@mantine/core';
import {
  createChart,
  CandlestickSeries,
  AreaSeries,
  CrosshairMode,
  createSeriesMarkers,
  type IChartApi,
  type UTCTimestamp,
} from 'lightweight-charts';
import {
  ExcursionAnalyticsCard,
  type ExcursionBars,
} from './ExcursionAnalyticsCard';
import {
  TradePlanTooltip,
  tradePlanMode,
  tradePlanSummary,
  type TradePlan,
} from './TradePlanTooltip';

const API = 'http://localhost:8000';

export interface QuietRunRequest {
  symbols: string[];
  start: string;
  end: string;
  htf: string;
  ltf: string;
  starting_capital: number;
  position_size: number;
  strategy_id: string;
  strategy_config: Record<string, unknown>;
  fee?: number;
  lookahead?: number;
  include_candles?: boolean;
}

interface QuietTrade {
  id: number;
  side: 'LONG' | 'SHORT';
  entry_time: string;
  entry_price: number;
  sl: number;
  tp: number;
  exit_time: string | null;
  exit_price: number | null;
  status: 'WON' | 'LOST' | null;
  pnl_pct: number | null;
  pnl_usdt: number | null;
  reason: string | null;
  mode?: string | null;
  plan?: TradePlan | null;
  partials: Array<{
    exit_time: string;
    exit_price: number;
    reason: string | null;
    fraction: number;
    pnl_pct: number;
    pnl_usdt: number;
  }>;
}

interface QuietPerSymbol {
  symbol: string;
  wins: number;
  losses: number;
  pnl: number;
  trades: QuietTrade[];
  candles?: {
    time: Array<number | string | null | undefined>;
    open: number[];
    high: number[];
    low: number[];
    close: number[];
  };
}

interface ExcursionTrade {
  id: number;
  side: 'LONG' | 'SHORT';
  entry_time: string;
  entry_price: number;
  mae_pct: number;
  mfe_pct: number;
  exit_pct: number;
  bars: number;
}

interface QuietResult {
  starting_capital: number;
  end_balance: number;
  pnl_usd: number;
  pnl_pct: number;
  peak_balance: number;
  max_drawdown_pct: number;
  max_drawdown_usd: number;
  equity_curve: {
    schema: string;
    points: Array<{ time: string | number | null | undefined; balance: number }>;
    [k: string]: unknown;
  };
  excursion: {
    schema: string;
    count: number;
    win_rate_pct: number;
    wins: number;
    losses: number;
    avg_mae_pct: number;
    avg_mfe_pct: number;
    avg_exit_pct: number;
    side_breakdown: { long: { count: number }; short: { count: number } };
    trades: ExcursionTrade[];
    [k: string]: unknown;
  };
  per_symbol: QuietPerSymbol[];
  symbols_with_errors: Record<string, string>;
  elapsed_ms: number;
  error?: string;
}

interface Props {
  request: QuietRunRequest | null;
  /** Increment to trigger a new run with the latest `request`. */
  runKey: number;
}

type CandleBar = {
  time: UTCTimestamp;
  open: number;
  high: number;
  low: number;
  close: number;
};

type Marker = {
  time: UTCTimestamp;
  position: 'aboveBar' | 'belowBar';
  color: string;
  shape: 'arrowUp' | 'arrowDown' | 'circle' | 'square';
  text: string;
};

const isFiniteNumber = (v: unknown): v is number =>
  typeof v === 'number' && Number.isFinite(v);

const normalizeEpochNumberToSeconds = (value: number): number => {
  const abs = Math.abs(value);

  // Around 2020-2030:
  // seconds ~= 1.7e9, milliseconds ~= 1.7e12,
  // microseconds ~= 1.7e15, nanoseconds ~= 1.7e18.
  if (abs >= 1e17) return Math.floor(value / 1_000_000_000);
  if (abs >= 1e14) return Math.floor(value / 1_000_000);
  if (abs >= 1e11) return Math.floor(value / 1_000);
  return Math.floor(value);
};

const toUnixSeconds = (value: string | number | null | undefined): number | null => {
  if (value == null) return null;

  if (typeof value === 'number') {
    if (!Number.isFinite(value)) return null;
    const seconds = normalizeEpochNumberToSeconds(value);
    return Number.isFinite(seconds) && seconds > 0 ? seconds : null;
  }

  const trimmed = String(value).trim();
  if (!trimmed) return null;

  // Numeric strings from backend/cache, e.g. "1737460800000".
  if (/^-?\d+(\.\d+)?$/.test(trimmed)) {
    const numeric = Number(trimmed);
    if (!Number.isFinite(numeric)) return null;
    const seconds = normalizeEpochNumberToSeconds(numeric);
    return Number.isFinite(seconds) && seconds > 0 ? seconds : null;
  }

  const ms = Date.parse(trimmed);
  if (!Number.isFinite(ms)) return null;
  const seconds = Math.floor(ms / 1000);
  return Number.isFinite(seconds) && seconds > 0 ? seconds : null;
};

const toUtcTimestamp = (value: string | number | null | undefined): UTCTimestamp | null => {
  const seconds = toUnixSeconds(value);
  return seconds == null ? null : (seconds as UTCTimestamp);
};

const isoToSec = (value: string | number | null | undefined): UTCTimestamp | null =>
  toUtcTimestamp(value);

const normalizeAscendingByTime = <T extends { time: UTCTimestamp }>(items: T[]): T[] => {
  const sorted = [...items]
    .filter(item => Number.isFinite(item.time as number))
    .sort((a, b) => (a.time as number) - (b.time as number));

  // lightweight-charts requires strictly ascending time. If duplicates appear
  // at shard boundaries, keep the latest item for that timestamp.
  const deduped: T[] = [];
  for (const item of sorted) {
    const last = deduped[deduped.length - 1];
    if (last && last.time === item.time) {
      deduped[deduped.length - 1] = item;
    } else {
      deduped.push(item);
    }
  }
  return deduped;
};

const buildEquityData = (points: QuietResult['equity_curve']['points']) => {
  const data = points
    .map(p => {
      const time = toUtcTimestamp(p.time);
      if (time == null || !Number.isFinite(p.balance)) return null;
      return { time, value: p.balance };
    })
    .filter((p): p is { time: UTCTimestamp; value: number } => p !== null);

  const sorted = normalizeAscendingByTime(data);

  // AreaSeries accepts equal-time deduped data. No artificial +1 second drift:
  // sorting/deduping is safer for comparing backend timestamps.
  return sorted;
};

const buildCandleBars = (candles: QuietPerSymbol['candles']): CandleBar[] => {
  if (!candles) return [];

  const n = Math.min(
    candles.time.length,
    candles.open.length,
    candles.high.length,
    candles.low.length,
    candles.close.length,
  );

  const bars: CandleBar[] = [];
  for (let i = 0; i < n; i++) {
    const time = toUtcTimestamp(candles.time[i]);
    const open = candles.open[i];
    const high = candles.high[i];
    const low = candles.low[i];
    const close = candles.close[i];

    if (
      time == null ||
      !isFiniteNumber(open) ||
      !isFiniteNumber(high) ||
      !isFiniteNumber(low) ||
      !isFiniteNumber(close)
    ) {
      continue;
    }

    bars.push({ time, open, high, low, close });
  }

  return normalizeAscendingByTime(bars);
};

const buildTradeMarkers = (trades: QuietTrade[]): Marker[] => {
  const markers: Marker[] = [];

  for (const t of trades) {
    const entryTime = isoToSec(t.entry_time);
    const isLong = t.side === 'LONG';

    if (entryTime != null && Number.isFinite(t.entry_price)) {
      markers.push({
        time: entryTime,
        position: isLong ? 'belowBar' : 'aboveBar',
        color: isLong ? '#26a69a' : '#ef5350',
        shape: isLong ? 'arrowUp' : 'arrowDown',
        text: `${t.side} ${tradePlanMode(t)} @${t.entry_price.toFixed(2)}`,
      });
    }

    for (const p of t.partials) {
      const partialTime = isoToSec(p.exit_time);
      if (partialTime == null) continue;
      markers.push({
        time: partialTime,
        position: isLong ? 'aboveBar' : 'belowBar',
        color: '#ffb300',
        shape: 'square',
        text: `PARTIAL ${(p.fraction * 100).toFixed(0)}% ${p.pnl_pct.toFixed(2)}%`,
      });
    }

    const exitTime = isoToSec(t.exit_time);
    if (exitTime != null && t.status && t.pnl_pct != null) {
      markers.push({
        time: exitTime,
        position: isLong ? 'aboveBar' : 'belowBar',
        color: t.status === 'WON' ? '#4caf50' : '#f44336',
        shape: 'circle',
        text: `${t.status} ${t.pnl_pct.toFixed(2)}%`,
      });
    }
  }

  return normalizeAscendingByTime(markers);
};

export default function BacktestQuietPanel({ request, runKey }: Props) {
  const [status, setStatus] = useState<
    'idle' | 'running' | 'done' | 'error' | 'cancelled'
  >('idle');
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<QuietResult | null>(null);
  const [activeSym, setActiveSym] = useState<string | null>(null);
  const [lookahead, setLookahead] = useState<number>(5);
  const [progress, setProgress] = useState<{
    phase: 'prep' | 'compute' | 'done';
    pct: number;
    progress: number;
    total: number;
    elapsedMs: number;
  }>({ phase: 'prep', pct: 0, progress: 0, total: 0, elapsedMs: 0 });
  const jobIdRef = useRef<string | null>(null);

  const cancelJob = () => {
    const jid = jobIdRef.current;
    if (!jid) return;
    fetch(`${API}/backtest/quiet/jobs/${jid}`, { method: 'DELETE' }).catch(
      () => {},
    );
  };

  // Run on every runKey bump.
  useEffect(() => {
    if (!runKey || !request) return;
    let aborted = false;
    setStatus('running');
    setError(null);
    setResult(null);
    setActiveSym(null);
    setProgress({ phase: 'prep', pct: 0, progress: 0, total: 0, elapsedMs: 0 });
    jobIdRef.current = null;
    const t0 = performance.now();

    const poll = async (jobId: string): Promise<void> => {
      let consecutiveFailures = 0;
      const MAX_FAILURES = 30;
      while (!aborted) {
        let r: Response;
        try {
          r = await fetch(`${API}/backtest/quiet/jobs/${jobId}`);
        } catch (err) {
          consecutiveFailures += 1;
          if (consecutiveFailures > MAX_FAILURES) throw err;
          await new Promise(res => setTimeout(res, 500));
          continue;
        }
        if (!r.ok) {
          if (r.status >= 500 && consecutiveFailures < MAX_FAILURES) {
            consecutiveFailures += 1;
            await new Promise(res => setTimeout(res, 500));
            continue;
          }
          throw new Error(`status ${r.status}`);
        }
        consecutiveFailures = 0;
        const j = await r.json();
        setProgress({
          phase: j.phase,
          pct: j.progress_pct ?? 0,
          progress: j.progress ?? 0,
          total: j.total ?? 0,
          elapsedMs: j.elapsed_ms ?? 0,
        });
        if (j.status === 'done' || j.status === 'cancelled' || j.status === 'error') {
          if (aborted) return;
          if (j.status === 'error') {
            setStatus('error');
            setError(j.error ?? 'Job failed');
            return;
          }
          const d: QuietResult | null = j.result;
          if (!d) {
            setStatus('error');
            setError('Empty result');
            return;
          }
          if (d.error) {
            setStatus('error');
            setError(d.error);
            setResult(d);
            return;
          }
          setResult(d);
          setActiveSym(d.per_symbol[0]?.symbol ?? null);
          setStatus(j.status === 'cancelled' ? 'cancelled' : 'done');
          // eslint-disable-next-line no-console
          console.info(
            `[quiet] backend ${d.elapsed_ms}ms · roundtrip ${(
              performance.now() - t0
            ).toFixed(0)}ms · ${j.status}`,
          );
          return;
        }
        await new Promise(res => setTimeout(res, 200));
      }
    };

    fetch(`${API}/backtest/quiet/jobs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    })
      .then(async r => {
        if (r.ok) return r;
        if (r.status >= 500) {
          for (let i = 0; i < 10 && !aborted; i++) {
            await new Promise(res => setTimeout(res, 500));
            const r2 = await fetch(`${API}/backtest/quiet/jobs`, {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify(request),
            });
            if (r2.ok) return r2;
          }
        }
        return r;
      })
      .then(r => r.json())
      .then(j => {
        if (aborted) return;
        if (!j.job_id) throw new Error(j.error ?? 'No job id');
        jobIdRef.current = j.job_id;
        return poll(j.job_id);
      })
      .catch(err => {
        if (aborted) return;
        setStatus('error');
        setError(String(err));
      });
    return () => {
      aborted = true;
      const jid = jobIdRef.current;
      if (jid) {
        fetch(`${API}/backtest/quiet/jobs/${jid}`, { method: 'DELETE' }).catch(
          () => {},
        );
      }
    };
  }, [runKey, request]);

  // Equity curve chart.
  const equityRef = useRef<HTMLDivElement | null>(null);
  const equityChartRef = useRef<IChartApi | null>(null);
  useEffect(() => {
    if (!result || !equityRef.current) return;
    if (equityChartRef.current) {
      equityChartRef.current.remove();
      equityChartRef.current = null;
    }
    const chart = createChart(equityRef.current, {
      height: 220,
      layout: {
        background: { color: 'transparent' },
        textColor: '#999',
      },
      grid: {
        vertLines: { color: 'rgba(255,255,255,0.05)' },
        horzLines: { color: 'rgba(255,255,255,0.05)' },
      },
      timeScale: { timeVisible: true, secondsVisible: false },
      rightPriceScale: { borderVisible: false },
      crosshair: { mode: CrosshairMode.Normal },
    });
    const series = chart.addSeries(AreaSeries, {
      lineColor: '#26a69a',
      topColor: 'rgba(38,166,154,0.4)',
      bottomColor: 'rgba(38,166,154,0.05)',
      lineWidth: 2,
    });

    const data = buildEquityData(result.equity_curve.points);
    series.setData(data);
    chart.timeScale().fitContent();
    equityChartRef.current = chart;
    return () => {
      chart.remove();
      equityChartRef.current = null;
    };
  }, [result]);

  // Per-symbol candlestick chart (built from response candles array).
  const candleRef = useRef<HTMLDivElement | null>(null);
  const candleChartRef = useRef<IChartApi | null>(null);
  useEffect(() => {
    if (!result || !activeSym || !candleRef.current) return;
    const sym = result.per_symbol.find(s => s.symbol === activeSym);
    if (!sym?.candles) {
      if (candleChartRef.current) {
        candleChartRef.current.remove();
        candleChartRef.current = null;
      }
      return;
    }
    if (candleChartRef.current) {
      candleChartRef.current.remove();
      candleChartRef.current = null;
    }
    const chart = createChart(candleRef.current, {
      height: 360,
      layout: {
        background: { color: 'transparent' },
        textColor: '#999',
      },
      grid: {
        vertLines: { color: 'rgba(255,255,255,0.05)' },
        horzLines: { color: 'rgba(255,255,255,0.05)' },
      },
      timeScale: { timeVisible: true, secondsVisible: false },
      rightPriceScale: { borderVisible: false },
      crosshair: { mode: CrosshairMode.Normal },
    });
    const series = chart.addSeries(CandlestickSeries, {
      upColor: '#26a69a',
      downColor: '#ef5350',
      borderVisible: false,
      wickUpColor: '#26a69a',
      wickDownColor: '#ef5350',
    });

    const bars = buildCandleBars(sym.candles);
    series.setData(bars);

    const markers = buildTradeMarkers(sym.trades);
    createSeriesMarkers(series, markers);

    chart.timeScale().fitContent();
    candleChartRef.current = chart;
    return () => {
      chart.remove();
      candleChartRef.current = null;
    };
  }, [result, activeSym]);

  const totals = useMemo(() => {
    if (!result) return null;
    let wins = 0;
    let losses = 0;
    let trades = 0;
    for (const s of result.per_symbol) {
      wins += s.wins;
      losses += s.losses;
      trades += s.trades.length;
    }
    const wr = wins + losses > 0 ? (wins / (wins + losses)) * 100 : 0;
    return { wins, losses, trades, wr };
  }, [result]);

  if (!runKey) {
    return (
      <Center mih={200}>
        <Text c="dimmed" size="sm">
          Click "Run quiet" to compute a backtest server-side.
        </Text>
      </Center>
    );
  }

  if (status === 'running') {
    const phaseLabel =
      progress.phase === 'prep'
        ? 'Loading & preparing data…'
        : progress.phase === 'compute'
        ? `Computing bars · ${progress.progress}/${progress.total}`
        : 'Finishing up…';
    return (
      <Center mih={220}>
        <Stack align="center" gap="xs" w="100%" maw={420}>
          <Text fw={500}>Running quiet backtest…</Text>
          <Text size="sm" c="dimmed">
            {phaseLabel}
          </Text>
          <Progress
            value={progress.pct}
            striped
            animated
            w="100%"
            color={progress.phase === 'prep' ? 'cyan' : 'teal'}
          />
          <Group gap="xs">
            <Badge size="xs" variant="light">
              {progress.phase.toUpperCase()}
            </Badge>
            <Badge size="xs" variant="light">
              {progress.pct.toFixed(1)}%
            </Badge>
            <Badge size="xs" variant="light">
              {progress.elapsedMs} ms
            </Badge>
          </Group>
          <Button
            color="red"
            variant="light"
            size="xs"
            mt="xs"
            onClick={cancelJob}
          >
            Cancel
          </Button>
        </Stack>
      </Center>
    );
  }

  if (status === 'error' || result?.error) {
    const errs = result?.symbols_with_errors ?? {};
    return (
      <Stack>
        <Text c="red" fw={500}>
          {error ?? result?.error}
        </Text>
        {Object.entries(errs).map(([sym, msg]) => (
          <Text key={sym} size="sm" c="dimmed">
            {sym}: {msg as string}
          </Text>
        ))}
      </Stack>
    );
  }

  if (!result || !totals) return null;

  const activeSymData = result.per_symbol.find(s => s.symbol === activeSym);

  const activeBars: ExcursionBars = new Map();
  const activeCandleBars = buildCandleBars(activeSymData?.candles);
  for (const bar of activeCandleBars) {
    activeBars.set(bar.time as unknown as number, bar);
  }

  return (
    <Stack gap="md">
      {/* Bank summary */}
      <Group gap="xs" wrap="wrap">
        <Badge color={status === 'cancelled' ? 'orange' : 'green'} variant="light">
          {status === 'cancelled' ? 'CANCELLED' : 'DONE'} · {result.elapsed_ms} ms
        </Badge>
        <Badge color="green">BANK ${result.end_balance.toFixed(2)}</Badge>
        <Badge
          color={result.pnl_usd >= 0 ? 'green' : 'red'}
          variant="filled"
        >
          {result.pnl_usd >= 0 ? '+' : ''}${result.pnl_usd.toFixed(2)} ({result.pnl_pct.toFixed(2)}%)
        </Badge>
        <Badge color="orange" variant="light">
          MAX DD {result.max_drawdown_pct.toFixed(2)}% / ${result.max_drawdown_usd.toFixed(2)}
        </Badge>
        <Badge color="violet" variant="light">
          PEAK ${result.peak_balance.toFixed(2)}
        </Badge>
        <Badge color="green">{totals.wins} W</Badge>
        <Badge color="red">{totals.losses} L</Badge>
        <Badge color="violet">{totals.wr.toFixed(0)}% WR</Badge>
        <Badge variant="light">{totals.trades} TRADES</Badge>
        <Badge variant="light">
          {result.per_symbol.length} SYMBOLS · ${(
            result.starting_capital
          ).toFixed(0)} START
        </Badge>
      </Group>

      {/* Equity curve */}
      <Card withBorder p="md" radius="md">
        <Group justify="space-between" mb="xs">
          <Group gap="xs">
            <Text fw={600}>Equity curve</Text>
            <Badge size="xs" color="green">DONE</Badge>
            <Badge size="xs" variant="light">
              {result.equity_curve.points.length} PTS
            </Badge>
          </Group>
          <Button
            size="compact-xs"
            variant="light"
            onClick={() =>
              navigator.clipboard.writeText(
                JSON.stringify(
                  {
                    ...result.equity_curve,
                    generated_at: new Date().toISOString(),
                  },
                  null,
                  2,
                ),
              )
            }
          >
            Copy JSON
          </Button>
        </Group>
        <div ref={equityRef} style={{ width: '100%', height: 220 }} />
      </Card>

      {/* Per-symbol tabs: candles + trades */}
      <Card withBorder p="md" radius="md">
        <Tabs value={activeSym} onChange={setActiveSym}>
          <Tabs.List>
            {result.per_symbol.map(s => (
              <Tabs.Tab
                key={s.symbol}
                value={s.symbol}
                rightSection={
                  <Badge
                    size="xs"
                    color={s.pnl >= 0 ? 'green' : 'red'}
                    variant="light"
                  >
                    {s.pnl >= 0 ? '+' : ''}${s.pnl.toFixed(0)}
                  </Badge>
                }
              >
                {s.symbol}
              </Tabs.Tab>
            ))}
          </Tabs.List>
        </Tabs>

        {activeSymData && (
          <Stack gap="xs" mt="md">
            <Group gap="xs">
              <Badge color={activeSymData.pnl >= 0 ? 'green' : 'red'}>
                P&L {activeSymData.pnl >= 0 ? '+' : ''}${activeSymData.pnl.toFixed(2)}
              </Badge>
              <Badge color="green">{activeSymData.wins} W</Badge>
              <Badge color="red">{activeSymData.losses} L</Badge>
              <Badge variant="light">
                {activeSymData.trades.length} TRADES
              </Badge>
            </Group>
            <div ref={candleRef} style={{ width: '100%', height: 360 }} />
            <Text size="sm" fw={600} mt="xs">
              Trades ({activeSymData.trades.length})
            </Text>
            <ScrollArea.Autosize mah={300}>
              <Table fz="xs" striped highlightOnHover>
                <Table.Thead>
                  <Table.Tr>
                    <Table.Th>#</Table.Th>
                    <Table.Th>Side</Table.Th>
                    <Table.Th>Entry</Table.Th>
                    <Table.Th>Exit</Table.Th>
                    <Table.Th>P&L %</Table.Th>
                    <Table.Th>Status</Table.Th>
                    <Table.Th>Reason</Table.Th>
                    <Table.Th>Plan</Table.Th>
                    <Table.Th>Partials</Table.Th>
                  </Table.Tr>
                </Table.Thead>
                <Table.Tbody>
                  {activeSymData.trades.map(t => (
                    <Table.Tr key={t.id}>
                      <Table.Td>{t.id}</Table.Td>
                      <Table.Td>
                        <Badge
                          size="xs"
                          color={t.side === 'LONG' ? 'green' : 'red'}
                          variant="light"
                        >
                          {t.side}
                        </Badge>
                      </Table.Td>
                      <Table.Td>{t.entry_price.toFixed(2)}</Table.Td>
                      <Table.Td>
                        {t.exit_price != null ? t.exit_price.toFixed(2) : '—'}
                      </Table.Td>
                      <Table.Td
                        c={t.pnl_pct != null && t.pnl_pct >= 0 ? 'teal' : 'red'}
                      >
                        {t.pnl_pct != null ? t.pnl_pct.toFixed(2) : '—'}
                      </Table.Td>
                      <Table.Td>
                        {t.status ? (
                          <Badge
                            size="xs"
                            color={t.status === 'WON' ? 'green' : 'red'}
                          >
                            {t.status}
                          </Badge>
                        ) : (
                          '—'
                        )}
                      </Table.Td>
                      <Table.Td>{t.reason ?? '—'}</Table.Td>
                      <Table.Td>
                        <TradePlanTooltip trade={t}>
                          <Badge size="xs" variant="light" color="indigo">
                            {tradePlanSummary(t)}
                          </Badge>
                        </TradePlanTooltip>
                      </Table.Td>
                      <Table.Td>{t.partials.length}</Table.Td>
                    </Table.Tr>
                  ))}
                </Table.Tbody>
              </Table>
            </ScrollArea.Autosize>
            <ExcursionAnalyticsCard
              trades={activeSymData.trades}
              bars={activeBars}
              lookahead={lookahead}
              onLookaheadChange={setLookahead}
              runDone={status === 'done' || status === 'cancelled'}
            />
          </Stack>
        )}
      </Card>
    </Stack>
  );
}
