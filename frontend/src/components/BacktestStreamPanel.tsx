import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Card,
  Group,
  Text,
  Badge,
  Button,
  Slider,
  NumberInput,
  Stack,
  Table,
  ScrollArea,
  Tabs,
  Checkbox,
  Switch,
} from '@mantine/core';
import {
  createChart,
  CandlestickSeries,
  CrosshairMode,
  createSeriesMarkers,
  type IChartApi,
  type ISeriesApi,
  type ISeriesMarkersPluginApi,
  type UTCTimestamp,
} from 'lightweight-charts';
import { ExcursionAnalyticsCard } from './ExcursionAnalyticsCard';
import {
  TradePlanTooltip,
  tradePlanMode,
  tradePlanSummary,
  type TradePlan,
} from './TradePlanTooltip';

const WS_URL =
  (import.meta.env.VITE_API_URL?.replace('http', 'ws') ?? 'ws://localhost:8000') +
  '/backtest/stream';

interface Props {
  symbols: string[]; // e.g. ["BTC/USDT", "ETH/USDT"]
  start: string;
  end: string;
  htf: string;
  ltf: string;
  capital: number;
  positionSize: number;
  strategyId: string;
  /** User-set overrides for the chosen strategy's declared params. */
  strategyConfig?: Record<string, unknown>;
  /** When this changes, a new run starts. */
  runKey: number;
}

interface Trade {
  id: number;
  side: 'LONG' | 'SHORT';
  entry_time: string;
  entry_price: number;
  sl: number;
  tp: number;
  mode?: string | null;
  plan?: TradePlan | null;
  exit_time?: string;
  exit_price?: number;
  status?: 'WON' | 'LOST';
  pnl_pct?: number;
}

type CandleBar = {
  time: UTCTimestamp;
  open: number;
  high: number;
  low: number;
  close: number;
};

interface SymbolView {
  symbol: string;
  display: string;
  containerRef: { current: HTMLDivElement | null };
  chartRef: { current: IChartApi | null };
  seriesRef: { current: ISeriesApi<'Candlestick'> | null };
  markersRef: { current: ISeriesMarkersPluginApi<UTCTimestamp> | null };
  /** Markers grouped by trade id so we can toggle visibility per-trade. */
  tradeMarkersRef: { current: Map<number, any[]> };
  tradesRef: { current: Trade[] };
  /** Full bar history keyed by UTC seconds. Used to refill the chart on
   *  scroll without re-streaming. */
  allBarsRef: {
    current: Map<number, CandleBar>;
  };
  /** Latest candle being mounted from streamed price events. */
  lastCandleTimeRef: { current: number | null };
  /** Earliest bar time currently rendered in the chart (for window mgmt). */
  windowStartRef: { current: number | null };
}

const isoToSec = (s: string) => Math.floor(new Date(s).getTime() / 1000) as UTCTimestamp;
const toCanonical = (s: string) => {
  const upper = s.trim().toUpperCase();
  if (upper.startsWith('FX:')) return `FX_${upper.slice(3).replace('/', '').replace('-', '')}`;
  if (upper.startsWith('FX_')) return `FX_${upper.slice(3).replace('/', '').replace('-', '')}`;
  return upper.replace('/', '');
};

/** Default window length in days (user can override via UI). */
const DEFAULT_WINDOW_DAYS = 60;
/** When user scrolls left past the rendered window, expand by this much. */
const WINDOW_EXPAND_SECONDS = 30 * 24 * 60 * 60;

/** Materialise a sorted slice of `allBarsRef` strictly after `fromSec`. */
function bucketSlice(
  bars: Map<number, CandleBar>,
  fromSec: number,
) {
  const out: CandleBar[] = [];
  for (const [t, b] of bars) {
    if (t >= fromSec) out.push(b);
  }
  out.sort((a, b) => (a.time as number) - (b.time as number));
  return out;
}

function mountPriceEvent(msg: any, view: SymbolView): CandleBar | null {
  const event = msg.event ?? msg.sub ?? msg.bar;
  if (!event) return null;

  const candleTime =
    event.candle_time ?? msg.candle_time ?? msg.candle?.time ?? msg.bar?.time;
  if (typeof candleTime !== 'number') return null;

  // Late events for already-mounted past candles are disposable. The backend
  // streams in order, but this keeps the chart sane after reconnects/races.
  const lastCandleTime = view.lastCandleTimeRef.current;
  if (lastCandleTime != null && candleTime < lastCandleTime) return null;

  const close = Number(event.price ?? event.c);
  const open = Number(event.o ?? close);
  const high = Number(event.h ?? close);
  const low = Number(event.l ?? close);
  if (![open, high, low, close].every(Number.isFinite)) return null;

  const existing = view.allBarsRef.current.get(candleTime);
  const bar: CandleBar = existing
    ? {
        time: candleTime as UTCTimestamp,
        open: existing.open,
        high: Math.max(existing.high, high, open, close),
        low: Math.min(existing.low, low, open, close),
        close,
      }
    : {
        time: candleTime as UTCTimestamp,
        open,
        high: Math.max(open, high, low, close),
        low: Math.min(open, high, low, close),
        close,
      };

  view.allBarsRef.current.set(candleTime, bar);
  view.lastCandleTimeRef.current = candleTime;
  return bar;
}

function normalizeTickPayload(raw: any, symbols?: string[]) {
  if (!Array.isArray(raw)) return raw;

  const [
    symbolRef,
    i,
    k,
    isLast,
    candleTime,
    eventTime,
    price,
    volume,
    update,
  ] = raw;
  const symbol =
    typeof symbolRef === 'number' ? symbols?.[symbolRef] : String(symbolRef);

  return {
    ...(update ?? {}),
    symbol,
    i,
    k,
    is_last: Boolean(isLast),
    candle_time: candleTime,
    event: {
      source: 'price_event',
      time: eventTime,
      candle_time: candleTime,
      price,
      v: volume,
    },
  };
}

export default function BacktestStreamPanel({
  symbols: rawSymbols,
  start,
  end,
  htf,
  ltf,
  capital,
  positionSize,
  strategyId,
  strategyConfig,
  runKey,
}: Props) {
  const symbolList = useMemo(
    () =>
      rawSymbols.map(s => ({
        symbol: toCanonical(s),
        display: s,
      })),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [rawSymbols.join(',')],
  );

  const viewsRef = useRef<Map<string, SymbolView>>(new Map());
  // Build views map when symbols change.
  useMemo(() => {
    const map = new Map<string, SymbolView>();
    for (const s of symbolList) {
      const existing = viewsRef.current.get(s.symbol);
      if (existing) {
        existing.display = s.display;
        map.set(s.symbol, existing);
      } else {
        map.set(s.symbol, {
          symbol: s.symbol,
          display: s.display,
          containerRef: { current: null },
          chartRef: { current: null },
          seriesRef: { current: null },
          markersRef: { current: null },
          tradeMarkersRef: { current: new Map() },
          tradesRef: { current: [] },
          allBarsRef: { current: new Map() },
          lastCandleTimeRef: { current: null },
          windowStartRef: { current: null },
        });
      }
    }
    // Remove views for symbols no longer present.
    for (const [k, v] of viewsRef.current.entries()) {
      if (!map.has(k)) {
        v.chartRef.current?.remove();
      }
    }
    viewsRef.current = map;
    return map;
  }, [symbolList]);

  const wsRef = useRef<WebSocket | null>(null);
  const [activeTab, setActiveTab] = useState<string | null>(
    symbolList[0]?.symbol ?? null,
  );
  const [speed, setSpeed] = useState(50_000);
  const [paused, setPaused] = useState(false);
  const [windowEnabled, setWindowEnabled] = useState(true);
  const [windowDays, setWindowDays] = useState(DEFAULT_WINDOW_DAYS);
  /** N bars to look ahead from each entry for the excursion analytics. */
  const [lookahead, setLookahead] = useState(5);
  const windowEnabledRef = useRef(windowEnabled);
  const windowSecondsRef = useRef(windowDays * 24 * 60 * 60);
  useEffect(() => {
    windowEnabledRef.current = windowEnabled;
    windowSecondsRef.current = Math.max(1, windowDays) * 24 * 60 * 60;
    // When toggling or changing length, redraw each chart from the in-memory
    // buffer so the user immediately sees the requested slice.
    for (const view of viewsRef.current.values()) {
      if (!view.seriesRef.current) continue;
      const bars = Array.from(view.allBarsRef.current.values()).sort(
        (a, b) => (a.time as number) - (b.time as number),
      );
      if (bars.length === 0) continue;
      if (windowEnabled) {
        const latest = bars[bars.length - 1].time as number;
        const cutoff = latest - windowSecondsRef.current;
        const slice = bars.filter(b => (b.time as number) >= cutoff);
        view.seriesRef.current.setData(slice);
        view.windowStartRef.current = cutoff;
      } else {
        view.seriesRef.current.setData(bars);
        view.windowStartRef.current = bars[0].time as number;
      }
      refreshMarkers(view, hiddenTrades[view.symbol] ?? new Set());
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [windowEnabled, windowDays]);
  const [status, setStatus] = useState<
    'idle' | 'connecting' | 'streaming' | 'done' | 'error'
  >('idle');
  const [progress, setProgress] = useState({ i: 0, total: 0 });
  const [stats, setStats] = useState<
    Record<string, { wins: number; losses: number; pnl: number; trades: Trade[] }>
  >({});
  const [bank, setBank] = useState({
    balance: capital,
    locked: 0,
    free: capital,
  });
  /** Time-stamped balance history used to render the equity curve. */
  const [equityHistory, setEquityHistory] = useState<
    { t: number; balance: number }[]
  >([]);
  const lastEquityRef = useRef<number>(capital);
  /**
   * Monotonic upper bound of bar timestamps seen across all symbols. Ticks
   * arrive interleaved (BTC 12:00 → ETH 11:00 → BNB 10:00 → ...) so we
   * cannot use the raw bar time for the equity-curve x-axis or the line
   * goes backwards. We instead pin each new sample to max(seen_times),
   * which makes the curve a strictly-monotonic walk.
   */
  const lastEquityTimeRef = useRef<number>(0);
  const [error, setError] = useState<string | null>(null);
  /** Hidden trade ids, per symbol. A trade is visible by default. */
  const [hiddenTrades, setHiddenTrades] = useState<Record<string, Set<number>>>(
    {},
  );

  /** Re-publish markers for `view`, filtered by the per-symbol hidden set. */
  const refreshMarkers = (view: SymbolView, hidden: Set<number>) => {
    const flat: any[] = [];
    for (const [tradeId, markers] of view.tradeMarkersRef.current.entries()) {
      if (hidden.has(tradeId)) continue;
      flat.push(...markers);
    }
    flat.sort((a, b) => (a.time as number) - (b.time as number));
    view.markersRef.current?.setMarkers(flat);
  };

  const toggleTradeVisible = (symbol: string, tradeId: number) => {
    setHiddenTrades(prev => {
      const next = { ...prev };
      const set = new Set(next[symbol] ?? []);
      if (set.has(tradeId)) set.delete(tradeId);
      else set.add(tradeId);
      next[symbol] = set;
      const view = viewsRef.current.get(symbol);
      if (view) refreshMarkers(view, set);
      return next;
    });
  };

  /** Bulk show/hide all trades of a symbol. */
  const setAllTradesVisible = (symbol: string, visible: boolean) => {
    setHiddenTrades(prev => {
      const next = { ...prev };
      const view = viewsRef.current.get(symbol);
      const allIds = view ? Array.from(view.tradeMarkersRef.current.keys()) : [];
      const set = visible ? new Set<number>() : new Set<number>(allIds);
      next[symbol] = set;
      if (view) refreshMarkers(view, set);
      return next;
    });
  };

  useEffect(() => {
    if (!activeTab && symbolList[0]) setActiveTab(symbolList[0].symbol);
    if (activeTab && !symbolList.some(s => s.symbol === activeTab)) {
      setActiveTab(symbolList[0]?.symbol ?? null);
    }
  }, [symbolList, activeTab]);

  // Setup charts whenever the symbol set or active tab changes (so newly mounted
  // tab containers get charts attached).
  useEffect(() => {
    const id = setTimeout(() => {
      for (const view of viewsRef.current.values()) {
        if (!view.containerRef.current || view.chartRef.current) continue;
        const chart = createChart(view.containerRef.current, {
          autoSize: true,
          layout: { background: { color: 'transparent' }, textColor: '#aaa' },
          grid: {
            vertLines: { color: 'rgba(255,255,255,0.05)' },
            horzLines: { color: 'rgba(255,255,255,0.05)' },
          },
          crosshair: { mode: CrosshairMode.Normal },
          timeScale: { timeVisible: true, secondsVisible: false, borderColor: '#333' },
          rightPriceScale: { borderColor: '#333' },
        });
        const series = chart.addSeries(CandlestickSeries, {
          upColor: '#26a69a',
          downColor: '#ef5350',
          wickUpColor: '#26a69a',
          wickDownColor: '#ef5350',
          borderVisible: false,
        });
        view.chartRef.current = chart;
        view.seriesRef.current = series;
        view.markersRef.current = createSeriesMarkers(series, []);

        // When the user scrolls/pans the time scale, expand the rendered
        // window from the in-memory buffer so older bars come into view
        // without us having to keep them all attached to the chart.
        const capturedView = view;
        chart.timeScale().subscribeVisibleTimeRangeChange(range => {
          if (!range) return;
          if (!windowEnabledRef.current) return;
          const fromSec = Number(range.from);
          const start = capturedView.windowStartRef.current;
          if (start == null) return;
          if (fromSec < start) {
            const newStart = Math.min(start, fromSec) - WINDOW_EXPAND_SECONDS;
            const slice = bucketSlice(capturedView.allBarsRef.current, newStart);
            capturedView.seriesRef.current?.setData(slice);
            capturedView.windowStartRef.current = newStart;
            // Re-publish markers so they stay in sync with the new range.
            refreshMarkers(
              capturedView,
              hiddenTrades[capturedView.symbol] ?? new Set(),
            );
          }
        });
      }
    }, 0);
    return () => clearTimeout(id);
  }, [symbolList, activeTab]);

  // Cleanup all charts on unmount.
  useEffect(() => {
    return () => {
      for (const v of viewsRef.current.values()) {
        v.chartRef.current?.remove();
        v.chartRef.current = null;
        v.seriesRef.current = null;
        v.markersRef.current = null;
      }
    };
  }, []);

  // Send speed/pause changes to backend. Slider value 0 means "stop" — we
  // pause the stream; any positive value resumes and sets the tick rate.
  useEffect(() => {
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    if (speed <= 0) {
      ws.send(JSON.stringify({ cmd: 'pause', value: true }));
    } else {
      ws.send(JSON.stringify({ cmd: 'pause', value: paused }));
      ws.send(JSON.stringify({ cmd: 'speed', value: speed }));
    }
  }, [speed]);
  useEffect(() => {
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    ws.send(JSON.stringify({ cmd: 'pause', value: paused }));
  }, [paused]);

  // Run lifecycle.
  useEffect(() => {
    if (!runKey || symbolList.length === 0) return;
    setStatus('connecting');
    setError(null);
    setProgress({ i: 0, total: 0 });
    const initStats: Record<string, any> = {};
    for (const s of symbolList) {
      initStats[s.symbol] = { wins: 0, losses: 0, pnl: 0, trades: [] };
    }
    setStats(initStats);
    setBank({ balance: capital, locked: 0, free: capital });
    setEquityHistory([]);
    lastEquityRef.current = capital;
    lastEquityTimeRef.current = 0;
    for (const v of viewsRef.current.values()) {
      v.tradeMarkersRef.current = new Map();
      v.tradesRef.current = [];
      v.allBarsRef.current = new Map();
      v.lastCandleTimeRef.current = null;
      v.windowStartRef.current = null;
      v.seriesRef.current?.setData([]);
      v.markersRef.current?.setMarkers([]);
    }
    setHiddenTrades({});

    const ws = new WebSocket(WS_URL);
    wsRef.current = ws;

    ws.onopen = () => {
      ws.send(
        JSON.stringify({
          symbols: symbolList.map(s => s.symbol),
          start,
          end,
          htf,
          ltf,
          starting_capital: capital,
          position_size: positionSize,
          strategy_id: strategyId,
          strategy_config: strategyConfig ?? {},
          speed,
        }),
      );
    };

    ws.onmessage = ev => {
      const msg = JSON.parse(ev.data);

      const renderMountedBar = (symbol: string, view: SymbolView, bar: CandleBar) => {
        const t = bar.time as number;

        if (view.windowStartRef.current == null) {
          view.windowStartRef.current = t;
        }
        if (!windowEnabledRef.current) {
          view.seriesRef.current?.update(bar);
          return;
        }

        const cutoff = t - windowSecondsRef.current;
        if (view.windowStartRef.current < cutoff) {
          const slice = bucketSlice(view.allBarsRef.current, cutoff);
          view.seriesRef.current?.setData(slice);
          view.windowStartRef.current = cutoff;
          refreshMarkers(view, hiddenTrades[symbol] ?? new Set());
        } else {
          view.seriesRef.current?.update(bar);
        }
      };

      const renderMountedBars = (
        symbol: string,
        view: SymbolView,
        bars: CandleBar[],
      ) => {
        if (bars.length === 0) return;

        const firstT = bars[0].time as number;
        const lastT = bars[bars.length - 1].time as number;
        if (view.windowStartRef.current == null) {
          view.windowStartRef.current = firstT;
        }

        if (!windowEnabledRef.current) {
          for (const bar of bars) view.seriesRef.current?.update(bar);
          return;
        }

        const cutoff = lastT - windowSecondsRef.current;
        if (view.windowStartRef.current < cutoff) {
          const slice = bucketSlice(view.allBarsRef.current, cutoff);
          view.seriesRef.current?.setData(slice);
          view.windowStartRef.current = cutoff;
          refreshMarkers(view, hiddenTrades[symbol] ?? new Set());
          return;
        }

        for (const bar of bars) view.seriesRef.current?.update(bar);
      };

      const processTicks = (
        ticks: any[],
        renderEach: boolean,
        batchSymbols?: string[],
      ) => {
        const mountedBars = new Map<
          string,
          { view: SymbolView; bars: Map<number, CandleBar> }
        >();
        const statsPatch: Record<
          string,
          { wins: number; losses: number; pnl: number; trades: Trade[] }
        > = {};
        const markerSymbols = new Set<string>();
        let bankPatch: { balance: number; locked: number; free: number } | null = null;
        let maxProgressI: number | null = null;
        const equityPoints: { t: number; balance: number }[] = [];

        for (const rawTick of ticks) {
          const tick = normalizeTickPayload(rawTick, batchSymbols);
          if (!tick?.symbol) continue;

          const view = viewsRef.current.get(tick.symbol);
          if (view?.seriesRef.current) {
            try {
              const bar = mountPriceEvent(tick, view);
              if (bar) {
                if (renderEach) {
                  renderMountedBar(tick.symbol, view, bar);
                } else {
                  let bucket = mountedBars.get(tick.symbol);
                  if (!bucket) {
                    bucket = { view, bars: new Map<number, CandleBar>() };
                    mountedBars.set(tick.symbol, bucket);
                  }
                  bucket.bars.set(bar.time as number, bar);
                }
              }
            } catch {
              /* ignore malformed price event */
            }
          }

          if (tick.open_trade && view) {
            const t = tick.open_trade as Trade;
            view.tradesRef.current = [...view.tradesRef.current, t];
            const isLong = t.side === 'LONG';
            const entryMarker = {
              time: isoToSec(t.entry_time),
              position: isLong ? 'belowBar' : 'aboveBar',
              color: isLong ? '#26a69a' : '#ef5350',
              shape: isLong ? 'arrowUp' : 'arrowDown',
              text: `${t.side} ${tradePlanMode(t)} @${t.entry_price.toFixed(4)}`,
            };
            view.tradeMarkersRef.current.set(t.id, [entryMarker]);
            markerSymbols.add(tick.symbol);
          }

          if (tick.close_trade && view) {
            const c = tick.close_trade;
            view.tradesRef.current = view.tradesRef.current.map(t =>
              t.id === c.id
                ? {
                    ...t,
                    exit_time: c.exit_time,
                    exit_price: c.exit_price,
                    status: c.status,
                    pnl_pct: c.pnl_pct,
                  }
                : t,
            );
            const isLong = c.side === 'LONG';
            const exitMarker = {
              time: isoToSec(c.exit_time),
              position: isLong ? 'aboveBar' : 'belowBar',
              color: c.status === 'WON' ? '#4caf50' : '#f44336',
              shape: 'circle',
              text: `${c.status} ${c.pnl_pct.toFixed(2)}%`,
            };
            const existing = view.tradeMarkersRef.current.get(c.id) ?? [];
            view.tradeMarkersRef.current.set(c.id, [...existing, exitMarker]);
            markerSymbols.add(tick.symbol);
          }

          if (tick.partial_close && view) {
            const p = tick.partial_close as {
              id: number;
              side: 'LONG' | 'SHORT';
              exit_time: string;
              exit_price: number;
              reason: string;
              fraction: number;
              pnl_pct: number;
            };
            const isLong = p.side === 'LONG';
            const partialMarker = {
              time: isoToSec(p.exit_time),
              position: isLong ? 'aboveBar' : 'belowBar',
              color: '#ffb300',
              shape: 'square',
              text: `${p.reason} ${(p.fraction * 100).toFixed(0)}% +${p.pnl_pct.toFixed(2)}%`,
            };
            const existing = view.tradeMarkersRef.current.get(p.id) ?? [];
            view.tradeMarkersRef.current.set(p.id, [...existing, partialMarker]);
            markerSymbols.add(tick.symbol);
          }

          if (
            view &&
            typeof tick.wins === 'number' &&
            typeof tick.losses === 'number'
          ) {
            statsPatch[tick.symbol] = {
              wins: tick.wins,
              losses: tick.losses,
              pnl: tick.pnl ?? 0,
              trades: [...view.tradesRef.current],
            };
          }

          if (
            typeof tick.bank_balance === 'number' &&
            typeof tick.bank_locked === 'number' &&
            typeof tick.bank_free === 'number'
          ) {
            bankPatch = {
              balance: tick.bank_balance,
              locked: tick.bank_locked,
              free: tick.bank_free,
            };
          }

          if (
            typeof tick.bank_balance === 'number' &&
            (typeof tick.event?.candle_time === 'number' ||
              typeof tick.candle_time === 'number' ||
              typeof tick.bar?.time === 'number') &&
            tick.bank_balance !== lastEquityRef.current
          ) {
            lastEquityRef.current = tick.bank_balance;
            const rawT = (tick.event?.candle_time ??
              tick.candle_time ??
              tick.bar?.time) as number;
            const monoT = Math.max(lastEquityTimeRef.current, rawT);
            lastEquityTimeRef.current = monoT;
            equityPoints.push({ t: monoT, balance: tick.bank_balance });
          }

          if (tick.is_last) {
            maxProgressI = Math.max(maxProgressI ?? 0, tick.i);
          }
        }

        if (!renderEach) {
          for (const [symbol, { view, bars }] of mountedBars) {
            const orderedBars = Array.from(bars.values()).sort(
              (a, b) => (a.time as number) - (b.time as number),
            );
            renderMountedBars(symbol, view, orderedBars);
          }
        }

        for (const symbol of markerSymbols) {
          const view = viewsRef.current.get(symbol);
          if (view) refreshMarkers(view, hiddenTrades[symbol] ?? new Set());
        }

        if (Object.keys(statsPatch).length > 0) {
          setStats(prev => ({ ...prev, ...statsPatch }));
        }
        if (bankPatch) {
          setBank(bankPatch);
        }
        if (equityPoints.length > 0) {
          setEquityHistory(h => {
            let next = [...h, ...equityPoints];
            while (next.length > 5000) {
              next = next.filter((_, i) => i % 2 === 0);
            }
            return next;
          });
        }
        if (maxProgressI != null) {
          setProgress(p => ({ i: Math.max(p.i, maxProgressI), total: p.total }));
        }
      };

      switch (msg.type) {
        case 'loading':
          setStatus('connecting');
          break;
        case 'init':
          setProgress(p => ({ ...p, total: Math.max(p.total, msg.total_bars || 0) }));
          if (msg.error) {
            setError(prev => (prev ? prev : `${msg.symbol}: ${msg.error}`));
          }
          break;
        case 'ready':
          setStatus('streaming');
          break;
        case 'tick': {
          processTicks([msg], true);
          break;
        }
        case 'tick_batch': {
          processTicks(
            Array.isArray(msg.events) ? msg.events : [],
            false,
            Array.isArray(msg.symbols) ? msg.symbols : undefined,
          );
          break;
        }
        case 'done':
          setStatus('done');
          if (typeof msg.bank_balance === 'number') {
            setBank(b => ({ ...b, balance: msg.bank_balance }));
          }
          break;
        case 'error':
          setStatus('error');
          setError(msg.message);
          break;
      }
    };

    ws.onerror = () => {
      setStatus('error');
      setError('WebSocket error');
    };
    ws.onclose = () => {
      if (wsRef.current === ws) wsRef.current = null;
    };

    return () => {
      try {
        if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ cmd: 'stop' }));
      } catch {}
      ws.close();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [runKey]);

  const agg = useMemo(() => {
    let wins = 0;
    let losses = 0;
    for (const v of Object.values(stats)) {
      wins += v.wins;
      losses += v.losses;
    }
    const total = wins + losses;
    return {
      wins,
      losses,
      wr: total > 0 ? (wins / total) * 100 : 0,
    };
  }, [stats]);

  return (
    <Stack>
      <Card withBorder p="xs" radius="sm">
        <Group justify="space-between" mb={6} wrap="wrap">
          <Group gap="xs">
            <Badge color={status === 'streaming' ? 'green' : status === 'done' ? 'blue' : 'gray'}>
              {status.toUpperCase()}
            </Badge>
            <Badge variant="light">
              {progress.i}/{progress.total} bars
            </Badge>
            <Badge color="teal" variant="filled">
              Bank ${bank.balance.toFixed(0)}
            </Badge>
            <Badge color="gray" variant="light">
              Free ${bank.free.toFixed(0)}
            </Badge>
            <Badge color="orange" variant="light">
              Locked ${bank.locked.toFixed(0)}
            </Badge>
            <Badge color="green" variant="light">
              {agg.wins} W
            </Badge>
            <Badge color="red" variant="light">
              {agg.losses} L
            </Badge>
            <Badge color="grape" variant="light">
              {agg.wr.toFixed(0)}% WR
            </Badge>
            <Badge color="indigo" variant="light">
              {symbolList.length} symbols · ${positionSize}/trade
            </Badge>
          </Group>
          <Group gap="xs">
            <Button
              size="xs"
              variant={paused ? 'filled' : 'light'}
              onClick={() => setPaused(p => !p)}
              disabled={status !== 'streaming'}
            >
              {paused ? 'Resume' : 'Pause'}
            </Button>
          </Group>
        </Group>
        <Group gap="md" wrap="nowrap" align="center">
          <Text size="xs" c="dimmed" w={70}>
            Speed: {speed === 0 ? 'STOP' : `${speed.toLocaleString()}/s`}
          </Text>
          <Slider
            flex={1}
            value={speed}
            onChange={setSpeed}
            min={0}
            max={100_000}
            step={500}
            marks={[
              { value: 0, label: 'STOP' },
              { value: 10_000, label: '10k' },
              { value: 50_000, label: '50k' },
              { value: 100_000, label: '100k' },
            ]}
          />
          <NumberInput
            value={speed}
            onChange={v => setSpeed(typeof v === 'number' ? v : Number(v) || 0)}
            min={0}
            max={100_000}
            step={500}
            thousandSeparator=" "
            w={150}
            size="xs"
            hideControls={false}
          />
          <Switch
            checked={windowEnabled}
            onChange={e => setWindowEnabled(e.currentTarget.checked)}
            label="Show window"
            size="xs"
          />
          <NumberInput
            value={windowDays}
            onChange={v =>
              setWindowDays(Math.max(1, typeof v === 'number' ? v : Number(v) || 1))
            }
            min={1}
            max={3650}
            step={1}
            w={90}
            size="xs"
            disabled={!windowEnabled}
            suffix=" d"
          />
        </Group>
        {error && (
          <Text c="red" size="xs" mt={4}>
            {error}
          </Text>
        )}
      </Card>

      <EquityCurveCard
        history={equityHistory}
        startCapital={capital}
        currentBalance={bank.balance}
        runDone={status === 'done'}
      />

      <Tabs value={activeTab} onChange={setActiveTab} keepMounted>
        <Tabs.List>
          {symbolList.map(s => {
            const st = stats[s.symbol];
            return (
              <Tabs.Tab
                key={s.symbol}
                value={s.symbol}
                rightSection={
                  st ? (
                    <Badge size="xs" variant="light" color={st.pnl >= 0 ? 'teal' : 'red'}>
                      {st.pnl >= 0 ? '+' : ''}
                      ${st.pnl.toFixed(0)}
                    </Badge>
                  ) : null
                }
              >
                {s.display}
              </Tabs.Tab>
            );
          })}
        </Tabs.List>
        {symbolList.map(s => {
          const view = viewsRef.current.get(s.symbol);
          const st = stats[s.symbol];
          return (
            <Tabs.Panel key={s.symbol} value={s.symbol} pt="xs">
              <Stack>
                {st && (
                  <Group gap="xs">
                    <Badge color={st.pnl >= 0 ? 'teal' : 'red'}>
                      P&L {st.pnl >= 0 ? '+' : ''}${st.pnl.toFixed(2)}
                    </Badge>
                    <Badge color="green">{st.wins} W</Badge>
                    <Badge color="red">{st.losses} L</Badge>
                    <Badge color="grape">
                      {st.wins + st.losses > 0
                        ? ((st.wins / (st.wins + st.losses)) * 100).toFixed(0)
                        : 0}
                      % WR
                    </Badge>
                  </Group>
                )}
                <Card withBorder p="xs" radius="sm">
                  <div
                    ref={el => {
                      if (view) view.containerRef.current = el;
                    }}
                    style={{ width: '100%', height: 420 }}
                  />
                </Card>
                <Card withBorder p="xs" radius="sm">
                  <Group justify="space-between" mb={4}>
                    <Text size="sm" fw={600}>
                      Trades ({st?.trades.length ?? 0})
                    </Text>
                    <Group gap="xs">
                      <Button
                        size="compact-xs"
                        variant="light"
                        onClick={() => setAllTradesVisible(s.symbol, true)}
                      >
                        Check all
                      </Button>
                      <Button
                        size="compact-xs"
                        variant="light"
                        color="gray"
                        onClick={() => setAllTradesVisible(s.symbol, false)}
                      >
                        Uncheck all
                      </Button>
                    </Group>
                  </Group>
                  {!st || st.trades.length === 0 ? (
                    <Text c="dimmed" size="xs">
                      Waiting for first signal…
                    </Text>
                  ) : (
                    <ScrollArea.Autosize mah={300}>
                      <Table striped highlightOnHover stickyHeader fz="xs">
                        <Table.Thead>
                          <Table.Tr>
                            <Table.Th style={{ width: 32 }}>
                              {(() => {
                                const total = st.trades.length;
                                const hiddenCount =
                                  hiddenTrades[s.symbol]?.size ?? 0;
                                const allChecked = hiddenCount === 0;
                                const indeterminate =
                                  hiddenCount > 0 && hiddenCount < total;
                                return (
                                  <Checkbox
                                    size="xs"
                                    checked={allChecked}
                                    indeterminate={indeterminate}
                                    onChange={() =>
                                      setAllTradesVisible(
                                        s.symbol,
                                        !allChecked,
                                      )
                                    }
                                  />
                                );
                              })()}
                            </Table.Th>
                            <Table.Th>Entry</Table.Th>
                            <Table.Th>Side</Table.Th>
                            <Table.Th>Entry $</Table.Th>
                            <Table.Th>Exit $</Table.Th>
                            <Table.Th>Status</Table.Th>
                            <Table.Th>P&L %</Table.Th>
                            <Table.Th>Plan</Table.Th>
                          </Table.Tr>
                        </Table.Thead>
                        <Table.Tbody>
                          {[...st.trades].reverse().map((t, i) => {
                            const hidden =
                              hiddenTrades[s.symbol]?.has(t.id) ?? false;
                            return (
                            <Table.Tr key={i} opacity={hidden ? 0.45 : 1}>
                              <Table.Td>
                                <Checkbox
                                  size="xs"
                                  checked={!hidden}
                                  onChange={() =>
                                    toggleTradeVisible(s.symbol, t.id)
                                  }
                                />
                              </Table.Td>
                              <Table.Td>
                                {t.entry_time.slice(0, 16).replace('T', ' ')}
                              </Table.Td>
                              <Table.Td>
                                <Badge
                                  size="xs"
                                  color={t.side === 'LONG' ? 'teal' : 'pink'}
                                >
                                  {t.side}
                                </Badge>
                              </Table.Td>
                              <Table.Td>{t.entry_price.toFixed(4)}</Table.Td>
                              <Table.Td>{t.exit_price?.toFixed(4) ?? '—'}</Table.Td>
                              <Table.Td>
                                {t.status ? (
                                  <Badge
                                    size="xs"
                                    color={t.status === 'WON' ? 'green' : 'red'}
                                  >
                                    {t.status}
                                  </Badge>
                                ) : (
                                  <Badge size="xs" color="yellow" variant="light">
                                    OPEN
                                  </Badge>
                                )}
                              </Table.Td>
                              <Table.Td c={(t.pnl_pct ?? 0) >= 0 ? 'green' : 'red'}>
                                {t.pnl_pct?.toFixed(2) ?? '—'}
                              </Table.Td>
                              <Table.Td>
                                <TradePlanTooltip trade={t}>
                                  <Badge size="xs" variant="light" color="indigo">
                                    {tradePlanSummary(t)}
                                  </Badge>
                                </TradePlanTooltip>
                              </Table.Td>
                            </Table.Tr>
                            );
                          })}
                        </Table.Tbody>
                      </Table>
                    </ScrollArea.Autosize>
                  )}
                </Card>
                {view && (
                  <ExcursionAnalyticsCard
                    trades={st?.trades ?? []}
                    bars={view.allBarsRef.current}
                    lookahead={lookahead}
                    onLookaheadChange={setLookahead}
                    runDone={status === 'done'}
                  />
                )}
              </Stack>
            </Tabs.Panel>
          );
        })}
      </Tabs>
    </Stack>
  );
}


// --------------------------------------------------------------------------
// Equity curve. Renders bank balance over time as an SVG line chart, with
// a peak/drawdown overlay and a Copy-as-JSON button for sharing.
// --------------------------------------------------------------------------
function EquityCurveCard({
  history,
  startCapital,
  currentBalance,
  runDone,
}: {
  history: { t: number; balance: number }[];
  startCapital: number;
  currentBalance: number;
  runDone: boolean;
}) {
  // Always include the start (synthetic t=0 sample is fine — only x-position
  // matters and the first real tick sets the time anchor).
  const series = useMemo(() => {
    if (history.length === 0) {
      return [] as { t: number; balance: number }[];
    }
    const first = history[0];
    return [{ t: first.t, balance: startCapital }, ...history];
  }, [history, startCapital]);

  const stats = useMemo(() => {
    if (series.length < 2) {
      return {
        pnl: currentBalance - startCapital,
        pnlPct: ((currentBalance - startCapital) / startCapital) * 100,
        peak: currentBalance,
        maxDrawdownPct: 0,
        maxDrawdownAbs: 0,
      };
    }
    let peak = series[0].balance;
    let maxDD = 0;
    let maxDDAbs = 0;
    for (const p of series) {
      if (p.balance > peak) peak = p.balance;
      const dd = peak > 0 ? (peak - p.balance) / peak : 0;
      if (dd > maxDD) {
        maxDD = dd;
        maxDDAbs = peak - p.balance;
      }
    }
    const last = series[series.length - 1].balance;
    return {
      pnl: last - startCapital,
      pnlPct: ((last - startCapital) / startCapital) * 100,
      peak,
      maxDrawdownPct: maxDD * 100,
      maxDrawdownAbs: maxDDAbs,
    };
  }, [series, startCapital, currentBalance]);

  return (
    <Card withBorder p="xs" radius="sm">
      <Group justify="space-between" mb={6} wrap="wrap">
        <Group gap={6}>
          <Text size="sm" fw={600}>
            Equity curve
          </Text>
          {!runDone && (
            <Badge size="xs" color="yellow" variant="light">
              live
            </Badge>
          )}
          <Badge size="xs" variant="light">
            {series.length} pts
          </Badge>
          <Badge
            size="xs"
            color={stats.pnl >= 0 ? 'green' : 'red'}
            variant="light"
          >
            {stats.pnl >= 0 ? '+' : ''}${stats.pnl.toFixed(0)} (
            {stats.pnlPct >= 0 ? '+' : ''}
            {stats.pnlPct.toFixed(2)}%)
          </Badge>
          <Badge size="xs" color="orange" variant="light">
            max DD {stats.maxDrawdownPct.toFixed(2)}% / $
            {stats.maxDrawdownAbs.toFixed(0)}
          </Badge>
          <Badge size="xs" color="teal" variant="light">
            peak ${stats.peak.toFixed(0)}
          </Badge>
        </Group>
        <CopyEquityJsonButton
          history={history}
          startCapital={startCapital}
          stats={stats}
          runDone={runDone}
        />
      </Group>
      {series.length < 2 ? (
        <Text size="xs" c="dimmed">
          Equity curve will appear here once the run produces P&amp;L.
        </Text>
      ) : (
        <EquityChart series={series} startCapital={startCapital} />
      )}
    </Card>
  );
}

function EquityChart({
  series,
  startCapital,
}: {
  series: { t: number; balance: number }[];
  startCapital: number;
}) {
  const W = 920;
  const H = 200;
  const PAD_L = 56;
  const PAD_R = 16;
  const PAD_T = 10;
  const PAD_B = 22;
  const innerW = W - PAD_L - PAD_R;
  const innerH = H - PAD_T - PAD_B;

  const tMin = series[0].t;
  const tMax = series[series.length - 1].t;
  const tSpan = Math.max(1, tMax - tMin);

  let yMin = Infinity;
  let yMax = -Infinity;
  for (const p of series) {
    if (p.balance < yMin) yMin = p.balance;
    if (p.balance > yMax) yMax = p.balance;
  }
  // Ensure the start capital is on the chart even if equity never dipped to it.
  yMin = Math.min(yMin, startCapital);
  yMax = Math.max(yMax, startCapital);
  const ySpan = Math.max(1, yMax - yMin);
  const yPad = ySpan * 0.05;
  yMin -= yPad;
  yMax += yPad;

  const x = (t: number) => PAD_L + ((t - tMin) / tSpan) * innerW;
  const y = (v: number) =>
    PAD_T + (1 - (v - yMin) / (yMax - yMin)) * innerH;

  // Path for the equity line.
  const path = series
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${x(p.t).toFixed(1)} ${y(p.balance).toFixed(1)}`)
    .join(' ');

  // Filled area under/over the start-capital baseline.
  const baseY = y(startCapital);
  const area =
    `M ${x(series[0].t).toFixed(1)} ${baseY.toFixed(1)} ` +
    series
      .map(p => `L ${x(p.t).toFixed(1)} ${y(p.balance).toFixed(1)}`)
      .join(' ') +
    ` L ${x(series[series.length - 1].t).toFixed(1)} ${baseY.toFixed(1)} Z`;

  // Y ticks: 0%, ±25%, ±50%, ±100% of (yMax−start) / (start−yMin).
  const yTicks: { v: number; label: string }[] = [];
  yTicks.push({ v: startCapital, label: `$${startCapital.toFixed(0)}` });
  yTicks.push({ v: yMax, label: `$${yMax.toFixed(0)}` });
  yTicks.push({ v: yMin, label: `$${yMin.toFixed(0)}` });

  // X ticks: first / mid / last.
  const fmtDate = (sec: number) =>
    new Date(sec * 1000).toISOString().slice(0, 10);
  const xTicks = [
    { t: tMin, label: fmtDate(tMin) },
    { t: tMin + tSpan / 2, label: fmtDate(tMin + tSpan / 2) },
    { t: tMax, label: fmtDate(tMax) },
  ];

  const lastBalance = series[series.length - 1].balance;
  const positive = lastBalance >= startCapital;
  const lineColor = positive ? '#26a69a' : '#ef5350';
  const fillColor = positive
    ? 'rgba(38, 166, 154, 0.18)'
    : 'rgba(239, 83, 80, 0.18)';

  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: 'block' }}>
      {/* Y-axis labels + horizontal guides */}
      {yTicks.map((t, i) => (
        <g key={`y${i}`}>
          <line
            x1={PAD_L}
            x2={W - PAD_R}
            y1={y(t.v)}
            y2={y(t.v)}
            stroke="rgba(255,255,255,0.08)"
            strokeDasharray={t.v === startCapital ? undefined : '2 3'}
          />
          <text
            x={PAD_L - 6}
            y={y(t.v) + 3}
            fontSize={10}
            fill="#999"
            textAnchor="end"
            fontVariantNumeric="tabular-nums"
          >
            {t.label}
          </text>
        </g>
      ))}

      {/* X-axis labels */}
      {xTicks.map((t, i) => (
        <text
          key={`x${i}`}
          x={x(t.t)}
          y={H - 6}
          fontSize={10}
          fill="#999"
          textAnchor={i === 0 ? 'start' : i === xTicks.length - 1 ? 'end' : 'middle'}
        >
          {t.label}
        </text>
      ))}

      {/* Filled area + line */}
      <path d={area} fill={fillColor} />
      <path d={path} fill="none" stroke={lineColor} strokeWidth={1.5} />

      {/* Start-capital baseline label */}
      <text
        x={W - PAD_R}
        y={y(startCapital) - 4}
        fontSize={9}
        fill="#888"
        textAnchor="end"
      >
        start ${startCapital.toFixed(0)}
      </text>
    </svg>
  );
}

function CopyEquityJsonButton({
  history,
  startCapital,
  stats,
  runDone,
}: {
  history: { t: number; balance: number }[];
  startCapital: number;
  stats: {
    pnl: number;
    pnlPct: number;
    peak: number;
    maxDrawdownPct: number;
    maxDrawdownAbs: number;
  };
  runDone: boolean;
}) {
  const [copied, setCopied] = useState(false);
  const onCopy = async () => {
    const r2 = (n: number) => Math.round(n * 100) / 100;
    const payload = {
      schema: 'equity-curve/v1',
      generated_at: new Date().toISOString(),
      run_done: runDone,
      start_capital: startCapital,
      end_balance: history.length
        ? history[history.length - 1].balance
        : startCapital,
      pnl_usd: r2(stats.pnl),
      pnl_pct: r2(stats.pnlPct),
      peak_balance: r2(stats.peak),
      max_drawdown_pct: r2(stats.maxDrawdownPct),
      max_drawdown_usd: r2(stats.maxDrawdownAbs),
      points: history.map(p => ({
        time: new Date(p.t * 1000).toISOString(),
        balance: r2(p.balance),
      })),
    };
    const json = JSON.stringify(payload, null, 2);
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(json);
      } else {
        const ta = document.createElement('textarea');
        ta.value = json;
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.select();
        document.execCommand('copy');
        document.body.removeChild(ta);
      }
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      window.prompt('Copy JSON manually:', json);
    }
  };
  return (
    <Button
      size="xs"
      variant={copied ? 'filled' : 'light'}
      color={copied ? 'teal' : 'blue'}
      onClick={onCopy}
      disabled={history.length === 0}
    >
      {copied ? 'Copied!' : 'Copy JSON'}
    </Button>
  );
}
