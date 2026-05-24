import { useEffect, useMemo, useRef } from 'react';
import { useInfiniteQuery } from '@tanstack/react-query';
import {
  createChart,
  CandlestickSeries,
  HistogramSeries,
  CrosshairMode,
  type IChartApi,
  type ISeriesApi,
  type CandlestickData,
  type HistogramData,
  type LogicalRange,
  type UTCTimestamp,
} from 'lightweight-charts';

interface TradingChartProps {
  symbol: string;
  timeframe?: '1m' | '5m' | '15m' | '1h' | '4h' | '1d';
  /** When set, on first data load auto-zoom to show only the last N bars. */
  defaultBarsToShow?: number;
}

interface RawCandle {
  date: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

const PAGE_SIZE = 500;
const PRELOAD_THRESHOLD = 50;

const normalizeSymbol = (s: string) => s.replace('/', '').toLowerCase();

const toSec = (iso: string) => Math.floor(new Date(iso).getTime() / 1000) as UTCTimestamp;

const toCandle = (raw: RawCandle): CandlestickData<UTCTimestamp> => ({
  time: toSec(raw.date),
  open: Number(raw.open),
  high: Number(raw.high),
  low: Number(raw.low),
  close: Number(raw.close),
});

const toVolume = (raw: RawCandle): HistogramData<UTCTimestamp> => ({
  time: toSec(raw.date),
  value: Number(raw.volume),
  color:
    Number(raw.close) >= Number(raw.open)
      ? 'rgba(38, 166, 154, 0.5)'
      : 'rgba(239, 83, 80, 0.5)',
});

async function fetchKlinesPage({
  symbol,
  timeframe,
  endTime,
  signal,
}: {
  symbol: string;
  timeframe: string;
  endTime?: number;
  signal?: AbortSignal;
}): Promise<RawCandle[]> {
  const params = new URLSearchParams({
    symbol,
    timeframe,
    limit: String(PAGE_SIZE),
  });
  if (endTime !== undefined) params.set('end_time', String(endTime));

  const res = await fetch(`http://localhost:8000/klines/?${params.toString()}`, { signal });
  if (!res.ok) throw new Error(`Failed to fetch klines: ${res.status}`);
  return res.json();
}

export default function TradingChart({
  symbol,
  timeframe = '1m',
  defaultBarsToShow,
}: TradingChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const candleSeriesRef = useRef<ISeriesApi<'Candlestick'> | null>(null);
  const volumeSeriesRef = useRef<ISeriesApi<'Histogram'> | null>(null);
  const initialZoomDoneRef = useRef(false);

  const {
    data: pages,
    fetchNextPage,
    hasNextPage,
    isFetchingNextPage,
  } = useInfiniteQuery({
    queryKey: ['klines', symbol, timeframe],
    queryFn: ({ pageParam, signal }) =>
      fetchKlinesPage({ symbol, timeframe, endTime: pageParam, signal }),
    initialPageParam: undefined as number | undefined,
    getNextPageParam: lastPage => {
      // Older page: use the earliest candle's open time minus 1ms as next endTime
      if (!lastPage || lastPage.length === 0) return undefined;
      const earliest = new Date(lastPage[0].date).getTime();
      return earliest - 1;
    },
    staleTime: Infinity,
  });

  // Merge all pages, dedupe by time, sort ascending
  const merged = useMemo(() => {
    if (!pages) return [];
    const map = new Map<number, RawCandle>();
    for (const page of pages.pages) {
      for (const candle of page) {
        map.set(new Date(candle.date).getTime(), candle);
      }
    }
    return Array.from(map.values()).sort(
      (a, b) => new Date(a.date).getTime() - new Date(b.date).getTime(),
    );
  }, [pages]);

  const fetchingRef = useRef(false);
  fetchingRef.current = isFetchingNextPage;

  // Create the chart once
  useEffect(() => {
    if (!containerRef.current) return;

    const chart = createChart(containerRef.current, {
      layout: {
        background: { color: '#1A1B1E' },
        textColor: '#D9D9D9',
      },
      grid: {
        vertLines: { color: '#2B2B43' },
        horzLines: { color: '#2B2B43' },
      },
      crosshair: { mode: CrosshairMode.Normal },
      rightPriceScale: { borderColor: '#2B2B43' },
      timeScale: { borderColor: '#2B2B43', timeVisible: true, secondsVisible: false },
      autoSize: true,
    });

    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: '#26a69a',
      downColor: '#ef5350',
      borderUpColor: '#26a69a',
      borderDownColor: '#ef5350',
      wickUpColor: '#26a69a',
      wickDownColor: '#ef5350',
    });

    const volumeSeries = chart.addSeries(HistogramSeries, {
      priceFormat: { type: 'volume' },
      priceScaleId: 'volume',
    });

    chart.priceScale('volume').applyOptions({
      scaleMargins: { top: 0.8, bottom: 0 },
    });

    chartRef.current = chart;
    candleSeriesRef.current = candleSeries;
    volumeSeriesRef.current = volumeSeries;

    const onRange = (range: LogicalRange | null) => {
      if (!range) return;
      if (range.from < PRELOAD_THRESHOLD && !fetchingRef.current && hasNextPageRef.current) {
        void fetchNextPageRef.current?.();
      }
    };

    chart.timeScale().subscribeVisibleLogicalRangeChange(onRange);

    return () => {
      chart.timeScale().unsubscribeVisibleLogicalRangeChange(onRange);
      chart.remove();
      chartRef.current = null;
      candleSeriesRef.current = null;
      volumeSeriesRef.current = null;
    };
  }, []);

  // Keep latest fetcher refs accessible inside the chart's range subscription
  const fetchNextPageRef = useRef<typeof fetchNextPage>();
  const hasNextPageRef = useRef<boolean>(false);
  fetchNextPageRef.current = fetchNextPage;
  hasNextPageRef.current = !!hasNextPage;

  // Push merged data into the chart whenever it changes
  useEffect(() => {
    const candleSeries = candleSeriesRef.current;
    const volumeSeries = volumeSeriesRef.current;
    if (!candleSeries || !volumeSeries) return;

    candleSeries.setData(merged.map(toCandle));
    volumeSeries.setData(merged.map(toVolume));

    // First time we get data, optionally zoom to last N bars.
    if (
      !initialZoomDoneRef.current &&
      merged.length > 0 &&
      defaultBarsToShow &&
      defaultBarsToShow > 0 &&
      chartRef.current
    ) {
      const total = merged.length;
      chartRef.current.timeScale().setVisibleLogicalRange({
        from: Math.max(0, total - defaultBarsToShow),
        to: total,
      });
      initialZoomDoneRef.current = true;
    }
  }, [merged, defaultBarsToShow]);

  // Reset zoom flag when symbol/timeframe changes so the new series re-applies it.
  useEffect(() => {
    initialZoomDoneRef.current = false;
  }, [symbol, timeframe]);

  // Live updates via Binance WebSocket
  useEffect(() => {
    const candleSeries = candleSeriesRef.current;
    const volumeSeries = volumeSeriesRef.current;
    if (!candleSeries || !volumeSeries) return;

    const ws = new WebSocket(
      `wss://stream.binance.com:9443/ws/${normalizeSymbol(symbol)}@kline_${timeframe}`,
    );

    ws.onmessage = event => {
      const k = JSON.parse(event.data)?.k;
      if (!k) return;
      const time = Math.floor(Number(k.t) / 1000) as UTCTimestamp;
      const open = Number(k.o);
      const close = Number(k.c);

      candleSeries.update({
        time,
        open,
        high: Number(k.h),
        low: Number(k.l),
        close,
      });

      volumeSeries.update({
        time,
        value: Number(k.v),
        color: close >= open ? 'rgba(38, 166, 154, 0.5)' : 'rgba(239, 83, 80, 0.5)',
      });
    };

    return () => ws.close();
  }, [symbol, timeframe]);

  return <div ref={containerRef} style={{ width: '100%', height: '100%' }} />;
}
