import { useEffect, useRef } from 'react';
import {
  createChart,
  CandlestickSeries,
  CrosshairMode,
  createSeriesMarkers,
  type IChartApi,
  type ISeriesApi,
  type UTCTimestamp,
} from 'lightweight-charts';

interface Candle {
  time: number; // unix seconds
  o: number;
  h: number;
  l: number;
  c: number;
}

interface Trade {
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

interface Props {
  candles: Candle[];
  trades: Trade[];
  height?: number;
}

const isoToSec = (s: string) => Math.floor(new Date(s).getTime() / 1000) as UTCTimestamp;

export default function BacktestChart({ candles, trades, height = 380 }: Props) {
  const ref = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const seriesRef = useRef<ISeriesApi<'Candlestick'> | null>(null);

  useEffect(() => {
    if (!ref.current) return;
    const chart = createChart(ref.current, {
      autoSize: true,
      layout: {
        background: { color: 'transparent' },
        textColor: '#aaa',
      },
      grid: {
        vertLines: { color: 'rgba(255,255,255,0.05)' },
        horzLines: { color: 'rgba(255,255,255,0.05)' },
      },
      crosshair: { mode: CrosshairMode.Normal },
      timeScale: { timeVisible: true, secondsVisible: false, borderColor: '#333' },
      rightPriceScale: { borderColor: '#333' },
    });
    const candle = chart.addSeries(CandlestickSeries, {
      upColor: '#26a69a',
      downColor: '#ef5350',
      wickUpColor: '#26a69a',
      wickDownColor: '#ef5350',
      borderVisible: false,
    });
    chartRef.current = chart;
    seriesRef.current = candle;
    return () => {
      chart.remove();
      chartRef.current = null;
      seriesRef.current = null;
    };
  }, []);

  useEffect(() => {
    const chart = chartRef.current;
    const series = seriesRef.current;
    if (!chart || !series || candles.length === 0) return;

    const data = candles.map(c => ({
      time: c.time as UTCTimestamp,
      open: c.o,
      high: c.h,
      low: c.l,
      close: c.c,
    }));
    series.setData(data);

    // Markers: entry (▲ for LONG, ▼ for SHORT) + exit (color by status).
    const markers = trades
      .flatMap(t => {
        const entrySec = isoToSec(t.entry_time);
        const exitSec = t.exit_time ? isoToSec(t.exit_time) : null;
        const isLong = t.side === 'LONG';
        const out: any[] = [
          {
            time: entrySec,
            position: isLong ? 'belowBar' : 'aboveBar',
            color: isLong ? '#26a69a' : '#ef5350',
            shape: isLong ? 'arrowUp' : 'arrowDown',
            text: `${t.side} @${t.entry_price.toFixed(4)}`,
          },
        ];
        if (exitSec !== null) {
          out.push({
            time: exitSec,
            position: isLong ? 'aboveBar' : 'belowBar',
            color: t.status === 'WON' ? '#4caf50' : '#f44336',
            shape: 'circle',
            text: `${t.status} ${t.pnl_pct.toFixed(2)}%`,
          });
        }
        return out;
      })
      .sort((a, b) => (a.time as number) - (b.time as number));

    createSeriesMarkers(series, markers);

    chart.timeScale().fitContent();
  }, [candles, trades]);

  return <div ref={ref} style={{ width: '100%', height }} />;
}
