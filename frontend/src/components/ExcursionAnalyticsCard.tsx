/**
 * Per-trade excursion analytics card.
 *
 * Shared between the live streaming panel (BacktestStreamPanel) and the
 * quiet HTTP-mode panel (BacktestQuietPanel) so both render identically.
 *
 * For every closed trade we look ahead `N` bars from the entry and
 * compute, in PnL-% terms (signed by trade side):
 *
 *   MAE   = max adverse excursion  (worst unrealised loss in the window)
 *   MFE   = max favourable excursion (best unrealised gain in the window)
 *   Exit  = realised PnL %
 *
 * The result is rendered as a horizontal "candle" per trade: a bar from
 * MAE to MFE with a tick at the exit and a dot at entry (0%).
 */
import { useMemo, useState } from 'react';
import {
  Card,
  Group,
  Text,
  Badge,
  Button,
  NumberInput,
  Stack,
  ScrollArea,
} from '@mantine/core';
import type { UTCTimestamp } from 'lightweight-charts';

/** Minimal trade shape consumed by this component. */
export interface ExcursionTradeInput {
  id: number;
  side: 'LONG' | 'SHORT';
  entry_time: string;
  entry_price: number;
  status?: 'WON' | 'LOST' | null;
  pnl_pct?: number | null;
}

export type ExcursionBars = Map<
  number,
  { time: UTCTimestamp; open: number; high: number; low: number; close: number }
>;

interface ExcursionRow {
  id: number;
  side: 'LONG' | 'SHORT';
  entryTime: string;
  entryPrice: number;
  exitPct: number | null;
  maePct: number; // <= 0 typically
  mfePct: number; // >= 0 typically
  bars: number;   // how many of the requested N bars were actually available
}

function computeExcursions(
  trades: ExcursionTradeInput[],
  bars: ExcursionBars,
  lookahead: number,
): ExcursionRow[] {
  if (lookahead <= 0 || bars.size === 0) return [];
  // Sorted bar array — needed for "next N bars after entry" lookup.
  const sorted = Array.from(bars.values()).sort(
    (a, b) => (a.time as number) - (b.time as number),
  );
  const times = sorted.map(b => b.time as number);

  const out: ExcursionRow[] = [];
  for (const t of trades) {
    const entrySec = Math.floor(new Date(t.entry_time).getTime() / 1000);
    // First bar at-or-after entry. The entry bar itself counts as bar #1
    // because the move within that bar is already part of the position.
    let lo = 0;
    let hi = times.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (times[mid] < entrySec) lo = mid + 1;
      else hi = mid;
    }
    const startIdx = lo;
    if (startIdx >= sorted.length) continue;
    const endIdx = Math.min(sorted.length, startIdx + lookahead);
    let hiPx = -Infinity;
    let loPx = Infinity;
    for (let i = startIdx; i < endIdx; i++) {
      if (sorted[i].high > hiPx) hiPx = sorted[i].high;
      if (sorted[i].low < loPx) loPx = sorted[i].low;
    }
    if (!isFinite(hiPx) || !isFinite(loPx)) continue;
    const e = t.entry_price;
    let mfePct: number;
    let maePct: number;
    if (t.side === 'LONG') {
      mfePct = ((hiPx - e) / e) * 100;
      maePct = ((loPx - e) / e) * 100;
    } else {
      // SHORT: favourable = price falls below entry.
      mfePct = ((e - loPx) / e) * 100;
      maePct = ((e - hiPx) / e) * 100;
    }
    out.push({
      id: t.id,
      side: t.side,
      entryTime: t.entry_time,
      entryPrice: t.entry_price,
      exitPct: t.pnl_pct ?? null,
      maePct,
      mfePct,
      bars: endIdx - startIdx,
    });
  }
  return out;
}

export function ExcursionAnalyticsCard({
  trades,
  bars,
  lookahead,
  onLookaheadChange,
  runDone,
}: {
  trades: ExcursionTradeInput[];
  bars: ExcursionBars;
  lookahead: number;
  onLookaheadChange: (v: number) => void;
  runDone: boolean;
}) {
  const closed = useMemo(() => trades.filter(t => t.status), [trades]);
  const rows = useMemo(
    () => computeExcursions(closed, bars, lookahead),
    [closed, bars, lookahead],
  );

  // Aggregate stats across all trades.
  const agg = useMemo(() => {
    if (rows.length === 0) {
      return { mae: 0, mfe: 0, exit: 0, n: 0 };
    }
    let mae = 0;
    let mfe = 0;
    let exitSum = 0;
    let exitN = 0;
    for (const r of rows) {
      mae += r.maePct;
      mfe += r.mfePct;
      if (r.exitPct != null) {
        exitSum += r.exitPct;
        exitN += 1;
      }
    }
    return {
      mae: mae / rows.length,
      mfe: mfe / rows.length,
      exit: exitN > 0 ? exitSum / exitN : 0,
      n: rows.length,
    };
  }, [rows]);

  // Domain for the horizontal axis (symmetric around 0 looks cleanest).
  const domain = useMemo(() => {
    let max = 0;
    for (const r of rows) {
      max = Math.max(max, Math.abs(r.maePct), Math.abs(r.mfePct));
      if (r.exitPct != null) max = Math.max(max, Math.abs(r.exitPct));
    }
    if (max === 0) max = 1;
    return { min: -max * 1.05, max: max * 1.05 };
  }, [rows]);

  return (
    <Card withBorder p="xs" radius="sm">
      <Group justify="space-between" mb={6} wrap="wrap">
        <Group gap={6}>
          <Text size="sm" fw={600}>
            Excursion analytics
          </Text>
          {!runDone && (
            <Badge size="xs" color="yellow" variant="light">
              live preview
            </Badge>
          )}
          <Badge size="xs" variant="light">
            {rows.length} closed
          </Badge>
        </Group>
        <Group gap={6} align="center">
          <CopyExcursionJsonButton
            rows={rows}
            agg={agg}
            lookahead={lookahead}
            runDone={runDone}
          />
          <Text size="xs" c="dimmed">
            Lookahead bars
          </Text>
          <NumberInput
            size="xs"
            value={lookahead}
            min={1}
            max={500}
            step={1}
            w={90}
            onChange={v =>
              onLookaheadChange(Math.max(1, typeof v === 'number' ? v : Number(v) || 1))
            }
          />
        </Group>
      </Group>

      {rows.length === 0 ? (
        <Text size="xs" c="dimmed">
          No closed trades yet.
        </Text>
      ) : (
        <Stack gap={4}>
          <Group gap="md" wrap="wrap">
            <Badge color="red" variant="light">
              avg MAE {agg.mae.toFixed(2)}%
            </Badge>
            <Badge color="teal" variant="light">
              avg MFE +{agg.mfe.toFixed(2)}%
            </Badge>
            <Badge color={agg.exit >= 0 ? 'green' : 'red'} variant="light">
              avg exit {agg.exit >= 0 ? '+' : ''}
              {agg.exit.toFixed(2)}%
            </Badge>
          </Group>
          <ExcursionChart rows={rows} domain={domain} />
        </Stack>
      )}
    </Card>
  );
}

function ExcursionChart({
  rows,
  domain,
}: {
  rows: ExcursionRow[];
  domain: { min: number; max: number };
}) {
  // Layout constants. Width is responsive via viewBox; rows have a fixed
  // pixel height so the chart scrolls when there are many trades.
  const ROW_H = 20;
  const PAD_L = 170; // room for "MM-DD HH:MM · SHORT"
  const PAD_R = 170; // room for "MFE +x.xx%  exit +y.yy%  Nb"
  const PAD_T = 22;
  const PAD_B = 26; // room for bottom axis labels
  const W = 920;
  const innerW = W - PAD_L - PAD_R;
  const H = PAD_T + PAD_B + rows.length * ROW_H;

  const x = (pct: number) =>
    PAD_L + ((pct - domain.min) / (domain.max - domain.min)) * innerW;
  const xZero = x(0);

  // Axis ticks: 0, ±50%, ±100% of the half-domain.
  const halfDomain = domain.max;
  const tickPcts = [-1, -0.5, 0, 0.5, 1].map(f => f * halfDomain);

  return (
    <ScrollArea.Autosize mah={Math.min(360, H + 8)}>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        width="100%"
        style={{ display: 'block', minHeight: H }}
      >
        {/* Grid + top axis labels */}
        {tickPcts.map((p, i) => (
          <g key={i}>
            <line
              x1={x(p)}
              x2={x(p)}
              y1={PAD_T - 6}
              y2={H - PAD_B}
              stroke="rgba(255,255,255,0.08)"
              strokeDasharray={p === 0 ? undefined : '2 3'}
            />
            <text
              x={x(p)}
              y={PAD_T - 6}
              fontSize={10}
              fill="#999"
              textAnchor="middle"
            >
              {p === 0 ? '0' : `${p > 0 ? '+' : ''}${p.toFixed(1)}%`}
            </text>
            {/* Bottom axis label (duplicate, for readability when scrolled) */}
            <text
              x={x(p)}
              y={H - PAD_B + 14}
              fontSize={10}
              fill="#999"
              textAnchor="middle"
            >
              {p === 0 ? '0%' : `${p > 0 ? '+' : ''}${p.toFixed(1)}%`}
            </text>
          </g>
        ))}

        {rows.map((r, i) => {
          const yMid = PAD_T + i * ROW_H + ROW_H / 2;
          const xMae = x(r.maePct);
          const xMfe = x(r.mfePct);
          const xExit = r.exitPct != null ? x(r.exitPct) : null;
          const sideColor = r.side === 'LONG' ? '#26a69a' : '#ef5350';
          const exitColor =
            r.exitPct == null
              ? '#888'
              : r.exitPct >= 0
              ? '#4caf50'
              : '#f44336';
          return (
            <g key={r.id}>
              {/* row label: timestamp + side + MAE number */}
              <text
                x={4}
                y={yMid + 3}
                fontSize={10}
                fill="#aaa"
                textAnchor="start"
              >
                {r.entryTime.slice(5, 16).replace('T', ' ')} · {r.side}
              </text>
              <text
                x={PAD_L - 6}
                y={yMid + 3}
                fontSize={10}
                fill="#ef5350"
                textAnchor="end"
                fontVariantNumeric="tabular-nums"
              >
                {r.maePct.toFixed(2)}%
              </text>
              {/* MAE -> MFE bar */}
              <line
                x1={xMae}
                x2={xMfe}
                y1={yMid}
                y2={yMid}
                stroke={sideColor}
                strokeOpacity={0.35}
                strokeWidth={6}
                strokeLinecap="round"
              />
              {/* MAE whisker */}
              <line
                x1={xMae}
                x2={xMae}
                y1={yMid - 5}
                y2={yMid + 5}
                stroke="#ef5350"
                strokeWidth={2}
              />
              {/* MFE whisker */}
              <line
                x1={xMfe}
                x2={xMfe}
                y1={yMid - 5}
                y2={yMid + 5}
                stroke="#26a69a"
                strokeWidth={2}
              />
              {/* Entry marker (0%) */}
              <circle cx={xZero} cy={yMid} r={2.5} fill="#fff" />
              {/* Exit marker */}
              {xExit != null && (
                <g>
                  <circle cx={xExit} cy={yMid} r={3.5} fill={exitColor} />
                  <title>
                    {`${r.side} ${r.entryTime}\nMAE ${r.maePct.toFixed(2)}%\nExit ${
                      r.exitPct?.toFixed(2) ?? '—'
                    }%\nMFE +${r.mfePct.toFixed(2)}%\n${r.bars} bars`}
                  </title>
                </g>
              )}
              {/* Right column: MFE / Exit / bars */}
              <text
                x={W - PAD_R + 6}
                y={yMid + 3}
                fontSize={10}
                fill="#26a69a"
                textAnchor="start"
                fontVariantNumeric="tabular-nums"
              >
                +{r.mfePct.toFixed(2)}%
              </text>
              <text
                x={W - PAD_R + 70}
                y={yMid + 3}
                fontSize={10}
                fill={exitColor}
                textAnchor="start"
                fontVariantNumeric="tabular-nums"
              >
                {r.exitPct == null
                  ? 'exit —'
                  : `exit ${r.exitPct >= 0 ? '+' : ''}${r.exitPct.toFixed(2)}%`}
              </text>
              <text
                x={W - 4}
                y={yMid + 3}
                fontSize={10}
                fill="#777"
                textAnchor="end"
                fontVariantNumeric="tabular-nums"
              >
                {r.bars}b
              </text>
            </g>
          );
        })}
      </svg>
    </ScrollArea.Autosize>
  );
}

// --------------------------------------------------------------------------
// Copy-as-JSON button. Serialises the current excursion analytics dataset
// (per-trade rows + aggregates + meta) to a compact JSON string so the user
// can paste it into chat instead of taking screenshots.
// --------------------------------------------------------------------------
function CopyExcursionJsonButton({
  rows,
  agg,
  lookahead,
  runDone,
}: {
  rows: ExcursionRow[];
  agg: { mae: number; mfe: number; exit: number; n: number };
  lookahead: number;
  runDone: boolean;
}) {
  const [copied, setCopied] = useState(false);

  const onCopy = async () => {
    const r2 = (n: number) => Math.round(n * 100) / 100;
    const longs = rows.filter(r => r.side === 'LONG');
    const shorts = rows.filter(r => r.side === 'SHORT');
    const exits = rows.map(r => r.exitPct).filter((v): v is number => v != null);
    const wins = exits.filter(v => v > 0).length;
    const losses = exits.filter(v => v < 0).length;
    const payload = {
      schema: 'excursion-analytics/v1',
      generated_at: new Date().toISOString(),
      run_done: runDone,
      lookahead_bars: lookahead,
      count: rows.length,
      win_rate_pct:
        exits.length > 0 ? r2((wins / exits.length) * 100) : null,
      wins,
      losses,
      avg_mae_pct: r2(agg.mae),
      avg_mfe_pct: r2(agg.mfe),
      avg_exit_pct: r2(agg.exit),
      side_breakdown: {
        long: { count: longs.length },
        short: { count: shorts.length },
      },
      trades: rows.map(r => ({
        id: r.id,
        side: r.side,
        entry_time: r.entryTime,
        entry_price: r.entryPrice,
        mae_pct: r2(r.maePct),
        mfe_pct: r2(r.mfePct),
        exit_pct: r.exitPct == null ? null : r2(r.exitPct),
        bars: r.bars,
      })),
    };
    const json = JSON.stringify(payload, null, 2);
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(json);
      } else {
        // Fallback for non-secure contexts (e.g. http://192.168.x.x).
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
      // Last-resort fallback: open a prompt with the JSON so the user can
      // copy it manually. Better than silently failing.
      window.prompt('Copy JSON manually:', json);
    }
  };

  return (
    <Button
      size="xs"
      variant={copied ? 'filled' : 'light'}
      color={copied ? 'teal' : 'blue'}
      onClick={onCopy}
      disabled={rows.length === 0}
    >
      {copied ? 'Copied!' : 'Copy JSON'}
    </Button>
  );
}
