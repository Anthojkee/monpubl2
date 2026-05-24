import type { ReactElement } from 'react';
import { Badge, Divider, Group, Stack, Text, Tooltip } from '@mantine/core';

type TradeSide = 'LONG' | 'SHORT';

export interface TradePlan {
  schema?: string;
  mode?: string;
  side?: TradeSide;
  timeframe?: string;
  levels?: {
    entry?: number | null;
    stop_loss?: number | null;
    take_profit?: number | null;
  };
  metrics?: {
    risk_abs?: number | null;
    reward_abs?: number | null;
    risk_pct?: number | null;
    reward_pct?: number | null;
    rr?: number | null;
    position_size?: number | null;
  };
  market?: {
    htf_trend?: string | null;
    ema_distance_pct?: number | null;
    efficiency_ratio?: number | null;
    atr_pct?: number | null;
  };
  range?: {
    high?: number | null;
    mid?: number | null;
    low?: number | null;
    position?: number | null;
    width_pct?: number | null;
  };
  instructions?: Array<{
    title?: string;
    text?: string;
  }>;
}

export interface PlannedTrade {
  id: number;
  side: TradeSide;
  entry_time: string;
  entry_price: number;
  sl: number;
  tp: number;
  mode?: string | null;
  plan?: TradePlan | null;
}

const fmt = (value: unknown, digits = 4) =>
  typeof value === 'number' && Number.isFinite(value)
    ? value.toFixed(digits)
    : '-';

const fmtPct = (value: unknown) =>
  typeof value === 'number' && Number.isFinite(value)
    ? `${value >= 0 ? '+' : ''}${value.toFixed(2)}%`
    : '-';

export const tradePlanMode = (trade: PlannedTrade): string =>
  String(trade.plan?.mode ?? trade.mode ?? 'SETUP').toUpperCase();

export const tradePlanSummary = (trade: PlannedTrade): string => {
  const plan = trade.plan;
  const riskPct = plan?.metrics?.risk_pct;
  const rewardPct = plan?.metrics?.reward_pct;
  const rr = plan?.metrics?.rr;
  if (typeof rr === 'number' && Number.isFinite(rr)) {
    return `RR ${rr.toFixed(2)} | risk ${fmtPct(riskPct)} | target ${fmtPct(
      rewardPct,
    )}`;
  }
  return `SL ${fmt(trade.sl)} | TP ${fmt(trade.tp)}`;
};

function TradePlanCard({ trade }: { trade: PlannedTrade }) {
  const plan = trade.plan;
  const levels = plan?.levels;
  const metrics = plan?.metrics;
  const market = plan?.market;
  const range = plan?.range;
  const instructions = plan?.instructions ?? [];

  return (
    <Stack gap={6} maw={380}>
      <Group gap={6}>
        <Badge size="xs" color={trade.side === 'LONG' ? 'teal' : 'pink'}>
          {trade.side}
        </Badge>
        <Badge size="xs" variant="light">
          {tradePlanMode(trade)}
        </Badge>
        {plan?.timeframe && (
          <Badge size="xs" color="gray" variant="light">
            {plan.timeframe}
          </Badge>
        )}
      </Group>

      <Group gap="xs">
        <Text size="xs">Entry {fmt(levels?.entry ?? trade.entry_price)}</Text>
        <Text size="xs" c="red">
          SL {fmt(levels?.stop_loss ?? trade.sl)}
        </Text>
        <Text size="xs" c="teal">
          TP {fmt(levels?.take_profit ?? trade.tp)}
        </Text>
      </Group>

      <Group gap="xs">
        <Text size="xs">RR {fmt(metrics?.rr, 2)}</Text>
        <Text size="xs">Risk {fmtPct(metrics?.risk_pct)}</Text>
        <Text size="xs">Target {fmtPct(metrics?.reward_pct)}</Text>
        <Text size="xs">Size ${fmt(metrics?.position_size, 2)}</Text>
      </Group>

      {market && (
        <Group gap="xs">
          <Text size="xs" c="dimmed">
            HTF {market.htf_trend ?? '-'}
          </Text>
          <Text size="xs" c="dimmed">
            EMA {fmtPct(market.ema_distance_pct)}
          </Text>
          <Text size="xs" c="dimmed">
            ER {fmt(market.efficiency_ratio, 3)}
          </Text>
          <Text size="xs" c="dimmed">
            ATR {fmtPct(market.atr_pct)}
          </Text>
        </Group>
      )}

      {range && (
        <Text size="xs" c="dimmed">
          Range low {fmt(range.low)} | mid {fmt(range.mid)} | high{' '}
          {fmt(range.high)} | width {fmtPct(range.width_pct)}
        </Text>
      )}

      {instructions.length > 0 && <Divider my={2} />}
      {instructions.map((step, idx) => (
        <Text key={`${step.title ?? 'step'}-${idx}`} size="xs">
          <Text span fw={600}>
            {step.title ?? `Step ${idx + 1}`}:
          </Text>{' '}
          {step.text ?? '-'}
        </Text>
      ))}
    </Stack>
  );
}

export function TradePlanTooltip({
  trade,
  children,
}: {
  trade: PlannedTrade;
  children: ReactElement;
}) {
  return (
    <Tooltip
      label={<TradePlanCard trade={trade} />}
      multiline
      withArrow
      withinPortal
      position="left"
      color="dark"
      openDelay={150}
      p="sm"
    >
      {children}
    </Tooltip>
  );
}
