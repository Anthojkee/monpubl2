/**
 * Auto-setup panel: drives the genetic-algorithm endpoint that searches
 * for the best strategy parameters by repeatedly running quiet backtests.
 *
 * The user picks which params to tune (each becomes a gene with the
 * declared min/max/step bounds), the rest are kept fixed at the values
 * already set in the StrategyParamsForm. The panel polls the job and
 * shows live progress, per-generation best/avg fitness and the current
 * best genome. "Apply best" copies the winning genome back into the
 * caller's strategy override map so the user can run a normal backtest
 * with the discovered settings.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Card,
  Group,
  Stack,
  Text,
  Badge,
  Button,
  Progress,
  Checkbox,
  Select,
  NumberInput,
  Table,
  ScrollArea,
  Code,
} from '@mantine/core';

const API = 'http://localhost:8000';

export interface AutoSetupParamDecl {
  name: string;
  type: 'int' | 'float' | 'bool' | 'string' | 'select';
  default: unknown;
  label: string;
  min?: number | null;
  max?: number | null;
  step?: number | null;
  choices?: unknown[] | null;
  optional?: boolean;
}

interface BestSnapshot {
  fitness: number;
  genome: Record<string, unknown>;
  metrics: Record<string, unknown>;
}

interface HistoryEntry {
  index: number;
  best_fitness: number;
  avg_fitness: number;
  best_genome: Record<string, unknown>;
  best_metrics: Record<string, unknown>;
  elapsed_ms: number;
}

interface JobSnapshot {
  id: string;
  status: 'running' | 'done' | 'error' | 'cancelled';
  error: string | null;
  elapsed_ms: number;
  current_generation: number;
  evals_done: number;
  evals_total: number;
  progress_pct: number;
  best: BestSnapshot | null;
  history: HistoryEntry[];
}

export interface AutoSetupRequestBase {
  symbols: string[];
  start: string;
  end: string;
  htf: string;
  ltf: string;
  starting_capital: number;
  position_size: number;
  strategy_id: string;
  /** Current full param overrides (from StrategyParamsForm). */
  current_params: Record<string, unknown>;
  /** Param declarations from /strategies for the selected strategy. */
  decls: AutoSetupParamDecl[];
}

interface Props {
  base: AutoSetupRequestBase;
  /** Called when the user clicks "Apply best" — receives the winning
   *  genome merged on top of `current_params`. */
  onApplyBest: (mergedParams: Record<string, unknown>) => void;
}

const METRIC_OPTIONS = [
  { value: 'pnl_usd', label: 'P&L $ (raw)' },
  { value: 'pnl_pct', label: 'P&L %' },
  { value: 'pnl_minus_dd', label: 'P&L % − MaxDD %' },
  { value: 'calmar', label: 'P&L $ / MaxDD $' },
  { value: 'win_rate', label: 'Win-rate (trade-weighted)' },
  { value: 'profit_factor', label: 'Profit factor (gross win / gross loss)' },
  { value: 'earn_minus_lose', label: 'Earn − 2·Lose (max gains, min losses)' },
];

/** Numeric / bool params are tunable; string-only ones are not. */
function isTunable(p: AutoSetupParamDecl): boolean {
  if (p.type === 'bool') return true;
  if (p.type === 'int' || p.type === 'float') {
    return typeof p.min === 'number' && typeof p.max === 'number' && p.max > p.min;
  }
  return false;
}

export default function BacktestAutoSetupPanel({ base, onApplyBest }: Props) {
  const tunableDecls = useMemo(
    () => base.decls.filter(isTunable),
    [base.decls],
  );

  // Which params the user has selected for tuning. Default = numeric ones.
  const [selected, setSelected] = useState<Set<string>>(() => {
    const s = new Set<string>();
    for (const p of base.decls) {
      if (p.type === 'int' || p.type === 'float') {
        if (typeof p.min === 'number' && typeof p.max === 'number') {
          s.add(p.name);
        }
      }
    }
    return s;
  });

  // GA hyper-params
  const [population, setPopulation] = useState(32);
  const [generations, setGenerations] = useState(100);
  const [elitism, setElitism] = useState(3);
  const [parallel, setParallel] = useState(4);
  const [patience, setPatience] = useState(15);
  const [seedFromCurrent, setSeedFromCurrent] = useState(true);
  const [metric, setMetric] = useState('pnl_usd');
  const [seedEnabled, setSeedEnabled] = useState(false);
  const [seed, setSeed] = useState(42);

  const [jobId, setJobId] = useState<string | null>(null);
  const [job, setJob] = useState<JobSnapshot | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [appliedFlash, setAppliedFlash] = useState(false);
  const pollRef = useRef<number | null>(null);

  const stopPolling = () => {
    if (pollRef.current != null) {
      window.clearInterval(pollRef.current);
      pollRef.current = null;
    }
  };

  useEffect(() => () => stopPolling(), []);

  const start = async () => {
    setErrorMsg(null);
    setJob(null);
    if (selected.size === 0) {
      setErrorMsg('Pick at least one parameter to tune.');
      return;
    }
    // Build search_space from the selected param decls.
    const searchSpace = base.decls
      .filter(p => selected.has(p.name))
      .map(p => {
        if (p.type === 'bool') {
          return { name: p.name, type: 'bool' };
        }
        return {
          name: p.name,
          type: p.type,
          min: p.min,
          max: p.max,
          step: p.step ?? null,
        };
      });
    // Anything not in the search space stays fixed at the user's current
    // override (or undefined → backend uses the declared default).
    const fixedParams: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(base.current_params)) {
      if (!selected.has(k)) fixedParams[k] = v;
    }
    // Genome seed = the user's currently-applied values for the tuned
    // genes. Lets the backend put a known-good baseline into generation
    // 0 so elitism guarantees the GA's best never regresses.
    const seedGenome: Record<string, unknown> = {};
    for (const k of selected) {
      if (Object.prototype.hasOwnProperty.call(base.current_params, k)) {
        seedGenome[k] = base.current_params[k];
      }
    }
    const body = {
      symbols: base.symbols,
      start: base.start,
      end: base.end,
      htf: base.htf,
      ltf: base.ltf,
      starting_capital: base.starting_capital,
      position_size: base.position_size,
      strategy_id: base.strategy_id,
      fixed_params: fixedParams,
      search_space: searchSpace,
      population,
      generations,
      elitism,
      parallel,
      metric,
      seed: seedEnabled ? seed : null,
      mutation_rate: 0.25,
      mutation_sigma: 0.15,
      crossover_rate: 0.85,
      tournament_k: 3,
      seed_from_current: seedFromCurrent,
      seed_genome: seedFromCurrent ? seedGenome : null,
      patience,
    };
    let resp: Response;
    try {
      resp = await fetch(`${API}/backtest/auto_setup/jobs`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
    } catch (e) {
      setErrorMsg(`Failed to start: ${(e as Error).message}`);
      return;
    }
    if (!resp.ok) {
      setErrorMsg(`HTTP ${resp.status}: ${await resp.text()}`);
      return;
    }
    const data = (await resp.json()) as JobSnapshot;
    setJobId(data.id);
    setJob(data);
    stopPolling();
    pollRef.current = window.setInterval(async () => {
      try {
        const r = await fetch(`${API}/backtest/auto_setup/jobs/${data.id}`);
        if (!r.ok) return;
        const snap = (await r.json()) as JobSnapshot;
        setJob(snap);
        if (snap.status !== 'running') {
          stopPolling();
        }
      } catch {
        /* transient — keep polling */
      }
    }, 500);
  };

  const cancel = async () => {
    if (!jobId) return;
    try {
      await fetch(`${API}/backtest/auto_setup/jobs/${jobId}`, {
        method: 'DELETE',
      });
    } catch {
      /* ignore */
    }
  };

  const applyBest = () => {
    if (!job?.best) return;
    onApplyBest({ ...base.current_params, ...job.best.genome });
    setAppliedFlash(true);
    window.setTimeout(() => setAppliedFlash(false), 1500);
  };

  const [appliedRow, setAppliedRow] = useState<number | null>(null);
  const applyGenome = (genome: Record<string, unknown>, rowIndex: number) => {
    onApplyBest({ ...base.current_params, ...genome });
    setAppliedRow(rowIndex);
    window.setTimeout(
      () => setAppliedRow(prev => (prev === rowIndex ? null : prev)),
      1500,
    );
  };

  const running = job?.status === 'running';
  const finished = job && job.status !== 'running';

  return (
    <Card withBorder p="md" radius="md">
      <Stack gap="sm">
        <Group justify="space-between">
          <Group gap="xs">
            <Text fw={600}>Auto setup (genetic search)</Text>
            {job && (
              <Badge
                color={
                  job.status === 'done'
                    ? 'teal'
                    : job.status === 'running'
                    ? 'blue'
                    : job.status === 'cancelled'
                    ? 'orange'
                    : 'red'
                }
                variant={running ? 'filled' : 'light'}
              >
                {job.status.toUpperCase()}
              </Badge>
            )}
            {job && (
              <Badge size="xs" variant="light">
                {job.evals_done}/{job.evals_total} evals
              </Badge>
            )}
            {job && (
              <Badge size="xs" variant="light">
                gen {job.current_generation}
              </Badge>
            )}
            {job && (
              <Badge size="xs" variant="light">
                {(job.elapsed_ms / 1000).toFixed(1)}s
              </Badge>
            )}
          </Group>
          <Group gap="xs">
            {!running && (
              <Button color="violet" onClick={start} disabled={selected.size === 0}>
                Run auto setup
              </Button>
            )}
            {running && (
              <Button color="red" variant="light" onClick={cancel}>
                Cancel
              </Button>
            )}
            {job?.best && (
              <Button
                color={appliedFlash ? 'teal' : 'green'}
                variant={appliedFlash ? 'filled' : 'light'}
                onClick={applyBest}
              >
                {appliedFlash ? 'Applied ✓' : 'Apply settings to strategy'}
              </Button>
            )}
          </Group>
        </Group>

        {errorMsg && (
          <Text c="red" size="sm">
            {errorMsg}
          </Text>
        )}

        {!job && (
          <Stack gap="xs">
            <Group grow>
              <NumberInput
                label="Population"
                value={population}
                onChange={v =>
                  setPopulation(Math.max(4, typeof v === 'number' ? v : Number(v) || 4))
                }
                min={4}
                max={512}
                step={2}
              />
              <NumberInput
                label="Generations"
                value={generations}
                onChange={v =>
                  setGenerations(Math.max(1, typeof v === 'number' ? v : Number(v) || 1))
                }
                min={1}
                max={2000}
                step={1}
              />
              <NumberInput
                label="Elitism"
                value={elitism}
                onChange={v =>
                  setElitism(Math.max(0, typeof v === 'number' ? v : Number(v) || 0))
                }
                min={0}
                max={20}
                step={1}
              />
              <NumberInput
                label="Parallel"
                description="Concurrent backtests"
                value={parallel}
                onChange={v =>
                  setParallel(Math.max(1, typeof v === 'number' ? v : Number(v) || 1))
                }
                min={1}
                max={32}
                step={1}
              />
            </Group>
            <Group grow align="end">
              <Select
                label="Fitness metric"
                value={metric}
                onChange={v => v && setMetric(v)}
                data={METRIC_OPTIONS}
              />
              <NumberInput
                label="Patience (early-stop)"
                description="Stop after N stagnant generations. 0 = off."
                value={patience}
                onChange={v =>
                  setPatience(Math.max(0, typeof v === 'number' ? v : Number(v) || 0))
                }
                min={0}
                max={200}
                step={1}
              />
              <Group gap="xs" align="end">
                <Checkbox
                  checked={seedEnabled}
                  onChange={e => setSeedEnabled(e.currentTarget.checked)}
                  label="Fixed seed"
                />
                <NumberInput
                  value={seed}
                  onChange={v => setSeed(typeof v === 'number' ? v : Number(v) || 0)}
                  disabled={!seedEnabled}
                  w={120}
                />
              </Group>
            </Group>
            <Checkbox
              checked={seedFromCurrent}
              onChange={e => setSeedFromCurrent(e.currentTarget.checked)}
              label="Seed first generation with current params (recommended — best can never regress)"
            />

            <Text size="sm" fw={600} mt="xs">
              Tunable parameters ({selected.size} of {tunableDecls.length} selected)
            </Text>
            <ScrollArea.Autosize mah={200}>
              <Table fz="xs" striped highlightOnHover>
                <Table.Thead>
                  <Table.Tr>
                    <Table.Th style={{ width: 32 }}></Table.Th>
                    <Table.Th>Param</Table.Th>
                    <Table.Th>Type</Table.Th>
                    <Table.Th>Min</Table.Th>
                    <Table.Th>Max</Table.Th>
                    <Table.Th>Step</Table.Th>
                    <Table.Th>Current</Table.Th>
                  </Table.Tr>
                </Table.Thead>
                <Table.Tbody>
                  {tunableDecls.map(p => (
                    <Table.Tr key={p.name}>
                      <Table.Td>
                        <Checkbox
                          checked={selected.has(p.name)}
                          onChange={e => {
                            const next = new Set(selected);
                            if (e.currentTarget.checked) next.add(p.name);
                            else next.delete(p.name);
                            setSelected(next);
                          }}
                        />
                      </Table.Td>
                      <Table.Td>
                        <Text size="xs" fw={500}>
                          {p.label || p.name}
                        </Text>
                        <Text size="xs" c="dimmed">
                          {p.name}
                        </Text>
                      </Table.Td>
                      <Table.Td>{p.type}</Table.Td>
                      <Table.Td>{p.min ?? '—'}</Table.Td>
                      <Table.Td>{p.max ?? '—'}</Table.Td>
                      <Table.Td>{p.step ?? '—'}</Table.Td>
                      <Table.Td>
                        <Code>
                          {String(
                            base.current_params[p.name] ?? p.default ?? '',
                          )}
                        </Code>
                      </Table.Td>
                    </Table.Tr>
                  ))}
                </Table.Tbody>
              </Table>
            </ScrollArea.Autosize>
          </Stack>
        )}

        {job && (
          <Stack gap="xs">
            <Progress
              value={job.progress_pct}
              color={
                job.status === 'done'
                  ? 'teal'
                  : job.status === 'cancelled'
                  ? 'orange'
                  : job.status === 'error'
                  ? 'red'
                  : 'blue'
              }
              striped={running}
              animated={running}
            />
            {job.error && (
              <Text c="red" size="sm">
                {job.error}
              </Text>
            )}
            {job.best && (
              <Card withBorder p="xs" radius="sm">
                <Group gap="xs" mb={4}>
                  <Text size="sm" fw={600}>
                    Best so far
                  </Text>
                  <Badge color="teal" variant="light">
                    fitness {job.best.fitness.toFixed(2)}
                  </Badge>
                  {Object.entries(job.best.metrics).map(([k, v]) => (
                    <Badge key={k} size="xs" variant="light">
                      {k}: {typeof v === 'number' ? v.toFixed(2) : String(v)}
                    </Badge>
                  ))}
                </Group>
                <ScrollArea.Autosize mah={140}>
                  <Table fz="xs" striped>
                    <Table.Tbody>
                      {Object.entries(job.best.genome).map(([k, v]) => (
                        <Table.Tr key={k}>
                          <Table.Td style={{ width: '40%' }}>
                            <Text size="xs" fw={500}>
                              {k}
                            </Text>
                          </Table.Td>
                          <Table.Td>
                            <Code>{String(v)}</Code>
                          </Table.Td>
                        </Table.Tr>
                      ))}
                    </Table.Tbody>
                  </Table>
                </ScrollArea.Autosize>
              </Card>
            )}
            {job.history.length > 0 && (
              <ScrollArea.Autosize mah={200}>
                <Table fz="xs" striped highlightOnHover>
                  <Table.Thead>
                    <Table.Tr>
                      <Table.Th>Gen</Table.Th>
                      <Table.Th>Best fit</Table.Th>
                      <Table.Th>Avg fit</Table.Th>
                      <Table.Th>P&L $</Table.Th>
                      <Table.Th>Trades</Table.Th>
                      <Table.Th>MaxDD %</Table.Th>
                      <Table.Th>ms</Table.Th>
                      <Table.Th />
                    </Table.Tr>
                  </Table.Thead>
                  <Table.Tbody>
                    {job.history.map(h => (
                      <Table.Tr key={h.index}>
                        <Table.Td>{h.index}</Table.Td>
                        <Table.Td c="teal">
                          {h.best_fitness.toFixed(2)}
                        </Table.Td>
                        <Table.Td>{h.avg_fitness.toFixed(2)}</Table.Td>
                        <Table.Td>
                          {typeof h.best_metrics.pnl_usd === 'number'
                            ? `$${(h.best_metrics.pnl_usd as number).toFixed(0)}`
                            : '—'}
                        </Table.Td>
                        <Table.Td>
                          {String(h.best_metrics.trades ?? '—')}
                        </Table.Td>
                        <Table.Td>
                          {typeof h.best_metrics.max_drawdown_pct === 'number'
                            ? `${(h.best_metrics.max_drawdown_pct as number).toFixed(2)}%`
                            : '—'}
                        </Table.Td>
                        <Table.Td>{h.elapsed_ms}</Table.Td>
                        <Table.Td>
                          <Button
                            size="compact-xs"
                            variant="light"
                            color={appliedRow === h.index ? 'teal' : 'blue'}
                            disabled={
                              !h.best_genome ||
                              Object.keys(h.best_genome).length === 0
                            }
                            onClick={() => applyGenome(h.best_genome, h.index)}
                          >
                            {appliedRow === h.index ? 'Applied ✓' : 'Apply'}
                          </Button>
                        </Table.Td>
                      </Table.Tr>
                    ))}
                  </Table.Tbody>
                </Table>
              </ScrollArea.Autosize>
            )}
            {finished && (
              <Group>
                <Button
                  variant="light"
                  size="xs"
                  onClick={() => {
                    setJob(null);
                    setJobId(null);
                  }}
                >
                  New run
                </Button>
              </Group>
            )}
          </Stack>
        )}
      </Stack>
    </Card>
  );
}
