"""Auto-setup: a small genetic algorithm that searches for strategy
parameter sets which maximise a chosen fitness metric, by repeatedly
running the quiet (HTTP) backtest engine with different param genomes.

Design goals:

* Reuse the existing prep cache: data arrays are keyed by
  (symbol, range, timeframes), not by strategy params, so every
  individual evaluation hits the cache after the first generation.
* Run evaluations in a thread pool so the asyncio event loop stays
  responsive and the job manager can report progress / accept cancel.
* Cache evaluated genomes by their tuple of values to avoid wasting
  CPU re-running an already-seen combination (common after elitism +
  small mutations).

The GA is deliberately simple: tournament selection + uniform crossover
+ gaussian / categorical mutation, with elitism. That is more than
enough for a 5-25 dimensional, noisy-but-deterministic search space.
"""
from __future__ import annotations

import asyncio
import logging
import random
import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.backtest.streamer import run_quiet_backtest


log = logging.getLogger("smc.auto_setup")


# ---------------------------------------------------------------------------
# Search-space schema
# ---------------------------------------------------------------------------

@dataclass
class ParamSpec:
    """One tunable strategy parameter."""

    name: str
    type: str  # "int" | "float" | "bool" | "choice"
    # For numeric:
    low: Optional[float] = None
    high: Optional[float] = None
    step: Optional[float] = None  # quantisation
    # For "choice":
    choices: Optional[List[Any]] = None

    def random(self, rng: random.Random) -> Any:
        if self.type == "bool":
            return rng.random() < 0.5
        if self.type == "choice":
            return rng.choice(self.choices or [None])
        if self.type == "int":
            lo = int(self.low or 0)
            hi = int(self.high or 0)
            return rng.randint(lo, hi)
        # float
        lo = float(self.low or 0.0)
        hi = float(self.high or 1.0)
        v = rng.uniform(lo, hi)
        return self._quantise(v)

    def mutate(self, value: Any, rng: random.Random, sigma: float = 0.15) -> Any:
        """Gaussian-ish mutation, clipped to bounds. ``sigma`` is the
        fraction of the range used as standard deviation."""
        if self.type == "bool":
            return not bool(value)
        if self.type == "choice":
            opts = self.choices or [None]
            return rng.choice(opts)
        lo = float(self.low or 0.0)
        hi = float(self.high or 1.0)
        rng_width = max(hi - lo, 1e-9)
        delta = rng.gauss(0.0, sigma * rng_width)
        v = float(value) + delta
        if v < lo:
            v = lo
        if v > hi:
            v = hi
        if self.type == "int":
            return int(round(v))
        return self._quantise(v)

    def _quantise(self, v: float) -> float:
        if not self.step or self.step <= 0:
            return round(v, 6)
        n = round((v - float(self.low or 0.0)) / self.step)
        q = (float(self.low or 0.0)) + n * self.step
        return round(q, 6)


def parse_search_space(raw: Optional[List[Dict[str, Any]]]) -> List[ParamSpec]:
    """Convert the JSON list sent by the client into ``ParamSpec`` objects.

    Unknown / malformed entries are skipped so a single bad item never
    breaks the whole job. Bool params with no min/max default to {True,
    False}; numeric params without bounds are skipped (they would have
    no search space).
    """
    out: List[ParamSpec] = []
    for item in raw or []:
        try:
            name = str(item["name"])
            ptype = str(item.get("type", "float")).lower()
        except Exception:  # noqa: BLE001
            continue
        if ptype == "bool":
            out.append(ParamSpec(name=name, type="bool"))
            continue
        if ptype == "choice":
            choices = item.get("choices") or []
            if not choices:
                continue
            out.append(ParamSpec(name=name, type="choice", choices=list(choices)))
            continue
        if ptype not in ("int", "float"):
            continue
        if "min" not in item or "max" not in item:
            continue
        try:
            low = float(item["min"])
            high = float(item["max"])
        except Exception:  # noqa: BLE001
            continue
        if high <= low:
            continue
        step = item.get("step")
        try:
            step_val = float(step) if step is not None else None
        except Exception:  # noqa: BLE001
            step_val = None
        out.append(
            ParamSpec(name=name, type=ptype, low=low, high=high, step=step_val)
        )
    return out


# ---------------------------------------------------------------------------
# Fitness
# ---------------------------------------------------------------------------

def _fitness(metric: str, result: Dict[str, Any]) -> float:
    """Map a backtest result into a single scalar to maximise.

    Supported metrics:
      * ``pnl_usd`` (default): raw end-of-run dollar P&L.
      * ``pnl_pct``: end-of-run percentage P&L.
      * ``calmar``: pnl_usd / max(max_drawdown_usd, 1.0). Penalises deep
        drawdowns; large wins with small DD score highest.
      * ``pnl_minus_dd``: pnl_pct - max_drawdown_pct.
      * ``win_rate``: weighted by trade count so 1-trade WR=100% does not
        win against 50-trade WR=60%.
      * ``profit_factor``: gross_profit / max(gross_loss, 1). Classic
        trader metric — earns more, loses less wins.
      * ``earn_minus_lose``: gross_profit − 2·gross_loss. Same idea but
        additive: explicit penalty for every $1 lost counts as $2 against
        the score, so the GA strongly prefers strategies that earn a lot
        AND lose little (instead of just net P&L).
    """
    pnl = float(result.get("pnl_usd") or 0.0)
    pnl_pct = float(result.get("pnl_pct") or 0.0)
    dd_usd = float(result.get("max_drawdown_usd") or 0.0)
    dd_pct = float(result.get("max_drawdown_pct") or 0.0)
    n_trades = sum(int(s.get("wins", 0)) + int(s.get("losses", 0))
                   for s in result.get("per_symbol") or [])
    if metric == "pnl_pct":
        return pnl_pct
    if metric == "calmar":
        return pnl / max(dd_usd, 1.0)
    if metric == "pnl_minus_dd":
        return pnl_pct - dd_pct
    if metric == "win_rate":
        wins = sum(int(s.get("wins", 0)) for s in result.get("per_symbol") or [])
        if n_trades == 0:
            return 0.0
        # log-weight so 5 trades 100% < 50 trades 60%
        import math
        return (wins / n_trades) * math.log(1 + n_trades)
    if metric in ("profit_factor", "earn_minus_lose"):
        gross_profit = 0.0
        gross_loss = 0.0  # absolute value of losing trades
        for s in result.get("per_symbol") or []:
            for tr in s.get("trades") or []:
                p = tr.get("pnl_usdt")
                if p is None:
                    continue
                p = float(p)
                if p >= 0:
                    gross_profit += p
                else:
                    gross_loss += -p
        if metric == "profit_factor":
            # No losses yet → reward proportional to profit (avoid +inf
            # which would dominate the GA and break tournament selection).
            if gross_loss < 1.0:
                return gross_profit
            return gross_profit / gross_loss
        # earn_minus_lose: earn more weighs +1, lose more weighs -2.
        return gross_profit - 2.0 * gross_loss
    # default
    return pnl


# ---------------------------------------------------------------------------
# Genome <-> strategy_config helpers
# ---------------------------------------------------------------------------

Genome = Dict[str, Any]


def _genome_key(genome: Genome, specs: List[ParamSpec]) -> Tuple[Any, ...]:
    """Stable, hashable representation of a genome (for cache lookup)."""
    return tuple(genome.get(s.name) for s in specs)


def _random_genome(specs: List[ParamSpec], rng: random.Random) -> Genome:
    return {s.name: s.random(rng) for s in specs}


def _crossover(
    a: Genome, b: Genome, specs: List[ParamSpec], rng: random.Random
) -> Genome:
    """Uniform crossover: each gene comes from parent A or B with p=0.5."""
    return {s.name: (a if rng.random() < 0.5 else b)[s.name] for s in specs}


def _mutate(
    g: Genome,
    specs: List[ParamSpec],
    rng: random.Random,
    rate: float,
    sigma: float,
) -> Genome:
    out: Genome = dict(g)
    for s in specs:
        if rng.random() < rate:
            out[s.name] = s.mutate(out.get(s.name), rng, sigma=sigma)
    return out


# ---------------------------------------------------------------------------
# Job state (mirrors _QuietJob in main.py shape, but for GA runs)
# ---------------------------------------------------------------------------

@dataclass
class Individual:
    genome: Genome
    fitness: float
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerationSummary:
    index: int
    best_fitness: float
    avg_fitness: float
    best_genome: Genome
    best_metrics: Dict[str, Any]
    elapsed_ms: int


@dataclass
class AutoSetupConfig:
    population: int = 16
    generations: int = 10
    elitism: int = 2
    tournament_k: int = 3
    crossover_rate: float = 0.85
    mutation_rate: float = 0.25
    mutation_sigma: float = 0.15
    metric: str = "pnl_usd"
    seed: Optional[int] = None
    parallel: int = 4  # max concurrent backtests per generation
    patience: int = 0  # 0 = disabled; otherwise stop after N stagnant gens


class AutoSetupJob:
    """In-memory state for one running / completed GA job."""

    def __init__(self, job_id: str):
        self.id = job_id
        self.status: str = "running"  # running | done | error | cancelled
        self.error: Optional[str] = None
        self.started_at = time.perf_counter()
        self.finished_at: Optional[float] = None
        self.cancel_requested = False
        self.task: Optional[asyncio.Task] = None
        self.config: Optional[AutoSetupConfig] = None
        self.specs: List[ParamSpec] = []
        self.fixed_params: Dict[str, Any] = {}
        # Live progress
        self.current_generation: int = 0
        self.evals_done: int = 0
        self.evals_total: int = 0
        # History
        self.history: List[GenerationSummary] = []
        self.best: Optional[Individual] = None

    def snapshot(self) -> Dict[str, Any]:
        elapsed = int(((self.finished_at or time.perf_counter()) - self.started_at) * 1000)
        return {
            "id": self.id,
            "status": self.status,
            "error": self.error,
            "elapsed_ms": elapsed,
            "current_generation": self.current_generation,
            "evals_done": self.evals_done,
            "evals_total": self.evals_total,
            "progress_pct": (
                round(self.evals_done / self.evals_total * 100.0, 1)
                if self.evals_total else 0.0
            ),
            "best": (
                {
                    "fitness": self.best.fitness,
                    "genome": self.best.genome,
                    "metrics": self.best.metrics,
                }
                if self.best
                else None
            ),
            "history": [
                {
                    "index": h.index,
                    "best_fitness": h.best_fitness,
                    "avg_fitness": h.avg_fitness,
                    "best_genome": h.best_genome,
                    "best_metrics": h.best_metrics,
                    "elapsed_ms": h.elapsed_ms,
                }
                for h in self.history
            ],
            "config": (
                {
                    "population": self.config.population,
                    "generations": self.config.generations,
                    "elitism": self.config.elitism,
                    "metric": self.config.metric,
                    "mutation_rate": self.config.mutation_rate,
                    "mutation_sigma": self.config.mutation_sigma,
                    "crossover_rate": self.config.crossover_rate,
                    "tournament_k": self.config.tournament_k,
                    "seed": self.config.seed,
                    "parallel": self.config.parallel,
                }
                if self.config
                else None
            ),
            "search_space": [
                {
                    "name": s.name,
                    "type": s.type,
                    "min": s.low,
                    "max": s.high,
                    "step": s.step,
                    "choices": s.choices,
                }
                for s in self.specs
            ],
        }


# ---------------------------------------------------------------------------
# GA driver
# ---------------------------------------------------------------------------

async def run_auto_setup(
    job: AutoSetupJob,
    *,
    symbols: List[str],
    start: date,
    end: date,
    htf_tf: str,
    ltf_tf: str,
    starting_capital: float,
    position_size: float,
    strategy_id: str,
    fixed_params: Dict[str, Any],
    specs: List[ParamSpec],
    config: AutoSetupConfig,
    fee: float = 0.0,
    lookahead: int = 5,
    seed_genome: Optional[Dict[str, Any]] = None,
) -> None:
    """Run the genetic search to completion (or cancellation). Mutates
    ``job`` in place: progress, history and ``job.best``."""
    job.specs = specs
    job.config = config
    job.fixed_params = dict(fixed_params or {})
    rng = random.Random(config.seed)
    if not specs:
        job.status = "error"
        job.error = "Empty search space"
        job.finished_at = time.perf_counter()
        return

    # Plan total work for the progress bar. Cached re-evaluations also
    # tick the counter so the user sees steady forward motion.
    job.evals_total = config.population * config.generations

    def is_cancelled() -> bool:
        return job.cancel_requested

    # Pre-warm the data prep cache: a single sequential pass per symbol
    # populates _PREP_CACHE before we launch parallel evaluations. Without
    # this, ``parallel`` workers × N symbols all attempt to build the same
    # heavy DataFrame from scratch concurrently — RAM blows up and the
    # system freezes. With it, every eval below hits the cache instantly.
    from app.backtest.streamer import QUIET_WARMUP_DAYS, _get_cached_arrays
    quiet_live_parity = bool((fixed_params or {}).get("_quiet_live_parity", True))
    quiet_warmup_days = int((fixed_params or {}).get("_quiet_warmup_days", QUIET_WARMUP_DAYS))
    load_subbars = "counts" if quiet_live_parity else False
    prep_start = start - timedelta(days=quiet_warmup_days)
    prep_end = end + timedelta(days=1)
    for sym in symbols:
        if is_cancelled():
            break
        try:
            await asyncio.to_thread(
                _get_cached_arrays, sym.replace("/", "").upper(),
                prep_start, prep_end, htf_tf, ltf_tf, load_subbars,
            )
        except Exception:  # noqa: BLE001
            log.exception("Auto-setup pre-warm failed for %s", sym)

    # Genome cache: stable tuple key -> (fitness, metrics). Saves work
    # whenever elitism / re-mutation produces a duplicate.
    eval_cache: Dict[Tuple[Any, ...], Tuple[float, Dict[str, Any]]] = {}
    # Concurrency limiter so we do not flood the event loop / CPU with
    # unbounded asyncio.to_thread workers when population is large.
    sem = asyncio.Semaphore(max(1, int(config.parallel)))

    async def evaluate(genome: Genome) -> Individual:
        key = _genome_key(genome, specs)
        cached = eval_cache.get(key)
        if cached is not None:
            fit, metrics = cached
            job.evals_done += 1
            return Individual(genome=genome, fitness=fit, metrics=metrics)
        cfg = dict(job.fixed_params)
        cfg.update(genome)
        async with sem:
            if is_cancelled():
                return Individual(genome=genome, fitness=float("-inf"), metrics={})
            try:
                result = await run_quiet_backtest(
                    symbols=symbols,
                    start=start,
                    end=end,
                    htf_tf=htf_tf,
                    ltf_tf=ltf_tf,
                    starting_capital=starting_capital,
                    position_size=position_size,
                    strategy_config=cfg,
                    fee=fee,
                    lookahead=lookahead,
                    include_candles=False,
                    strategy_id=strategy_id,
                    should_stop=is_cancelled,
                )
            except Exception as exc:  # noqa: BLE001
                log.exception("Auto-setup eval failed for genome %s", genome)
                eval_cache[key] = (float("-inf"), {"error": str(exc)})
                job.evals_done += 1
                return Individual(genome=genome, fitness=float("-inf"),
                                  metrics={"error": str(exc)})
        fit = _fitness(config.metric, result)
        metrics = {
            "pnl_usd": result.get("pnl_usd"),
            "pnl_pct": result.get("pnl_pct"),
            "max_drawdown_usd": result.get("max_drawdown_usd"),
            "max_drawdown_pct": result.get("max_drawdown_pct"),
            "trades": sum(int(s.get("wins", 0)) + int(s.get("losses", 0))
                          for s in result.get("per_symbol") or []),
            "wins": sum(int(s.get("wins", 0)) for s in result.get("per_symbol") or []),
            "losses": sum(int(s.get("losses", 0)) for s in result.get("per_symbol") or []),
        }
        eval_cache[key] = (fit, metrics)
        job.evals_done += 1
        return Individual(genome=genome, fitness=fit, metrics=metrics)

    # Initial random population.
    population: List[Individual] = []
    init_genomes = [_random_genome(specs, rng) for _ in range(config.population)]
    # Seed slot #0 with the user's current params so the first generation
    # already contains a known-good baseline. This guarantees the GA's
    # "best" never regresses below what the user already had: if no random
    # genome beats it, elitism carries it forward unchanged.
    if seed_genome:
        seeded: Genome = {}
        for s in specs:
            v = seed_genome.get(s.name)
            if v is None:
                seeded[s.name] = s.random(rng)
                continue
            try:
                if s.type == "bool":
                    seeded[s.name] = bool(v)
                elif s.type == "int":
                    iv = int(round(float(v)))
                    if s.low is not None: iv = max(int(s.low), iv)
                    if s.high is not None: iv = min(int(s.high), iv)
                    seeded[s.name] = iv
                elif s.type == "float":
                    fv = float(v)
                    if s.low is not None: fv = max(float(s.low), fv)
                    if s.high is not None: fv = min(float(s.high), fv)
                    seeded[s.name] = s._quantise(fv)
                else:
                    seeded[s.name] = v
            except Exception:  # noqa: BLE001
                seeded[s.name] = s.random(rng)
        if init_genomes:
            init_genomes[0] = seeded

    # Stagnation tracking: if the best fitness has not improved for
    # ``patience`` consecutive generations, stop early (still respects
    # cancel). This lets the user crank generations very high without
    # paying the full cost when the search has already converged.
    stagnation: int = 0
    last_best_fit: float = float("-inf")

    def tournament(candidates: List[Individual]) -> Individual:
        k = max(2, min(int(config.tournament_k), len(candidates)))
        picks = rng.sample(candidates, k)
        return max(picks, key=lambda x: x.fitness)

    try:
        for gen_index in range(config.generations):
            if is_cancelled():
                break
            job.current_generation = gen_index + 1
            gen_t0 = time.perf_counter()

            # Build the genomes to evaluate this generation.
            if gen_index == 0:
                pending_genomes = init_genomes
            else:
                # Elitism: carry top-K unchanged.
                elites = sorted(population, key=lambda x: x.fitness, reverse=True)[
                    : max(0, int(config.elitism))
                ]
                next_gen: List[Genome] = [dict(e.genome) for e in elites]
                while len(next_gen) < config.population:
                    parent_a = tournament(population)
                    if rng.random() < config.crossover_rate:
                        parent_b = tournament(population)
                        child = _crossover(parent_a.genome, parent_b.genome, specs, rng)
                    else:
                        child = dict(parent_a.genome)
                    child = _mutate(
                        child, specs, rng,
                        rate=config.mutation_rate, sigma=config.mutation_sigma,
                    )
                    next_gen.append(child)
                pending_genomes = next_gen

            population = await asyncio.gather(*(evaluate(g) for g in pending_genomes))
            if is_cancelled():
                break

            best = max(population, key=lambda x: x.fitness)
            avg = sum(p.fitness for p in population) / max(1, len(population))
            summary = GenerationSummary(
                index=gen_index,
                best_fitness=best.fitness,
                avg_fitness=avg,
                best_genome=dict(best.genome),
                best_metrics=dict(best.metrics),
                elapsed_ms=int((time.perf_counter() - gen_t0) * 1000),
            )
            job.history.append(summary)
            if job.best is None or best.fitness > job.best.fitness:
                job.best = Individual(
                    genome=dict(best.genome),
                    fitness=best.fitness,
                    metrics=dict(best.metrics),
                )

            # Early-stop if no improvement for ``patience`` generations.
            if best.fitness > last_best_fit + 1e-9:
                stagnation = 0
                last_best_fit = best.fitness
            else:
                stagnation += 1
            if config.patience > 0 and stagnation >= config.patience:
                log.info(
                    "Auto-setup %s early-stopping after %d stagnant gens (best=%.4f)",
                    job.id, stagnation, last_best_fit,
                )
                break

        if job.cancel_requested:
            job.status = "cancelled"
        else:
            job.status = "done"
    except asyncio.CancelledError:
        job.status = "cancelled"
        raise
    except Exception as exc:  # noqa: BLE001
        log.exception("Auto-setup job %s failed", job.id)
        job.status = "error"
        job.error = str(exc)
    finally:
        job.finished_at = time.perf_counter()
