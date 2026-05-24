from fastapi import FastAPI, Depends, HTTPException, BackgroundTasks, WebSocket
from sqlalchemy.orm import Session
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import asyncio
import logging
import threading
import time
import pandas as pd

from app import database
from app.engine.trading_engine import TradingEngine
# Importing the strategies package registers every bundled strategy in the
# global registry, so /strategies can list them.
from app.engine import strategies as _strategies  # noqa: F401
from app.engine.strategy_registry import list_strategies, get_strategy_class

log = logging.getLogger("smc.main")

app = FastAPI(title="SMC Trading Bot API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class UserCreate(BaseModel):
    username: str

class UserUpdate(BaseModel):
    binance_api_key: str | None = None
    binance_secret_key: str | None = None
    is_simulation: bool | None = None
    bid_amount: float | None = None
    target_symbol: str | None = None
    sim_balance: float | None = None
    real_balance: float | None = None

# Global engine instances. Each entry: { running, started_at, last_tick_at, last_error }.
active_engines: dict[int, dict] = {}

def engine_loop(user_id: int):
    engine = TradingEngine(user_id)
    while active_engines.get(user_id, {}).get("running"):
        try:
            engine.run_tick()
            active_engines[user_id]["last_tick_at"] = time.time()
            active_engines[user_id]["last_error"] = None
        except Exception as exc:  # noqa: BLE001
            active_engines.setdefault(user_id, {})["last_error"] = str(exc)
        time.sleep(60)  # Run every minute

@app.post("/users/")
def create_user(user: UserCreate, db: Session = Depends(database.get_db)):
    db_user = db.query(database.User).filter(database.User.username == user.username).first()
    if db_user:
        return db_user
    new_user = database.User(username=user.username)
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    return new_user

@app.get("/users/{user_id}")
def get_user(user_id: int, db: Session = Depends(database.get_db)):
    return db.query(database.User).filter(database.User.id == user_id).first()

@app.patch("/users/{user_id}")
def update_user(user_id: int, user_update: UserUpdate, db: Session = Depends(database.get_db)):
    db_user = db.query(database.User).filter(database.User.id == user_id).first()
    if not db_user:
        raise HTTPException(status_code=404)
    
    update_data = user_update.dict(exclude_unset=True)
    for key, value in update_data.items():
        setattr(db_user, key, value)
    
    db.commit()
    db.refresh(db_user)
    return db_user

def _engine_status(user_id: int) -> dict:
    info = active_engines.get(user_id) or {}
    return {
        "running": bool(info.get("running")),
        "started_at": info.get("started_at"),
        "last_tick_at": info.get("last_tick_at"),
        "last_error": info.get("last_error"),
    }

@app.post("/engine/{user_id}/start")
def start_engine(user_id: int):
    info = active_engines.get(user_id)
    if info and info.get("running"):
        return {"status": "already running", **_engine_status(user_id)}

    active_engines[user_id] = {
        "running": True,
        "started_at": time.time(),
        "last_tick_at": None,
        "last_error": None,
    }
    thread = threading.Thread(target=engine_loop, args=(user_id,), daemon=True)
    thread.start()
    return {"status": "started", **_engine_status(user_id)}

@app.post("/engine/{user_id}/stop")
def stop_engine(user_id: int):
    if user_id in active_engines:
        active_engines[user_id]["running"] = False
    return {"status": "stopped", **_engine_status(user_id)}

@app.get("/engine/{user_id}/status")
def engine_status(user_id: int):
    return _engine_status(user_id)


@app.post("/engine/{user_id}/emergency-stop")
def engine_emergency_stop(user_id: int, reason: str = "manual"):
    """Force-close every open trade for the user and freeze all strategies.

    Stops the engine loop as well so no new ticks fire after the flatten.
    """
    info = active_engines.get(user_id)
    if info:
        info["running"] = False
    # Build a transient engine to drive the close path - the loop's own engine
    # may be mid-sleep so we cannot wait for it.
    engine = TradingEngine(user_id)
    summary = engine.emergency_stop(reason=reason)
    return {"status": "emergency-stopped", **summary, **_engine_status(user_id)}


@app.get("/strategies")
def list_strategies_endpoint():
    """Self-declared strategies the user can pick in the UI."""
    return [d.to_dict() for d in list_strategies()]


@app.get("/strategies/{strategy_id}")
def get_strategy_endpoint(strategy_id: str):
    try:
        cls = get_strategy_class(strategy_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Unknown strategy '{strategy_id}'")
    return cls.declare().to_dict()


class PairItem(BaseModel):
    symbol: str
    active: bool = True


@app.get("/users/{user_id}/pairs")
def get_pairs(user_id: int, db: Session = Depends(database.get_db)):
    rows = (
        db.query(database.UserPair)
        .filter(database.UserPair.user_id == user_id)
        .order_by(database.UserPair.symbol)
        .all()
    )
    return [{"symbol": r.symbol, "active": r.active} for r in rows]


@app.put("/users/{user_id}/pairs")
def set_pairs(
    user_id: int,
    pairs: list[PairItem],
    db: Session = Depends(database.get_db),
):
    db.query(database.UserPair).filter(database.UserPair.user_id == user_id).delete()
    seen: set[str] = set()
    for p in pairs:
        if p.symbol in seen:
            continue
        seen.add(p.symbol)
        db.add(database.UserPair(user_id=user_id, symbol=p.symbol, active=p.active))
    db.commit()
    return get_pairs(user_id, db)


@app.get("/users/{user_id}/trades")
def get_trades(
    user_id: int,
    limit: int = 200,
    is_simulation: bool | None = None,
    db: Session = Depends(database.get_db),
):
    q = db.query(database.Trade).filter(database.Trade.user_id == user_id)
    if is_simulation is not None:
        q = q.filter(database.Trade.is_simulation == is_simulation)
    rows = q.order_by(database.Trade.timestamp.desc()).limit(limit).all()
    return [
        {
            "id": r.id,
            "symbol": r.symbol,
            "side": r.side,
            "entry_price": r.entry_price,
            "exit_price": r.exit_price,
            "status": r.status,
            "is_simulation": bool(r.is_simulation),
            "timestamp": r.timestamp.isoformat() if r.timestamp else None,
        }
        for r in rows
    ]


@app.get("/users/{user_id}/portfolio")
def get_portfolio(user_id: int, db: Session = Depends(database.get_db)):
    user = db.query(database.User).filter(database.User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404)

    is_sim = bool(user.is_simulation)
    bid = float(user.bid_amount or 0)
    total_balance = float(
        (user.sim_balance if is_sim else user.real_balance) or 0
    )

    active_pairs = (
        db.query(database.UserPair)
        .filter(
            database.UserPair.user_id == user_id,
            database.UserPair.active == True,  # noqa: E712
        )
        .all()
    )
    rotation_target = bid * len(active_pairs)
    # Cap rotation at total available balance.
    rotation = min(rotation_target, total_balance)
    bank = max(0.0, total_balance - rotation)

    open_trades = (
        db.query(database.Trade)
        .filter(
            database.Trade.user_id == user_id,
            database.Trade.status == "OPEN",
            database.Trade.is_simulation == is_sim,
        )
        .all()
    )
    in_trades = min(bid * len(open_trades), rotation)
    free_in_rotation = max(0.0, rotation - in_trades)

    return {
        "mode": "simulation" if is_sim else "real",
        "is_simulation": is_sim,
        "bid_amount": bid,
        "total_balance": total_balance,
        "sim_balance": float(user.sim_balance or 0),
        "real_balance": float(user.real_balance or 0),
        "bank": bank,
        "rotation": rotation,
        "rotation_target": rotation_target,
        "rotation_overflow": max(0.0, rotation_target - total_balance),
        "in_trades": in_trades,
        "free_in_rotation": free_in_rotation,
        "active_pairs": len(active_pairs),
        "open_trades_count": len(open_trades),
        "open_trades": [
            {
                "symbol": t.symbol,
                "side": t.side,
                "entry_price": t.entry_price,
                "timestamp": t.timestamp.isoformat() if t.timestamp else None,
                "allocated": bid,
            }
            for t in open_trades
        ],
    }


import ccxt

_symbols_cache: dict = {"value": [], "ts": 0.0}

@app.get("/symbols/")
def get_symbols():
    now = time.time()
    if _symbols_cache["value"] and now - _symbols_cache["ts"] < 600:
        symbols = sorted(set(_symbols_cache["value"] + binance_data.list_forex_symbols()))
        _symbols_cache["value"] = symbols
        return symbols

    try:
        exchange = ccxt.binance()
        markets = exchange.load_markets()
        crypto_symbols = sorted(
            m["symbol"]
            for m in markets.values()
            if m.get("quote") == "USDT" and m.get("active") and m.get("spot")
        )
    except Exception:
        crypto_symbols = []
    symbols = sorted(set(crypto_symbols + binance_data.list_forex_symbols()))
    _symbols_cache["value"] = symbols
    _symbols_cache["ts"] = now
    return symbols

@app.get("/klines/")
def get_klines(symbol: str, timeframe: str = "1m", limit: int = 300, end_time: int | None = None):
    exchange = ccxt.binance()
    params = {}
    if end_time is not None:
        params["endTime"] = int(end_time)
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe, limit=limit, params=params)
    formatted = []
    for row in ohlcv:
        formatted.append({
            "date": pd.to_datetime(row[0], unit='ms').isoformat(),
            "open": row[1],
            "high": row[2],
            "low": row[3],
            "close": row[4],
            "volume": row[5]
        })
    return formatted


# ---------------------------------------------------------------------------- #
# Backtest endpoints.
# ---------------------------------------------------------------------------- #
import uuid
from datetime import date as _date, datetime as _dt
from app.backtest import binance_data
from app.backtest.runner import run_backtest as _run_backtest

# In-memory job tracking; dies on restart, which is fine — files persist.
_download_jobs: dict[str, binance_data.DownloadJob] = {}
_backtest_results: dict[str, dict] = {}


class BacktestDownloadRequest(BaseModel):
    symbol: str
    start: str  # YYYY-MM-DD
    end: str    # YYYY-MM-DD


class BacktestRunRequest(BaseModel):
    symbols: list[str]
    start: str
    end: str
    htf: str = "1d"
    ltf: str = "1h"
    starting_capital: float = 10000.0
    risk_per_trade: float = 0.01
    rr: float = 2.0
    fee: float = 0.0


def _parse_date(s: str) -> _date:
    return _dt.strptime(s, "%Y-%m-%d").date()


@app.get("/backtest/data/{symbol:path}/status")
def backtest_data_status(symbol: str, start: str, end: str):
    """List which months are already downloaded vs missing for a symbol."""
    s = _parse_date(start)
    e = _parse_date(end)
    have, missing = [], []
    for y, m in binance_data.month_iter(s, e):
        key = f"{y:04d}-{m:02d}"
        (have if binance_data.have_month(symbol, y, m) else missing).append(key)
    return {
        "symbol": binance_data.normalize_symbol(symbol),
        "have_months": have,
        "missing_months": missing,
    }


@app.get("/backtest/data/inventory")
def backtest_data_inventory():
    """All locally cached symbols with their downloaded month ranges."""
    return binance_data.list_cached_symbols()


@app.post("/backtest/data/download")
def backtest_data_download(req: BacktestDownloadRequest):
    s = _parse_date(req.start)
    e = _parse_date(req.end)
    job_id = uuid.uuid4().hex[:12]
    months_total = sum(1 for _ in binance_data.month_iter(s, e))
    job = binance_data.DownloadJob(
        job_id=job_id, symbol=req.symbol, months_total=months_total
    )
    _download_jobs[job_id] = job
    threading.Thread(
        target=binance_data.run_download_job, args=(job, s, e), daemon=True
    ).start()
    return job.to_dict()


@app.get("/backtest/data/jobs")
def backtest_data_jobs_list():
    """Every download job currently tracked in memory (running or finished).

    The frontend uses this on mount to recover progress after a page reload —
    job IDs live only in backend memory, so the client cannot reconstruct
    them from localStorage alone.
    """
    return [job.to_dict() for job in _download_jobs.values()]


@app.get("/backtest/data/jobs/{job_id}")
def backtest_data_job(job_id: str):
    job = _download_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job.to_dict()


@app.post("/backtest/run")
def backtest_run(req: BacktestRunRequest):
    s = _parse_date(req.start)
    e = _parse_date(req.end)
    run_id = uuid.uuid4().hex[:12]

    # Run synchronously. The backtest is CPU-bound but typically finishes in
    # seconds for a few years of 1h candles. If users start running 10y x N
    # symbols this should be moved to a background task.
    result = _run_backtest(
        symbols=req.symbols,
        start=s,
        end=e,
        htf_tf=req.htf,
        ltf_tf=req.ltf,
        starting_capital=req.starting_capital,
        risk_per_trade=req.risk_per_trade,
        rr=req.rr,
        fee=req.fee,
    )
    result["run_id"] = run_id
    _backtest_results[run_id] = result
    return result


@app.get("/backtest/runs/{run_id}")
def backtest_run_get(run_id: str):
    r = _backtest_results.get(run_id)
    if not r:
        raise HTTPException(status_code=404, detail="Run not found")
    return r


from app.backtest.streamer import stream_backtest as _stream_backtest
from app.backtest.streamer import run_quiet_backtest as _run_quiet_backtest


@app.websocket("/backtest/stream")
async def backtest_stream(ws: WebSocket):
    """Live-stream a backtest tick by tick. Client sends initial config then
    can adjust speed/pause via {cmd: 'speed'|'pause'|'stop', value}."""
    await _stream_backtest(ws)


class BacktestQuietRequest(BaseModel):
    symbols: list[str]
    start: str
    end: str
    htf: str = "1d"
    ltf: str = "1h"
    starting_capital: float = 1500.0
    position_size: float = 300.0
    strategy_id: str = "smc_fixed_tp"
    strategy_config: dict | None = None
    fee: float = 0.0
    lookahead: int = 5
    include_candles: bool = True


@app.post("/backtest/quiet")
async def backtest_quiet(req: BacktestQuietRequest):
    """Run the same backtest engine as `/backtest/stream` but synchronously
    on the backend, without WebSocket / sub-tick replay. Returns the full
    result (equity curve, per-symbol trades, excursion analytics) in a
    single JSON. Designed to be ~1000× faster than streaming for users
    who only want the final metrics."""
    s = _parse_date(req.start)
    e = _parse_date(req.end)
    t0 = time.perf_counter()
    result = await _run_quiet_backtest(
        symbols=req.symbols,
        start=s,
        end=e,
        htf_tf=req.htf,
        ltf_tf=req.ltf,
        starting_capital=req.starting_capital,
        position_size=req.position_size,
        strategy_config=req.strategy_config or {},
        fee=req.fee,
        lookahead=req.lookahead,
        include_candles=req.include_candles,
        strategy_id=req.strategy_id,
    )
    result["elapsed_ms"] = int((time.perf_counter() - t0) * 1000)
    return result


# ---------------------------------------------------------------------------
# Quiet-backtest job manager: lets the frontend show real progress and abort
# long-running runs. POST /jobs starts, GET /jobs/{id} polls, DELETE /jobs/{id}
# requests cooperative cancellation. State is in-process memory; jobs survive
# only until the next backend restart.
# ---------------------------------------------------------------------------


class _QuietJob:
    __slots__ = (
        "id",
        "status",
        "phase",
        "progress",
        "total",
        "started_at",
        "finished_at",
        "result",
        "error",
        "cancel_requested",
        "task",
    )

    def __init__(self, job_id: str):
        self.id = job_id
        self.status: str = "running"  # running | done | error | cancelled
        self.phase: str = "prep"  # prep | compute | done
        self.progress: int = 0
        self.total: int = 0
        self.started_at: float = time.perf_counter()
        self.finished_at: float | None = None
        self.result: dict | None = None
        self.error: str | None = None
        self.cancel_requested: bool = False
        self.task = None  # asyncio.Task

    def snapshot(self) -> dict:
        elapsed_ms = int(
            ((self.finished_at or time.perf_counter()) - self.started_at) * 1000
        )
        pct = (self.progress / self.total * 100.0) if self.total > 0 else 0.0
        return {
            "id": self.id,
            "status": self.status,
            "phase": self.phase,
            "progress": self.progress,
            "total": self.total,
            "progress_pct": round(pct, 1),
            "elapsed_ms": elapsed_ms,
            "error": self.error,
            "result": self.result,
        }


_QUIET_JOBS: dict[str, _QuietJob] = {}
_QUIET_JOBS_MAX = 32


def _gc_quiet_jobs() -> None:
    """Drop oldest finished jobs once we exceed the cap."""
    if len(_QUIET_JOBS) <= _QUIET_JOBS_MAX:
        return
    finished = [j for j in _QUIET_JOBS.values() if j.status != "running"]
    finished.sort(key=lambda j: j.finished_at or 0.0)
    while len(_QUIET_JOBS) > _QUIET_JOBS_MAX and finished:
        victim = finished.pop(0)
        _QUIET_JOBS.pop(victim.id, None)


async def _run_quiet_job(job: _QuietJob, req: BacktestQuietRequest) -> None:
    s = _parse_date(req.start)
    e = _parse_date(req.end)

    def _progress(phase: str, i: int, total: int) -> None:
        job.phase = phase
        job.progress = int(i)
        job.total = int(total)

    def _should_stop() -> bool:
        return job.cancel_requested

    try:
        result = await _run_quiet_backtest(
            symbols=req.symbols,
            start=s,
            end=e,
            htf_tf=req.htf,
            ltf_tf=req.ltf,
            starting_capital=req.starting_capital,
            position_size=req.position_size,
            strategy_config=req.strategy_config or {},
            fee=req.fee,
            lookahead=req.lookahead,
            include_candles=req.include_candles,
            strategy_id=req.strategy_id,
            progress_cb=_progress,
            should_stop=_should_stop,
        )
        result["elapsed_ms"] = int((time.perf_counter() - job.started_at) * 1000)
        job.result = result
        if job.cancel_requested or result.get("cancelled"):
            job.status = "cancelled"
        else:
            job.status = "done"
        job.phase = "done"
        if job.total > 0:
            job.progress = job.total
    except asyncio.CancelledError:
        job.status = "cancelled"
        raise
    except BaseException as exc:  # noqa: BLE001
        # BaseException so MemoryError / signal-driven exits from a
        # subprocess child cannot escape and bring down the worker.
        log.exception("Quiet job %s failed", job.id)
        job.status = "error"
        job.error = str(exc)
    finally:
        job.finished_at = time.perf_counter()
        _gc_quiet_jobs()


@app.post("/backtest/quiet/jobs")
async def backtest_quiet_start(req: BacktestQuietRequest) -> dict:
    """Start a quiet backtest in the background and return a job id."""
    job_id = uuid.uuid4().hex[:12]
    job = _QuietJob(job_id)
    _QUIET_JOBS[job_id] = job
    job.task = asyncio.create_task(_run_quiet_job(job, req))
    return {"job_id": job_id, **job.snapshot()}


@app.get("/backtest/quiet/jobs/{job_id}")
async def backtest_quiet_status(job_id: str) -> dict:
    job = _QUIET_JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, f"Unknown job {job_id}")
    return job.snapshot()


@app.delete("/backtest/quiet/jobs/{job_id}")
async def backtest_quiet_cancel(job_id: str) -> dict:
    """Request cooperative cancellation of a running quiet backtest."""
    job = _QUIET_JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, f"Unknown job {job_id}")
    if job.status == "running":
        job.cancel_requested = True
    return job.snapshot()



# ---------------------------------------------------------------------------
# Auto-setup: genetic-algorithm parameter search over `/backtest/quiet` runs.
# Same job-manager pattern as quiet jobs above. Endpoints:
#   POST   /backtest/auto_setup/jobs       — start a search
#   GET    /backtest/auto_setup/jobs/{id}  — poll progress + best-so-far
#   DELETE /backtest/auto_setup/jobs/{id}  — request cooperative cancel
# ---------------------------------------------------------------------------

from app.backtest.auto_setup import (
    AutoSetupConfig,
    AutoSetupJob,
    parse_search_space,
    run_auto_setup,
)


class AutoSetupRequest(BaseModel):
    # Same backtest config as /backtest/quiet
    symbols: list[str]
    start: str
    end: str
    htf: str = "1d"
    ltf: str = "1h"
    starting_capital: float = 1500.0
    position_size: float = 300.0
    strategy_id: str = "smc_fixed_tp"
    # Strategy parameters that should NOT be tuned (kept at user's values).
    fixed_params: dict | None = None
    # Search space: list of {name, type, min?, max?, step?, choices?}.
    search_space: list[dict]
    # GA settings
    population: int = 16
    generations: int = 10
    elitism: int = 2
    tournament_k: int = 3
    crossover_rate: float = 0.85
    mutation_rate: float = 0.25
    mutation_sigma: float = 0.15
    metric: str = "pnl_usd"  # pnl_usd | pnl_pct | calmar | pnl_minus_dd | win_rate
    seed: int | None = None
    parallel: int = 4
    fee: float = 0.0
    lookahead: int = 5
    # If True, seed the first generation with `fixed_params` ∪ current
    # values so the GA's "best" can never regress below the user's
    # baseline (elitism carries it forward).
    seed_from_current: bool = True
    # Optional dict of starting values for the tuned genes (sent by the
    # frontend = currently-applied strategy params). Falls back to
    # `fixed_params` keys when absent.
    seed_genome: dict | None = None
    # Stagnation early-stop: 0 = disabled, otherwise stop after N
    # consecutive generations with no improvement.
    patience: int = 0


_AUTO_JOBS: dict[str, AutoSetupJob] = {}
_AUTO_JOBS_MAX = 16


def _gc_auto_jobs() -> None:
    if len(_AUTO_JOBS) <= _AUTO_JOBS_MAX:
        return
    finished = [j for j in _AUTO_JOBS.values() if j.status != "running"]
    finished.sort(key=lambda j: j.finished_at or 0.0)
    while len(_AUTO_JOBS) > _AUTO_JOBS_MAX and finished:
        victim = finished.pop(0)
        _AUTO_JOBS.pop(victim.id, None)


async def _drive_auto_setup(job: AutoSetupJob, req: AutoSetupRequest) -> None:
    try:
        s = _parse_date(req.start)
        e = _parse_date(req.end)
        specs = parse_search_space(req.search_space)
        if not specs:
            job.status = "error"
            job.error = "Empty / invalid search_space"
            return
        cfg = AutoSetupConfig(
            population=int(req.population),
            generations=int(req.generations),
            elitism=int(req.elitism),
            tournament_k=int(req.tournament_k),
            crossover_rate=float(req.crossover_rate),
            mutation_rate=float(req.mutation_rate),
            mutation_sigma=float(req.mutation_sigma),
            metric=str(req.metric),
            seed=req.seed,
            parallel=int(req.parallel),
            patience=int(req.patience),
        )
        seed_genome: dict | None = None
        if req.seed_from_current:
            seed_genome = dict(req.seed_genome or {})
            # Frontend may send the genes inside fixed_params; merge for safety.
            for k, v in (req.fixed_params or {}).items():
                seed_genome.setdefault(k, v)
        await run_auto_setup(
            job,
            symbols=list(req.symbols),
            start=s,
            end=e,
            htf_tf=req.htf,
            ltf_tf=req.ltf,
            starting_capital=req.starting_capital,
            position_size=req.position_size,
            strategy_id=req.strategy_id,
            fixed_params=req.fixed_params or {},
            specs=specs,
            config=cfg,
            fee=req.fee,
            lookahead=req.lookahead,
            seed_genome=seed_genome,
        )
    finally:
        _gc_auto_jobs()


@app.post("/backtest/auto_setup/jobs")
async def auto_setup_start(req: AutoSetupRequest) -> dict:
    job_id = uuid.uuid4().hex[:12]
    job = AutoSetupJob(job_id)
    _AUTO_JOBS[job_id] = job
    job.task = asyncio.create_task(_drive_auto_setup(job, req))
    return {"job_id": job_id, **job.snapshot()}


@app.get("/backtest/auto_setup/jobs/{job_id}")
async def auto_setup_status(job_id: str) -> dict:
    job = _AUTO_JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, f"Unknown auto-setup job {job_id}")
    return job.snapshot()


@app.delete("/backtest/auto_setup/jobs/{job_id}")
async def auto_setup_cancel(job_id: str) -> dict:
    job = _AUTO_JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, f"Unknown auto-setup job {job_id}")
    if job.status == "running":
        job.cancel_requested = True
    return job.snapshot()
