# SMC Trading Lab

Smart-Money-Concepts strategy lab: download Binance aggTrades, replay
historical bars through pluggable strategies, and visualise live backtests
in the browser.

The repo is split in three independent pieces wired together by Docker
Compose:

| Service    | Stack                                        | Port |
| ---------- | -------------------------------------------- | ---- |
| `db`       | Postgres 15                                  | 5432 |
| `backend`  | FastAPI + asyncio + pandas / pandas-ta       | 8000 |
| `frontend` | React 18 + Vite + Mantine + lightweight-charts | 5173 |

> Helper scripts at the repo root (`smc_optimizer.py`, `metrics_calculator.py`,
> `visualizer.py`) are the original offline notebook-style tooling. They're
> kept as a reference for the live port in `backend/app/engine/strategies/`.

---

## Quick start (Docker, recommended)

Prerequisites:

- Docker Desktop / Docker Engine **24+** with Compose v2 (`docker compose …`).
- ~2 GB free disk for the images, plus whatever you cache under `data/`.
- Free TCP ports `5173` (frontend), `8000` (backend), `5432` (Postgres).

```bash
git clone <this-repo> smc && cd smc

# build images + start db / backend / frontend in the background
docker compose up -d --build

# follow logs until you see "Uvicorn running" and "VITE ready"
docker compose logs -f backend frontend
```

The first `up -d --build` does **all** dependency installation for you:

- `backend/Dockerfile` → `pip install -r requirements.txt` (FastAPI, pandas,
  pandas-ta, ccxt, pyarrow, sqlalchemy, psycopg2-binary, websockets, …).
- `frontend/Dockerfile` → `yarn install` against [`frontend/package.json`](frontend/package.json) / [`frontend/yarn.lock`](frontend/yarn.lock)
  (React 18, Mantine 7, lightweight-charts 5, react-query, axios, zod, …).
- `db` pulls `postgres:15-alpine`; the schema is created on first request.

Source code is bind-mounted, so editing on the host triggers
`uvicorn --reload` for the backend and Vite HMR for the frontend — no
rebuild needed for code changes.

When you add a new Python or yarn dependency you do need a rebuild:

```bash
docker compose build backend         # after editing backend/requirements.txt
docker compose build frontend        # after editing frontend/package.json
# or do both at once:
docker compose up -d --build
```

You can also install a single package into a running container without a
full rebuild (handy for spiking, but commit the manifest afterwards):

```bash
docker compose exec backend pip install <pkg>
docker compose exec frontend yarn add <pkg>
# Vite caches optimised deps — clear it after adding yarn packages:
docker compose exec frontend rm -rf node_modules/.vite
docker compose restart frontend
```

Then open:

- Frontend: <http://localhost:5173>
- Backend API: <http://localhost:8000/docs> (FastAPI Swagger UI)
- Health check: <http://localhost:8000/api/health>

Useful commands:

```bash
docker compose logs -f backend     # follow backend logs
docker compose logs -f frontend    # follow Vite logs
docker compose restart backend     # picks up Python changes (also auto-reloads)
docker compose down                # stop everything
docker compose down -v             # stop AND wipe Postgres volume
```

The backend hot-reloads on `.py` changes (`uvicorn --reload`). The frontend
hot-reloads via Vite. Source code is bind-mounted, so editing on the host is
enough.

---

## Local dev (without Docker)

You can run the backend and the frontend directly on your machine if you
prefer. Postgres is still easiest in Docker:

```bash
docker compose up -d db
```

### Backend

Requires Python **3.13** (matches the Docker image). 3.11+ should also work
but is untested.

```bash
cd backend

# 1) create + activate a virtual env
python3.13 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 2) install Python deps
pip install --upgrade pip
pip install -r requirements.txt

# 3) point the app at the Postgres started above
export DATABASE_URL=postgresql://algouser:algopassword@localhost:5432/algodb

# 4) run with hot-reload
uvicorn app.main:app --reload --port 8000
```

`pandas-ta` pulls in `numpy`/`scipy`; on Apple Silicon make sure your
Python is the arm64 build (`python -c "import platform; print(platform.machine())"`
should print `arm64`).

### Frontend

Requires **Node 20+** and **Yarn 1.x** (Classic). The repo's lockfile is
`frontend/yarn.lock` — please don't mix npm in.

```bash
cd frontend

# install deps
yarn install

# start the Vite dev server, exposed on the LAN
yarn dev --host
```

The frontend talks to <http://localhost:8000> by default. Override with an
env var if your backend lives elsewhere:

```bash
echo "VITE_API_URL=http://my-host:8000" > .env.local
```

Production build:

```bash
yarn build      # type-checks with tsc, then bundles with vite
yarn preview    # serves the built bundle locally for sanity-check
```

---

## Using the app

The app is built around two flows: **caching market data** and **running a
backtest**.

### 1. Pick pairs and a date range

In the **Backtest** tab:

1. Choose one or more pairs in the *Trading Pairs* multi-select.
2. Pick a strategy. The form below (*Strategy parameters*) is rendered
   dynamically from the strategy's declaration — every knob the strategy
   exposes shows up here. Optional knobs have an enable/disable switch.
3. Set the start/end date and the bank / per-trade size.

Per-strategy parameter overrides are persisted in `localStorage`, so
switching between strategies preserves your tuning.

### 2. Cache the data

Each selected pair shows a small status card with `have / total months` and
a **Download** button. Click it to fetch the missing months of Binance
aggTrades. Progress is streamed live (per-month + per-byte). Cached files
live under `data/binance/aggTrades/<SYMBOL>/<YYYY-MM>.parquet` and are
**ignored by git**.

### 3. Run live

Once every selected pair shows "All data cached", press **Run live
backtest**. This opens a WebSocket to `/backtest/stream` and:

- replays the LTF bars one tick at a time;
- draws the candle chart (lightweight-charts) and updates per-symbol stats;
- shows entries/exits/partials as markers, per-trade visibility checkboxes;
- supports pause/resume and a speed slider (up to 10 B ticks/s — i.e. as
  fast as the backend can crunch).

The chart can either keep all history visible (toggle off "Show window") or
keep a sliding window of the last *N* days, configurable via the day input
next to the toggle.

---

## Adding a new strategy

Strategies live in [`backend/app/engine/strategies/`](backend/app/engine/strategies/).
Each is a single Python module that subclasses
[`BaseStrategy`](backend/app/engine/strategy_base.py) and is registered with
the global registry via `@register_strategy`.

Minimum contract:

```python
from app.engine.strategy_base import (
    BaseStrategy, ParamType, StrategyDeclaration, StrategyParam,
)
from app.engine.strategy_registry import register_strategy


@register_strategy
class MyStrategy(BaseStrategy):
    @classmethod
    def declare(cls) -> StrategyDeclaration:
        return StrategyDeclaration(
            id="my_strategy",
            name="My Strategy",
            htf_timeframe="1d",
            ltf_timeframe="1h",
            params=[
                StrategyParam("rr", ParamType.FLOAT, 2.0, label="Risk:Reward"),
                StrategyParam(
                    "trail_pct", ParamType.FLOAT, 1.5,
                    label="Trail %", optional=True,
                ),
            ],
        )

    def on_data(self, htf_df, ltf_df):
        # return {"action": "LONG"|"SHORT", "price", "sl", "tp", ...} or None
        ...

    def on_position_check(self, position, bar, fee=0.0):
        # owned exit logic; return {"reason", "exit_price", "ret_pct",
        # "fraction"} or None
        ...
```

Important details:

- `params` declared here are auto-served by `GET /strategies` and rendered
  on the frontend without any UI changes.
- Mark a knob `optional=True` to give the user an explicit on/off toggle in
  the UI; when off, the value arrives at the strategy as `None`.
- Drop the file into `app/engine/strategies/` — `app/engine/strategies/__init__.py`
  imports the package, which triggers `@register_strategy` side-effects.
- `sl` is **mandatory** on every entry signal; `BaseStrategy.before_position_enter`
  will raise if you forget it.

---

## Project layout

```text
.
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI app, /strategies, /backtest/*
│   │   ├── backtest/streamer.py     # WS /backtest/stream live replay
│   │   └── engine/
│   │       ├── strategy_base.py     # BaseStrategy, StrategyParam, ParamType
│   │       ├── strategy_registry.py # @register_strategy
│   │       ├── strategies/          # bundled strategies (one file each)
│   │       └── trading_engine.py    # live trading engine (paper / real)
│   └── requirements.txt
├── frontend/
│   └── src/components/
│       ├── Backtest.tsx             # form + dynamic strategy params
│       └── BacktestStreamPanel.tsx  # WS client + lightweight-charts
├── docker-compose.yml
├── data/                            # (git-ignored) Binance cache + parquet
└── smc_optimizer.py                 # offline reference implementation
```

---

## Troubleshooting

- **`/api/health` returns 502** — backend container hasn't finished
  booting. `docker compose logs -f backend`.
- **Vite shows `failed to resolve import`** — clear the cache:
  `docker compose exec frontend rm -rf node_modules/.vite && docker compose restart frontend`.
- **Postgres data corrupted between branches** — drop the volume:
  `docker compose down -v`.
- **No strategies in the dropdown** — the registry is populated by importing
  `app.engine.strategies`. Make sure your new module is reachable from
  `app/engine/strategies/__init__.py`.
- **Backtest is "stuck" at 0%** — you probably haven't downloaded the months
  for that pair / range yet. Check the per-pair status card.
