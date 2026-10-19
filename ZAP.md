# Project Instructions

## Overview
HiFi is an OpenAI-compatible LLM proxy (FastAPI + uvicorn) that forwards chat,
completion, and embedding requests to OpenAI-style HTTP backends or to local /
managed `llama-server` subprocesses. It adds backend health probing, hot config
reload on SIGHUP, API-key auth, rate limiting, request tracing, and Prometheus
metrics on top of a transparent request-forwarding core.

## Build & Test
```
pip install -r requirements.txt      # runtime deps: fastapi, uvicorn, httpx, pydantic, pyyaml
pip install -r requirements-test.txt # test-only deps
./hifi --config <path.yaml>          # run the proxy inside .venv (or: python main.py -c <path>)
pytest                               # run the test suite (config in pytest.ini, testpaths=tests)
```

## Code Style
- Python 3.10+ style: use `from __future__ import annotations` on modules using `X | None` unions (seen in `main.py`, `tools/difftap.py`).
- Full type hints on function signatures; snake_case functions, PascalCase classes.
- Config models are Pydantic v2 (`config/schema.py`) — add fields there, not in dicts.
- Docstrings on public functions/classes; keep async/await explicit.
- Follow existing ruff/black-style formatting (4-space indent, double quotes).
- Match existing middleware shape: a class with a `dispatch`/`__call__` method.

## Architecture
See the Module Map in `.zap/understanding.md`. Data flow:
`HTTP request → proxy/router.py (route + resolve model config) → adapters/* (forward to backend) → response` with `proxy/middleware/*` wrapping the whole pipeline. `config/*` supplies a global registry; `proxy/health.py` probes backends in the background; `proxy/reloadable.py` + SIGHUP (`main.py`) swap the app on config change; `proxy/process_manager.py` manages local llama-server subprocesses.

## Important Files
- `main.py` — process entry point: config load, SIGHUP reload handler, uvicorn bootstrap, async shutdown cleanup.
- `proxy/app.py` — `create_app()` ASGI factory; wires middleware, routes, lifespan, health/metrics endpoints.
- `proxy/router.py` — the four OpenAI-compatible routes; resolves/merges model config and forwards via adapters.
- `adapters/base.py` — `OpenAICompatibleAdapter`: streaming/JSON forwarding, header building, error normalisation.
- `config/schema.py` — Pydantic config models (listen, CORS, auth, rate-limit, model, static files).
- `proxy/health.py` — background health-probe loop and per-backend status.
- `tests/conftest.py` — shared fixtures / ASGI test client used by the whole suite.

## Do Not Touch
- `.venv/` — local virtualenv; never edit or commit.
- Config values in `sample-config.yaml` / live config files — change via the schema + reload, don't hand-edit runtime state.
- The app object identity in `main.py` — uvicorn must always see the same `ConfigReloadableApp` instance; use `.reload()`, don't replace it.
- Streaming byte-handling in `adapters/*` and `proxy/router.py` — streaming fidelity is explicitly tested and regression-guarded.

## Notes
- `docs/` holds OpenAI-vs-llama-server param comparisons and the hot-reload design plan — useful context before changing request bodies or the reload path.
- `tools/difftap.py` is a standalone traffic-diffing helper, not part of the served app.
