# HiFi — Navigation Map

An OpenAI-compatible LLM proxy. FastAPI + uvicorn. Forwards requests to
OpenAI-style HTTP backends or to local/managed `llama-server` subprocesses,
with backend health probing, hot config reload on SIGHUP, auth, rate limiting,
body-size limits, request tracing, and metrics.

## Entry Points
- **CLI / process entry** — `main.py:run()` (invoked by `__main__` + argparse `--config/-c`). Bootstraps config, installs the SIGHUP reload handler, wraps the app in `ConfigReloadableApp`, starts uvicorn, and does async cleanup on exit.
- **Wrapper script** — `hifi` (top-level, executable). Prepend venv to PATH and exec `python main.py` inside `.venv`. Use this to run the proxy.
- **ASGI app factory** — `proxy/app.py:create_app()` — builds the FastAPI app, mounts the middleware stack, registers routes, lifespan, health + metrics endpoints.
- **HTTP routes** — `proxy/router.py` — `list_models`, `chat_completions`, `embeddings`, `completions`. This is where incoming API requests land.

## Module Map
| Module | Directory | Owns |
|---|---|---|
| `adapters/` | `adapters/` | Forwarding to model backends (streaming + JSON), request/header building, backend error normalisation, adapter registry/decorator. |
| `proxy/` | `proxy/` | The HTTP server: routing, middleware stack, backend health probing, metrics, local llama-server process management, hot-reload wrapper. |
| `config/` | `config/` | Pydantic config schema, YAML loading + env-var expansion, global config registry (`get`/`set`). |
| `tools/` | `tools/` | `difftap` — standalone HTTP traffic diffing/comparison tool for comparing backend responses. |
| `tests/` | `tests/` | pytest suite (ASGI client via `conftest.py` fixtures). |
| `docs/` | `docs/` | API-comparison & design notes (OpenAI vs llama-server params, reasoning params, hot-reload plan). |

## Where To Find X
- **Add an OpenAI-compatible route** (`/v1/chat/completions`, etc.) → `proxy/router.py`
- **Add a middleware** (auth, rate-limit, body-size, request-id, access-log) → `proxy/middleware/*.py` + wire in `proxy/app.py` (`_middleware_stack` / `create_app`)
- **Auth / API-key validation** → `proxy/middleware/auth.py`
- **Rate limiting** → `proxy/middleware/rate_limit.py`
- **Request body size limit** → `proxy/middleware/body_size.py`
- **Request-ID propagation** → `proxy/middleware/request_id.py`
- **Access logs** → `proxy/middleware/access_log.py`
- **Forward to an OpenAI-compatible HTTP backend** → `adapters/base.py` (`OpenAICompatibleAdapter`)
- **Add a new backend adapter type** (llama.cpp, managed llama-server) → `adapters/llama_cpp.py`, `adapters/managed_llama.py` — **must register via `register_adapter` in `adapters/__init__.py`**
- **Config schema / add a config field** → `config/schema.py` (Pydantic models)
- **Config loading, YAML + env expansion** → `config/loader.py`
- **Read/write global config at runtime** → `config/__init__.py` (`get`/`set`)
- **Backend health checks / liveness** → `proxy/health.py`
- **Metrics (Prometheus text format)** → `proxy/metrics.py`
- **Local llama-server process management** (spawn, restart limits, shutdown) → `proxy/process_manager.py`
- **Hot reload (SIGHUP → swap ASGI app)** → `proxy/reloadable.py` + `main.py:_reload`
- **App bootstrap / signal handling** → `main.py`
- **Test fixtures / ASGI client** → `tests/conftest.py`, `tests/fixtures/`
- **OpenAI vs llama-server param docs** → `docs/openai-vs-llama-server-api-comparison.md`

## Non-Obvious Constraints
- **Config is process-global**, not per-request: it lives in the `config` registry (`get`/`set`) and is read by the router/adapters. Changing it means updating the global registry.
- **Hot reload swaps the app, never replaces the object**: `main.py` always hands uvicorn the same `ConfigReloadableApp` instance and calls `.reload()` on SIGHUP. Don't hand uvicorn a freshly-constructed app at runtime.
- **Restart the health probe when the model list changes** (reload path): the probe must be restarted so it targets the updated backends, not left running against a stale list.
- **Adapters register by decorator** (`register_adapter` in `adapters/__init__.py`); new backends must register or `get_adapter` won't find them.
- **Streaming fidelity is a first-class concern** — `tests/test_streaming_fidelity.py` is the largest test file; preserve byte-for-byte streaming behaviour when editing adapters/router.
- **Managed backends are subprocesses**: `ManagedLlamaAdapter` shells out to `llama-server`; `ProcessManager` enforces restart limits and owns clean shutdown. Keep spawn/kill lifecycle tidy.
- **Env vars expand inside config values** (`_expand_envs` in `config/loader.py`) — `${VAR}` style substitution happens at load time.
- **Default model params are injected** by the proxy (see `test_default_params.py`); preserve default-merging behaviour when changing request bodies.
- **Tests run against the ASGI app** via httpx in `conftest.py` — new route/middleware changes should get a corresponding test in `tests/`.
