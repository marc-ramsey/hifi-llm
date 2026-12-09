"""E2E tests for health probe behavior.

Verifies that periodic health probes run, update the /health/models endpoint,
and correctly restart after SIGHUP config reload (Fix #1).
"""

from __future__ import annotations

import asyncio
import json
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import requests

from config.schema import ModelConfig
from proxy.health import collect_health, HealthStatus

from .conftest import find_free_port


# ── Auth-aware probe (regression: api_key must reach the health probe) ───────
#
# A backend like strata/corsair:8085 requires Authorization: Bearer on /v1/models.
# Before the fix, _probe_single never sent the model's api_key, so every
# auth-protected backend returned 401, was marked UNHEALTHY, and its models
# showed as "unloaded" in /v1/models even though real chat completions worked.


class _AuthRecordingHandler(BaseHTTPRequestHandler):
    """Answers /v1/models only when a correct Bearer token is presented."""

    required_key: str = ""

    def do_GET(self):  # noqa: N802
        if "/models" in self.path:
            if self.headers.get("Authorization") == f"Bearer {self.required_key}":
                body = json.dumps({
                    "object": "list",
                    "data": [{"id": "qwen4-35b", "object": "model", "created": 0}],
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                body = json.dumps({"error": {"message": "missing or wrong API key"}}).encode()
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, *args):  # type: ignore[override]
        pass


@pytest.fixture(scope="module")
def auth_backend():
    key = "strata-test-key"
    _AuthRecordingHandler.required_key = key
    port = find_free_port()
    server = HTTPServer(("127.0.0.1", port), _AuthRecordingHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{port}", key
    server.shutdown()


class TestHealthProbeAuth:
    def test_probe_is_healthy_when_key_sent(self, auth_backend):
        url, key = auth_backend
        mc = ModelConfig(name="strata-model", url=url, api_key=key)
        report = asyncio.run(collect_health([mc]))
        assert report.backends[0].status == HealthStatus.HEALTHY

    def test_probe_is_unhealthy_without_key(self, auth_backend):
        """Without the key the backend 401s — proves the key is what matters."""
        url, _key = auth_backend
        mc = ModelConfig(name="strata-model-nokey", url=url, api_key=None)
        report = asyncio.run(collect_health([mc]))
        assert report.backends[0].status == HealthStatus.UNHEALTHY


class TestHealthProbe:
    def test_health_endpoint_includes_models(self, proxy):
        """The /health endpoint should report backend health for configured models."""
        port, _ = proxy

        # Wait a couple probe cycles (interval is 2s by default)
        time.sleep(5)

        resp = requests.get(f"http://127.0.0.1:{port}/health?models=true")
        assert resp.status_code == 200
        data = resp.json()
        assert "models" in data
        # The proxy fixture has 3 models, all should appear
        assert len(data["models"]) == 3
        for model_name in ["gemma-4-26B-instruct", "qwen3.6-35B-instruct", "nomic-embed"]:
            assert model_name in data["models"], f"Model {model_name} missing from health report"

    def test_health_probe_reports_status(self, proxy):
        """Health probes should report healthy status for working backends."""
        port, _ = proxy

        time.sleep(5)

        resp = requests.get(f"http://127.0.0.1:{port}/health?models=true")
        data = resp.json()
        for model_name, info in data["models"].items():
            assert info["status"] == "healthy", \
                f"Expected {model_name} to be healthy, got {info['status']}"

    def test_health_probe_restarts_after_sighup(self, proxy, write_config, backend_url):
        """After SIGHUP, the health probe task should restart with the new model list.

        This is the regression test for the bug where restart_health_probe()
        cancelled the old task but never created a new one, causing probes to
        silently stop after config reload.
        """
        port, proc = proxy

        # Step 1: Wait for initial probes to run and capture baseline
        time.sleep(5)

        resp = requests.get(f"http://127.0.0.1:{port}/health?models=true")
        assert resp.status_code == 200
        initial_models = set(resp.json()["models"].keys())
        assert len(initial_models) >= 3, f"Expected at least 3 models in health, got {initial_models}"

        # Step 2: Write a new config with an additional model
        new_config = f"""
listen:
  host: 0.0.0.0
  port: {port}

auth:
  api_key: null

models:
  - name: "gemma-4-26B-instruct"
    url: "{backend_url}"
    default_params: {{}}

  - name: "qwen3.6-35B-instruct"
    url: "{backend_url}"
    default_params: {{}}

  - name: "nomic-embed"
    url: "{backend_url}"
    default_params: {{}}

  - name: "added-via-sighup"
    url: "{backend_url}"
    default_params: {{}}

static_files: []
"""
        write_config(new_config)

        # Step 3: Send SIGHUP to trigger reload
        proc.send_signal(signal.SIGHUP)
        time.sleep(1)

        # Step 4: Wait for the restarted probe cycle (up to 5s for interval + latency)
        time.sleep(5)

        # Step 5: Verify the new model appears in health report
        resp = requests.get(f"http://127.0.0.1:{port}/health?models=true")
        assert resp.status_code == 200
        reload_models = set(resp.json()["models"].keys())

        # The new model should be present — this would fail if probes stopped after SIGHUP
        assert "added-via-sighup" in reload_models, \
            f"New model 'added-via-sighup' not found in health report after SIGHUP. " \
            f"Models: {reload_models}. Health probe likely did not restart."

        # Original models should still be there too
        assert initial_models <= reload_models, \
            f"Original models missing after reload. Was: {initial_models}, Now: {reload_models}"
