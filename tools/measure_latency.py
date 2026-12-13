# -*- coding: utf-8 -*-
"""Замер задержки ответа /predict.

    python tools/measure_latency.py

Пробует живой сервис на localhost:8001. Если он не отвечает — считает
через TestClient в том же процессе, и тогда это нижняя граница: сеть
и сериализация HTTP не входят.

Печатает JSON: n, p50, p95, p99, max, путь замера.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BASE = "http://localhost:8001"
N = 200


def _http(path: str, body: dict | None = None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        BASE + path, data=data,
        headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.load(r)


def via_http() -> tuple[list[float], dict]:
    feats = _http("/features/50001")["features"]
    _http("/predict", feats)  # прогрев
    times = []
    for _ in range(N):
        t0 = time.perf_counter()
        _http("/predict", feats)
        times.append((time.perf_counter() - t0) * 1000)
    return times, feats


def via_testclient() -> tuple[list[float], dict]:
    from fastapi.testclient import TestClient
    from src.api.main import app

    c = TestClient(app)
    feats = c.get("/features/50001").json()["features"]
    c.post("/predict", json=feats)  # прогрев
    times = []
    for _ in range(N):
        t0 = time.perf_counter()
        r = c.post("/predict", json=feats)
        assert r.status_code == 200
        times.append((time.perf_counter() - t0) * 1000)
    return times, feats


def main() -> int:
    try:
        times, _ = via_http()
        how = "http localhost:8001"
    except (urllib.error.URLError, OSError, KeyError, json.JSONDecodeError):
        try:
            times, _ = via_testclient()
            how = "in-process TestClient (нижняя граница)"
        except Exception as exc:  # noqa: BLE001
            print(json.dumps({"error": str(exc)[:200]}))
            return 1

    times.sort()
    out = {
        "n": len(times),
        "p50": round(statistics.median(times), 2),
        "p95": round(times[int(len(times) * 0.95) - 1], 2),
        "p99": round(times[int(len(times) * 0.99) - 1], 2),
        "max": round(max(times), 2),
        "how": how,
    }
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
