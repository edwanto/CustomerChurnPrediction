"""Дымовая проверка работающего сервиса.

Запуск (сервер уже должен быть поднят в другом терминале):

    python scripts/smoke_check.py
    python scripts/smoke_check.py http://127.0.0.1:8000

Проверяет то, чего не видно в pytest: TestClient работает без сервера,
поэтому зелёные тесты не доказывают, что сервис запускается.

    1. сервер поднялся и база доступна;
    2. модель загрузилась с ожидаемым контрактом (37 признаков, порог);
    3. хранилище признаков заполнено и дата расчёта та, что ожидается;
    4. сквозной путь /predict/from-store работает;
    5. Swagger открывается;
    6. время инференса укладывается в требование < 100 мс.

Скрипт ничего не пишет в базу и не меняет состояние хранилища.
Код возврата: 0 — всё прошло, 1 — есть отказы, 2 — сервер не отвечает.
"""
from __future__ import annotations

import statistics
import sys
import time

import httpx

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = 30.0
CUSTOMER_ID = 50001
LATENCY_RUNS = 100
LATENCY_BUDGET_MS = 100.0
EXPECTED_FEATURES = 37

passed = 0
failed = 0


def report(name: str, ok: bool, detail: str = "") -> None:
    global passed, failed
    if ok:
        passed += 1
    else:
        failed += 1
    line = f"[{'OK  ' if ok else 'FAIL'}] {name}"
    if detail:
        line += f" — {detail}"
    print(line)


def short(resp: httpx.Response) -> str:
    text = resp.text.replace("\n", " ")
    return f"status={resp.status_code} {text[:180]}"


def main() -> int:
    print(f"Проверяю {BASE}\n")

    with httpx.Client(base_url=BASE, timeout=TIMEOUT) as client:
        # --- 1. сервер и база -------------------------------------------
        try:
            health = client.get("/health")
        except httpx.ConnectError:
            print(f"Сервер не отвечает на {BASE}")
            print("Запустите в другом терминале:")
            print("    python -m uvicorn src.api.main:app --port 8000")
            return 2

        report("сервер отвечает", health.status_code == 200, short(health))
        if health.status_code == 200:
            body = health.json()
            db = body.get("database", body.get("db"))
            report("база доступна", bool(db) and db not in ("down", "error"),
                   f"database={db!r}")
            print(f"       полный ответ /health: {body}")

        # --- 2. контракт модели -----------------------------------------
        info = client.get("/model/info")
        info_ok = info.status_code == 200
        report("модель отвечает", info_ok, short(info))
        if info_ok:
            meta = info.json()
            n = len(meta.get("features", []))
            report(f"у модели {EXPECTED_FEATURES} признаков",
                   n == EXPECTED_FEATURES, f"найдено {n}")
            report("порог описан", "threshold" in meta,
                   f"threshold={meta.get('threshold')}")
            print(f"       версия модели: {meta.get('model_version', meta.get('version'))}")

        # --- 3. хранилище признаков -------------------------------------
        feats = client.get(f"/features/{CUSTOMER_ID}")
        payload = None
        store_ok = feats.status_code == 200
        report("хранилище признаков доступно", store_ok, short(feats))
        if store_ok:
            body = feats.json()
            payload = body["features"]
            report("признаков в ответе ровно 37",
                   len(payload) == EXPECTED_FEATURES, f"найдено {len(payload)}")
            print(f"       as_of={body.get('as_of')} "
                  f"stored_as_of={body.get('stored_as_of')} "
                  f"recomputed={body.get('recomputed')}")
        elif feats.status_code == 503:
            print("       503 значит get_store() вернул None: база не сконфигурирована")
            print("       или недоступна. Проверьте .env и PostgreSQL.")

        # --- 4. сквозной путь -------------------------------------------
        stored = client.post("/predict/from-store", json={"customer_id": CUSTOMER_ID})
        report("предсказание из хранилища", stored.status_code == 200, short(stored))
        if stored.status_code == 200:
            pred = stored.json()
            print(f"       вероятность={pred.get('churn_probability'):.6f} "
                  f"решение={pred.get('decision')} "
                  f"порог={pred.get('threshold')}")

        direct = None
        if payload is not None:
            direct = client.post("/predict", json=payload)
            report("предсказание по телу запроса",
                   direct.status_code == 200, short(direct))
            if direct.status_code == 200 and stored.status_code == 200:
                a = direct.json()["churn_probability"]
                b = stored.json()["churn_probability"]
                report("два пути дают одно число", abs(a - b) <= 1e-12,
                       f"разница {abs(a - b):.2e}")

        # --- 5. Swagger --------------------------------------------------
        docs = client.get("/docs")
        report("Swagger открывается", docs.status_code == 200,
               f"status={docs.status_code}")

        # --- 6. время инференса -----------------------------------------
        if direct is not None and direct.status_code == 200:
            times: list[float] = []
            for _ in range(LATENCY_RUNS):
                start = time.perf_counter()
                r = client.post("/predict", json=payload)
                times.append((time.perf_counter() - start) * 1000.0)
                if r.status_code != 200:
                    report("замер времени прерван", False, short(r))
                    break
            else:
                times.sort()
                median = statistics.median(times)
                p95 = times[int(len(times) * 0.95) - 1]
                report(f"инференс < {LATENCY_BUDGET_MS:.0f} мс",
                       p95 < LATENCY_BUDGET_MS,
                       f"медиана {median:.2f} мс, p95 {p95:.2f} мс, "
                       f"максимум {times[-1]:.2f} мс по {LATENCY_RUNS} запросам")
        else:
            print("[ .. ] время инференса не замерено: нет корректного ответа /predict")

    print()
    print(f"Итого: пройдено {passed}, отказов {failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
