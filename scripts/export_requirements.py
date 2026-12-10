"""Собирает requirements.txt по фактическим импортам проекта.

Версия 2. Отличия от первой:

    * читает файлы с utf-8-sig, поэтому BOM больше не ослепляет скрипт;
    * учитывает пакеты, которые нужны при запуске, но не импортируются
      в коде (uvicorn — это команда, psycopg2 — строка подключения,
      pytest-cov — плагин pytest, matplotlib/openpyxl/jupyterlab —
      живут в ноутбуках). Для каждого указана причина;
    * опциональные зависимости (kafka-python, redis) записываются
      закомментированными и не считаются ошибкой;
    * старый файл сохраняется под первым свободным именем .bak / .bak2,
      поэтому прошлая резервная копия не затирается.

Запуск:

    python scripts/export_requirements.py
    python scripts/export_requirements.py --write
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import platform
import sys
from importlib.metadata import PackageNotFoundError, packages_distributions, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRS = ("src", "tests", "scripts")
SKIP_DIRS = {
    "__pycache__", ".venv", ".venv-check", ".git", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", "notebooks", "data", "docs",
}
TARGET = ROOT / "requirements.txt"
LOCAL_MODULES = {"src", "tests", "scripts", "conftest"}

MANUAL_MAP = {
    "sklearn": "scikit-learn",
    "dotenv": "python-dotenv",
    "psycopg2": "psycopg2-binary",
    "yaml": "PyYAML",
    "PIL": "Pillow",
    "dateutil": "python-dateutil",
    "bs4": "beautifulsoup4",
    "imblearn": "imbalanced-learn",
    "kafka": "kafka-python",
    "redis": "redis",
}

# Нужны при запуске или при работе с ноутбуками, но в коде не импортируются.
# Значение: (модуль для проверки установки, зачем нужен).
RUNTIME: dict[str, tuple[str, str]] = {
    "uvicorn[standard]": ("uvicorn", "команда запуска сервиса, а не импорт"),
    "psycopg2-binary": ("psycopg2", "драйвер из строки postgresql+psycopg2"),
    "pytest-cov": ("pytest_cov", "плагин pytest: покрытие для блока 6.1"),
    "matplotlib": ("matplotlib", "графики в ноутбуках"),
    "openpyxl": ("openpyxl", "чтение .xlsx в ноутбуках"),
    "jupyterlab": ("jupyterlab", "среда для notebooks/"),
}

# Не обязательны: без них проект и тесты работают.
OPTIONAL: dict[str, tuple[str, str]] = {
    "kafka-python": ("kafka",
                     "KafkaBus: импорт внутри метода, нужен только с брокером"),
    "redis": ("redis",
              "RedisOnlineStore: альтернатива Postgres для online-хранилища"),
}

GROUPS: list[tuple[str, set[str]]] = [
    ("данные и хранилище",
     {"pandas", "numpy", "pyarrow", "SQLAlchemy", "psycopg2-binary",
      "python-dotenv"}),
    ("модель",
     {"scikit-learn", "scipy", "joblib", "xgboost", "lightgbm", "catboost",
      "shap", "imbalanced-learn"}),
    ("API", {"fastapi", "pydantic", "pydantic-settings", "starlette",
             "uvicorn[standard]", "uvicorn"}),
    ("поток и кэш", {"kafka-python", "confluent-kafka", "redis"}),
    ("ноутбуки и отчёты", {"jupyterlab", "matplotlib", "seaborn", "openpyxl"}),
    ("тесты и покрытие", {"pytest", "pytest-cov", "httpx"}),
]
GROUP_ORDER = [title for title, _ in GROUPS]


def iter_files(directory: Path):
    if not directory.is_dir():
        return
    for path in sorted(directory.rglob("*.py")):
        if any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts):
            continue
        yield path


def imports_of(path: Path) -> set[str]:
    try:
        # utf-8-sig читает и с BOM, и без него
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    except (SyntaxError, UnicodeDecodeError) as exc:
        print(f"  пропущен {path.relative_to(ROOT)}: {exc}")
        return set()

    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level or not node.module:
                continue
            names.add(node.module.split(".")[0])
    return names


def collect() -> tuple[dict[str, set[Path]], set[str], set[str]]:
    stdlib = set(sys.stdlib_module_names)
    local = set(LOCAL_MODULES)
    found: dict[str, set[Path]] = {}

    for entry in ROOT.iterdir():
        if entry.is_dir() and (entry / "__init__.py").exists():
            local.add(entry.name)

    for directory in SOURCE_DIRS:
        for path in iter_files(ROOT / directory):
            for name in imports_of(path):
                found.setdefault(name, set()).add(path.relative_to(ROOT))

    return found, local, stdlib


def to_distribution(name: str) -> str | None:
    candidates = packages_distributions().get(name)
    if candidates:
        return candidates[0]
    return MANUAL_MAP.get(name)


def installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def group_of(package: str) -> str:
    for title, members in GROUPS:
        if package in members:
            return title
    return "прочее"


def sort_key(row: tuple[str, str, str]) -> tuple[int, str]:
    package, _, group = row
    index = GROUP_ORDER.index(group) if group in GROUP_ORDER else len(GROUPS)
    return index, package.lower()


def build():
    """Возвращает: строки (пакет, версия|None, группа), опциональные, проблемы."""
    found, local, stdlib = collect()

    resolved: dict[str, tuple[str | None, str]] = {}
    problems: list[str] = []
    unknown: list[str] = []

    for name, files in sorted(found.items()):
        if name in stdlib or name in local:
            continue
        package = to_distribution(name)
        if package is None:
            unknown.append(name)
            continue
        try:
            ver: str | None = version(package)
        except PackageNotFoundError:
            if package in OPTIONAL:
                ver = None
            else:
                problems.append(
                    f"{package} — импортируется в {sorted(files)[0]}, но не установлен"
                )
                ver = None
        resolved[package] = (ver, str(sorted(files)[0]))

    # пакеты, нужные при запуске, но не видимые по импортам
    added: list[str] = []
    for package, (module, reason) in RUNTIME.items():
        if package in resolved:
            continue
        if not installed(module):
            problems.append(f"{package} — нужен ({reason}), но не установлен")
            resolved[package] = (None, reason)
            continue
        base = package.split("[")[0]
        resolved[package] = (version(base), reason)
        added.append(package)

    optional_rows: list[tuple[str, str | None, str]] = []
    for package, (module, reason) in OPTIONAL.items():
        if package in resolved:
            ver, _ = resolved.pop(package)
        elif installed(module):
            ver = version(package)
        else:
            ver = None
        optional_rows.append((package, ver, reason))

    rows = [(pkg, ver, group_of(pkg)) for pkg, (ver, _) in resolved.items()]
    rows.sort(key=sort_key)
    return rows, optional_rows, problems, unknown, added


def backup_path() -> Path:
    """Первое свободное имя, чтобы не затереть прошлую копию."""
    base = TARGET.with_suffix(".txt.bak")
    if not base.exists():
        return base
    for i in range(2, 20):
        candidate = TARGET.with_suffix(f".txt.bak{i}")
        if not candidate.exists():
            return candidate
    raise RuntimeError("слишком много резервных копий")


def render(rows, optional_rows, problems) -> str:
    lines = [
        f"# Python {platform.python_version()} | "
        f"{platform.system()}-{platform.release()} | {platform.machine()}",
        "# Собрано по фактическим импортам: scripts/export_requirements.py",
        "# Установка: pip install -r requirements.txt",
        "",
    ]

    current = None
    for package, ver, group in rows:
        if group != current:
            if current is not None:
                lines.append("")
            lines.append(f"# {group}")
            current = group
        lines.append(package if ver is None else f"{package}=={ver}")

    if optional_rows:
        lines.append("")
        lines.append("# --- необязательные: проект работает и без них ---")
        for package, ver, reason in optional_rows:
            pin = package if ver is None else f"{package}=={ver}"
            lines.append(f"# {pin}  # {reason}")

    if problems:
        lines.append("")
        lines.append("# ВНИМАНИЕ: требуется проверить вручную")
        for text in problems:
            lines.append(f"# {text}")

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true",
                        help="записать requirements.txt (старый -> .bak)")
    args = parser.parse_args()

    rows, optional_rows, problems, unknown, added = build()

    print(f"Python {platform.python_version()}, проект {ROOT}\n")

    current = None
    for package, ver, group in rows:
        if group != current:
            print(f"--- {group} ---")
            current = group
        shown = ver if ver else "версия не определена"
        mark = "[ADD]" if package in added else "[OK] "
        print(f"{mark}  {package:<20} {shown}")

    if optional_rows:
        print("\n--- необязательные ---")
        for package, ver, reason in optional_rows:
            print(f"[..]   {package:<20} {ver or 'не установлен':<16} {reason}")

    if problems:
        print("\n--- ПРОБЛЕМЫ ---")
        for text in problems:
            print(f"[!!]   {text}")

    if unknown:
        print("\n--- НЕ ОПОЗНАНО (добавьте в MANUAL_MAP) ---")
        for name in sorted(unknown):
            print(f"[??]   {name}")

    if not args.write:
        print("\nФайл не изменён. Записать: --write")
        return 1 if (problems or unknown) else 0

    if TARGET.exists():
        backup = backup_path()
        backup.write_text(TARGET.read_text(encoding="utf-8-sig"), encoding="utf-8")
        print(f"\nСтарая версия сохранена: {backup.relative_to(ROOT)}")

    TARGET.write_text(render(rows, optional_rows, problems), encoding="utf-8")
    total = len(rows)
    print(f"Записан {TARGET.relative_to(ROOT)}: {total} пакетов "
          f"+ {len(optional_rows)} необязательных")

    if problems or unknown:
        print("Файл неполон: см. разделы выше.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
