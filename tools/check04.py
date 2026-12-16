# check04.py — печатает итоговый stdout четырёх контрольных ячеек 04
# Запуск: python check04.py

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
while not (ROOT / "notebooks").exists() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
P = ROOT / "notebooks" / "04_final_model.ipynb"
nb = json.loads(P.read_text(encoding="utf-8"))


def src(c):
    return "".join(c.get("source", []))


def out(c):
    parts = []
    for o in c.get("outputs", []):
        if o.get("output_type") == "stream":
            parts.append("".join(o.get("text", [])))
        elif o.get("output_type") == "error":
            parts.append("ОШИБКА: " + o.get("ename", "") + ": " +
                         o.get("evalue", ""))
    return "".join(parts)


WANT = [
    ("ячейка 3: канон", "# 4 — витрина, база решения"),
    ("ячейка 5: свой вектор", "# 6 — внефолдовые баллы"),
    ("ячейка 6: сверка", "===== #7 — сверка прочитанного вектора"),
    ("ячейка 14: зона 17 %", "# 12 — три зоны и цена решения"),
    ("ячейка 24: сводка", "# 21 — сводка решения"),
]

found = 0
for label, marker in WANT:
    hit = [i for i, c in enumerate(nb["cells"]) if marker in src(c)]
    if not hit:
        print(f"--- {label}: ЯЧЕЙКА НЕ НАЙДЕНА ({marker!r})")
        continue
    c = nb["cells"][hit[0]]
    found += 1
    print("=" * 62)
    print(f"--- {label}  [id {hit[0]}]")
    print("=" * 62)
    text = out(c)
    if not text.strip():
        print("(вывода нет — ячейка не выполнялась?)")
    else:
        print(text.rstrip()[-1800:])
    print()

print("=" * 62)
errs = sum(1 for c in nb["cells"]
           for o in c.get("outputs", [])
           if o.get("output_type") == "error")
print(f"ячеек всего: {len(nb['cells'])} | контрольных найдено: {found}"
      f" | ошибок в выводе: {errs}")

if "--fail" in sys.argv and errs:
    sys.exit(1)
