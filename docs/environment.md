# Окружение

Python 3.12.9

| Пакет | Версия |
|---|---|
| scikit-learn | 1.9.1 |
| pandas | 2.2.3 |
| numpy | 2.5.5 |
| joblib | 1.6.0 |
| fastapi | 0.165.0 |
| uvicorn | 0.55.0 |
| pyarrow | 26.0.1 |
| pytest | 9.2.0 |
| httpx | 0.29.0 |

Полный список — `requirements_lock.txt` (149 пакетов).

Артефакт `models/hgb_final.joblib` обучен на этих версиях. При других версиях `joblib.load` может выдать предупреждение о несовместимости.

## Воспроизведение

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements_lock.txt
```

## Проверка

```powershell
python --version
python -c "import sklearn, pandas, numpy; print(sklearn.__version__, pandas.__version__, numpy.__version__)"
```
