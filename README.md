# CreditScore

Проект для хакатонной задачи Альфа-Банка: построить модель кредитного скоринга и предсказать вероятность дефолта клиента.

Целевая метрика - ROC-AUC. Формат сабмита:

```csv
id,flag
```

`flag` - вероятность дефолта класса `1`.

## Структура

- `src/` - воспроизводимые скрипты генерации фичей, обучения, предикта и блендинга.
- `Zadacha/` - условие задачи; исходные данные лежат в `Zadacha/data_from_org/`.
- `best_solution/score_76_076/` - лучший сохраненный сабмит, модель и метрики.
- `experiments/` - фичи, модели, validation-предикты, debug-прогоны и логи экспериментов.

Тяжелые артефакты игнорируются git. Исходные данные не изменяются.

## Что использовалось

- `polars` для чтения parquet и агрегации больших таблиц.
- Id-level агрегации кредитной истории: `min`, `max`, `mean`, `std`, `nunique`.
- Признаки последней записи по `rn`, частоты категорий и флагов.
- Производные признаки по `enc_paym_0..24`.
- Recent-window признаки по последним кредитным продуктам.
- Основная модель - `LightGBM`.
- Дополнительно проверялись `CatBoost`, time validation и простой blend validation-предиктов.

## Результаты

| Эксперимент | Фичи | Валидация | Local ROC-AUC | Public score | Итог |
|---|---:|---|---:|---:|---|
| `lgbm_baseline` | 793 | stratified holdout 20% | 0.763517 | 76.076 | Лучший подтвержденный сабмит |
| `lgbm_time_baseline` | 793 | time split 20% | 0.738854 | - | Хуже, но честнее к дрейфу по `id` |
| `lgbm_time_v2` | 1192 | time split 20% | 0.740151 | - | Небольшой прирост к time baseline |
| `catboost_time_baseline_200` | 793 | time split 20% | 0.720702 | - | Слабее LightGBM |
| `blend_lgbm_time_v2_catboost_time200` | - | time split 20% | 0.740151 | - | CatBoost получил вес 0.0 |

Debug-прогоны на сэмплах в итоговую таблицу не включены: они нужны только для проверки пайплайна и не сравнимы с полными запусками.

Критичный вывод: лучший публичный результат сейчас - `76.076` у `lgbm_baseline`. V2 выглядит лучше на time validation, но публичного подтверждения у него нет.

## Как запускать

Активировать окружение:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Создать сабмит из сохраненной лучшей модели:

```powershell
.\.venv\Scripts\python .\src\predict.py `
  --test-features-path .\experiments\features_v1\test_features.parquet `
  --model-path .\best_solution\score_76_076\lgbm_baseline.joblib `
  --output-path .\best_solution\score_76_076\lgbm_baseline_regenerated.csv
```

Переобучить LightGBM на сохраненных v1-фичах:

```powershell
.\.venv\Scripts\python .\src\train_baseline.py `
  --features-path .\experiments\features_v1\train_features.parquet `
  --model-dir .\experiments\models `
  --model-name lgbm_baseline_retrain.joblib
```

Запустить time-validation эксперимент на v2-фичах:

```powershell
.\.venv\Scripts\python .\src\train_baseline.py `
  --features-path .\experiments\features_v2\train_features.parquet `
  --model-dir .\experiments\models `
  --model-name lgbm_time_v2.joblib `
  --validation-strategy time
```

Построить текущий расширенный набор фичей заново:

```powershell
.\.venv\Scripts\python .\src\make_features.py --out-dir .\experiments\features_v2
```

Важно: лучший публичный сабмит был получен на сохраненных v1-фичах из `experiments/features_v1`. Текущий генератор фичей строит расширенный v2-набор.
