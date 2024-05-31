# Flood probability

[Kaggle](https://www.kaggle.com/competitions/playground-series-s4e5/data)

How much information survives when the twenty risk factors lose their names?

Сколько информации остаётся, если убрать названия двадцати факторов риска?

All scores are local. No Kaggle submission was made.

Все оценки локальные. Прогнозы на Kaggle не отправлялись.

[Notebook / Ноутбук](study.ipynb) · [Results / Результаты](trials.json)

## Holdout / Отложенная выборка · R² ↑ 0.868131

A ridge regression on the sum almost matches ridge on all twenty columns (0.844400 vs 0.844410). A histogram of levels, tail counts, total, spread and median gave the best validation R² with gradient boosting. Neither ensemble improved it. The holdout has 223,592 rows and mean absolute error 0.014435. Predictions tend to overestimate low targets and underestimate high ones.

Линейная регрессия по сумме почти сравнялась с моделью по всем двадцати столбцам (0,844400 и 0,844410). Лучший результат у бустинга по частотам значений, верхнему хвосту, сумме, разбросу и медиане. Обе смеси уступили ему. На 223 592 отложенных строках средняя абсолютная ошибка равна 0,014435. Низкие значения систематически завышены, высокие занижены.

## Validation / Валидация

| Trial / Опыт | R² ↑ |
| --- | ---: |
| mean | -0.000005 |
| ridge | 0.844410 |
| total | 0.844400 |
| tree | 0.864875 |
| curve | 0.865435 |
| tails | 0.866144 |
| spread | 0.867719 |
| hist | 0.866731 |
| tail13 | 0.867782 |
| sorted | 0.868207 |
| linear_hist | 0.844808 |
| strong | 0.844809 |
| wide | 0.868234 |
| slow | 0.868230 |
| combined | 0.868523 |
| mix0 | 0.861936 |
| mix1 | 0.868427 |

## Reproduce / Повторить

Put the three CSV files directly in `data/`. Use Python 3.12 in the repository root. Predictions stay in `output/submission.csv`. Small rounding differences are possible across platforms.

Поместите три CSV непосредственно в `data/`. Запускайте команды из корня проекта на Python 3.12. Прогнозы сохраняются в `output/submission.csv`. На разных платформах возможны небольшие расхождения округления.

```bash
python -m pip install -r requirements.txt
python check_inputs.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python train.py
python check_submission.py
python -m unittest
diff trials.json output/trials.json
```

Git author and committer dates were reconstructed retrospectively to reflect a 2024 study schedule.
