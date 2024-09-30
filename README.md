# Used car prices

[Data / Данные](https://www.kaggle.com/competitions/playground-series-s4e9/data)

Can limiting extreme training prices improve RMSE?

Поможет ли ограничение экстремальных цен при обучении снизить RMSE?

All results are local. Nothing was submitted to a competition.

Все результаты получены локально. Заявки на соревнования не отправлялись.

[Notebook / Ноутбук](study.ipynb) · [Results / Результаты](trials.json)

## Holdout / Проверка · RMSE 81021.879958

Capping labels at the training 99.5th percentile won validation. Holdout prices were left intact. MAE was 18,833 and the model underpriced the most expensive fifth by 39,460 on average.

На валидации выиграло ограничение цены на уровне 99,5-го процентиля обучения. На контрольной выборке цены сохранены полностью. Средняя абсолютная ошибка составила 18 833, а для самой дорогой пятой части машин модель в среднем занижала цену на 39 460.

| Validation / Валидация | RMSE |
| --- | ---: |
| baseline | 76637.611311 |
| linear | 72264.005582 |
| median | 77716.889930 |
| capped | 72334.873488 |
| only_brand | 75626.691883 |
| only_model | 76443.523756 |
| only_model_year | 73527.116752 |
| only_milage | 72239.646064 |
| only_fuel_type | 76483.624498 |
| only_engine | 76367.961418 |
| only_transmission | 75122.989296 |
| only_ext_col | 76062.951372 |
| only_int_col | 75661.531235 |
| only_accident | 76013.340036 |
| only_clean_title | 76324.523556 |
| only_age | 73527.116752 |
| only_annual_miles | 74276.289204 |
| only_power | 73996.617497 |
| tree4 | 71425.355411 |
| tree8 | 71957.104064 |
| tree14 | 72906.026912 |
| extra | 71516.567207 |
| small | 70624.394252 |
| medium | 70777.090883 |
| wide | 71028.312899 |
| slow | 70948.852742 |
| log_price | 71258.268515 |
| cap_price | 70262.833842 |
| robust | 70601.646916 |
| pair | 70786.459125 |
| three | 70777.320251 |

## Reproduce / Повторить

Put the source files in `data/` and run from the repository root with Python 3.12. Outputs stay in `output/`.

Поместите исходные файлы в `data/` и выполните команды из корня проекта с Python 3.12. Результаты сохраняются в `output/`.

```bash
python -m pip install -r requirements.txt
python check_inputs.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python train.py
python check_output.py
python -m unittest
diff trials.json output/trials.json
```

Git author and committer dates were reconstructed retrospectively to reflect a 2024 study schedule.
