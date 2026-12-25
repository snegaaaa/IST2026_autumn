# HW 3 — Методы оптимизации в машинном обучении

Градиентный спуск и метод Ньютона: реализация, эксперименты на квадратичных
функциях и сравнение на задаче логистической регрессии (данные LIBSVM).

## Файлы

| файл | содержимое |
|---|---|
| `optimization.py` | линейный поиск (`Constant`, `Armijo`, `Wolfe`), `gradient_descent`, `newton` |
| `oracles.py` | оракулы `QuadraticOracle`, `LogRegL2Oracle`, разностные `grad_finite_diff` / `hess_finite_diff` |
| `experiments.py` | код экспериментов и графиков для отчёта (задания 3, 4, 7, 8) |
| `plot_trajectory_2d.py` | линии уровня и траектории методов (из задания) |
| `presubmit_tests.py` | предварительные тесты (из задания) |
| `homework-practice-03-Optimization_in_ML.ipynb` | отчёт: условие, выводы формул, эксперименты, выводы |

## Данные

Три набора из [LIBSVM](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary.html) уже лежат в [папке `data/`](data/). Запускайте ноутбук из папки `LAB#3`. Распаковывать файлы `.bz2` не нужно.

| Файл | Источник |
|---|---|
| [w8a.txt](data/w8a.txt) | [w8a](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary.html#w8a), John C. Platt (1998). К имени файла добавлено расширение `.txt`. |
| [gisette_scale.bz2](data/gisette_scale.bz2) | I. Guyon, S. Gunn, A. Ben-Hur, G. Dror (2004). [Gisette, UCI](https://doi.org/10.24432/C5HP5B), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). В [версии LIBSVM](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary.html#gisette) признаки масштабированы до диапазона от −1 до 1. |
| [real-sim.bz2](data/real-sim.bz2) | [Real vs. Simulated](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary.html#real-sim), Andrew McCallum. Данные подготовил Vikas Sindhwani для проекта SVMlin. |

## Запуск

Нужны Python 3, `numpy`, `scipy`, `matplotlib`, `scikit-learn`, `pandas`, `pytest`, `jupyter`.

```
python -m pytest presubmit_tests.py    # тесты
jupyter notebook homework-practice-03-Optimization_in_ML.ipynb   # отчёт
```

Все эксперименты воспроизводимы (зафиксирован `seed`). Полный прогон отчёта
занимает ~10 минут (дольше всего — градиентный спуск на gisette).
