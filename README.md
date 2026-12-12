# Кредитный скоринг: предсказание дефолта заёмщика

Учебный проект (УрФУ, «Бизнес-применение машинного обучения»): ML-модель оценивает вероятность дефолта по кредитной заявке и поддерживает решение «одобрить / отказать / ручная проверка».

## Структура проекта

```
├── data/
│   ├── train.csv            # 58 645 заявок с известным исходом (loan_status)
│   └── test.csv             # 39 098 заявок без целевой переменной
├── datasets/
│   └── cleaned_dataset.pkl  # очищенный датасет для обучения (57 659 записей)
├── models/
│   ├── random_forest_model.pkl  # обученная модель (Random Forest)
│   └── label_encoders.pkl       # LabelEncoder'ы категориальных признаков
├── train_random_forest.py   # обучение + подбор гиперпараметров (GridSearchCV)
├── predict.py               # инференс: скоринг новых заявок
├── analize_data.ipynb       # разведочный анализ и очистка данных
├── urfu.ipynb               # рабочий ноутбук проекта
├── model_card.md            # Model Card (шаблон Google) — ДЗ 2
├── Model_BPMN.md            # место модели в бизнес-процессе — ДЗ 2
├── Model_retrain_BPMN.md    # процесс автоматического переобучения — ДЗ 3
└── requirements.txt
```

## Установка

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Установка через Poetry (для разработки)

```bash
poetry install        # создаёт изолированное окружение из poetry.lock
poetry run python predict.py --sample
```

Конфигурация зависимостей и линтера ruff — в `pyproject.toml`.

### Pre-commit хуки

```bash
pre-commit install              # однократно: хуки в .git/hooks
pre-commit run --all-files      # ручной прогон по всем файлам
```

Перед каждым коммитом автоматически запускаются: trailing-whitespace,
end-of-file-fixer, check-yaml, check-added-large-files, mixed-line-ending,
ruff (линтер с автоисправлением) и ruff-format.

> Модель обучена на scikit-learn 1.7.2 (Python 3.12). При загрузке `pkl` в другой
> версии sklearn появится предупреждение `InconsistentVersionWarning` — предсказания
> при этом корректны (проверено на sklearn 1.9.1), но для строгой воспроизводимости
> используйте версии из окружения обучения.

## Использование

### Обучение модели

```bash
python train_random_forest.py
```

Загружает `datasets/cleaned_dataset.pkl`, кодирует категориальные признаки, подбирает гиперпараметры (GridSearchCV, 5-fold CV, метрика ROC-AUC), оценивает качество на отложенной выборке и сохраняет модель и энкодеры в `models/`.

### Скоринг новых заявок

```bash
# одна демонстрационная заявка
python predict.py --sample

# пакетный скоринг CSV-файла
python predict.py --input data/test.csv --output predictions.csv

# с пониженным порогом (больше дефолтов будет поймано, больше ложных отказов)
python predict.py --input data/test.csv --output predictions.csv --threshold 0.35
```

На выходе — CSV с колонками `default_probability`, `prediction`, `decision`.

## Результаты

| Метрика | Значение (тест) |
|---|---|
| ROC-AUC | 0.9447 |
| Accuracy | 0.9495 |
| Precision / Recall (дефолт) | 0.92 / 0.71 |

Подробности, ограничения и этические соображения — в [model_card.md](model_card.md).

## Документация по заданиям

- **ДЗ 2:** [model_card.md](model_card.md) — описание модели по шаблону Google Model Card; [Model_BPMN.md](Model_BPMN.md) — схема места модели в бизнес-процессе.
- **ДЗ 3:** [Model_retrain_BPMN.md](Model_retrain_BPMN.md) — схема процесса автоматического переобучения: триггеры, quality gate, регистрация версий, деплой через shadow-режим.

## Дальнейшие шаги

- Подбор порога классификации по бизнес-стоимости ошибок (сейчас Recall по дефолтам 0.71);
- замена LabelEncoder на One-Hot/Target Encoding;
- сравнение с градиентным бустингом (XGBoost/LightGBM);
- автоматизация конвейера переобучения (Airflow/Cron + MLflow).
