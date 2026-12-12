"""
Скрипт инференса: применение обученной модели кредитного скоринга
к новым заявкам.

Режимы:
  1. Пакетный:  python predict.py --input data/test.csv --output predictions.csv
  2. Одна заявка: python predict.py --sample

Порог классификации настраивается флагом --threshold (по умолчанию 0.5).
Снижение порога повышает Recall по дефолтам ценой большего числа
ложных отказов — см. model_card.md, раздел «Ограничения».
"""

import argparse
import pickle
import sys

import pandas as pd

# Windows-консоль по умолчанию в cp1251 не выводит часть Unicode
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

MODEL_PATH = "models/random_forest_model.pkl"
ENCODERS_PATH = "models/label_encoders.pkl"

CATEGORICAL_COLS = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
]

FEATURE_COLS = [
    "person_age",
    "person_income",
    "person_home_ownership",
    "person_emp_length",
    "loan_intent",
    "loan_grade",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length",
]

EXAMPLE_SAMPLE = {
    "person_age": 30,
    "person_income": 60000,
    "person_home_ownership": "RENT",
    "person_emp_length": 4.0,
    "loan_intent": "PERSONAL",
    "loan_grade": "C",
    "loan_amnt": 10000,
    "loan_int_rate": 12.5,
    "loan_percent_income": 0.17,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 5,
}


def load_artifacts(model_path=MODEL_PATH, encoders_path=ENCODERS_PATH):
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(encoders_path, "rb") as f:
        encoders = pickle.load(f)
    return model, encoders


def encode_features(df, encoders):
    """Кодирует категориальные признаки сохранёнными LabelEncoder'ами.

    Категории, не встречавшиеся при обучении, заменяются на самую
    частотную (код 0) — модель не падает, но такие случаи считаются
    и выводятся предупреждением.
    """
    df = df.copy()
    unseen_total = 0
    for col, le in encoders.items():
        values = df[col].astype(str)
        unseen = ~values.isin(le.classes_)
        unseen_total += int(unseen.sum())
        safe = values.where(~unseen, le.classes_[0])
        df[col] = le.transform(safe)
    if unseen_total:
        print(
            f"⚠️  {unseen_total} значений категорий не встречались при обучении "
            f"и заменены на типичные",
            file=sys.stderr,
        )
    return df


def predict(df, model, encoders, threshold=0.5):
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Во входных данных не хватает признаков: {missing}")

    X = encode_features(df[FEATURE_COLS], encoders)
    proba = model.predict_proba(X)[:, 1]

    result = df.copy()
    result["default_probability"] = proba.round(4)
    result["prediction"] = (proba >= threshold).astype(int)
    result["decision"] = result["prediction"].map(
        {0: "одобрить", 1: "отказать (высокий риск дефолта)"}
    )
    return result


def main():
    parser = argparse.ArgumentParser(description="Скоринг кредитных заявок")
    parser.add_argument("--input", help="CSV-файл с заявками")
    parser.add_argument("--output", help="Куда сохранить результат (CSV)")
    parser.add_argument(
        "--sample", action="store_true", help="Предсказать для встроенного примера заявки"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Порог вероятности дефолта для отказа (по умолчанию 0.5)",
    )
    args = parser.parse_args()

    model, encoders = load_artifacts()

    if args.sample:
        df = pd.DataFrame([EXAMPLE_SAMPLE])
    elif args.input:
        df = pd.read_csv(args.input)
    else:
        parser.error("укажите --input <csv> или --sample")

    result = predict(df, model, encoders, threshold=args.threshold)

    cols = ["default_probability", "prediction", "decision"]
    if "id" in result.columns:
        cols = ["id"] + cols

    if args.output:
        result.to_csv(args.output, index=False)
        print(
            f"💾 Результат сохранён в {args.output} "
            f"({len(result)} заявок, отказов: {int((result['prediction'] == 1).sum())})"
        )
    else:
        print(result[cols].to_string(index=False))


if __name__ == "__main__":
    main()
