"""
Скрипт для обучения модели Random Forest с подбором гиперпараметров
на данных из cleaned_dataset.pkl
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, 
    classification_report, 
    confusion_matrix, 
    roc_auc_score,
    roc_curve
)
import pickle
import warnings
warnings.filterwarnings('ignore')


def load_and_prepare_data(filepath='datasets/cleaned_dataset.pkl'):
    """
    Загружает данные и подготавливает их для обучения
    """
    print("📂 Загрузка данных...")
    df = pd.read_pickle(filepath)
    print(f"✅ Данные загружены. Размер: {df.shape}")
    
    # Определяем целевую переменную
    target_col = 'loan_status'
    if target_col not in df.columns:
        raise ValueError(f"Целевая переменная '{target_col}' не найдена в данных")
    
    # Разделяем на признаки и целевую переменную
    X = df.drop(columns=[target_col, 'id'], errors='ignore')
    y = df[target_col]
    
    print(f"\n📊 Информация о данных:")
    print(f"   - Количество признаков: {X.shape[1]}")
    print(f"   - Количество образцов: {X.shape[0]}")
    print(f"   - Распределение классов:")
    print(y.value_counts().to_string())
    
    # Обработка категориальных признаков
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    
    print(f"\n🔤 Категориальные признаки: {categorical_cols}")
    print(f"🔢 Числовые признаки: {len(numerical_cols)}")
    
    # Кодируем категориальные признаки
    label_encoders = {}
    X_encoded = X.copy()
    
    for col in categorical_cols:
        le = LabelEncoder()
        X_encoded[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le
    
    print("✅ Категориальные признаки закодированы")
    
    return X_encoded, y, label_encoders


def train_random_forest_with_hyperparameter_tuning(X, y, method='randomized', n_iter=50):
    """
    Обучает модель Random Forest с подбором гиперпараметров
    
    Parameters:
    -----------
    X : DataFrame
        Признаки
    y : Series
        Целевая переменная
    method : str
        Метод подбора: 'grid' или 'randomized'
    n_iter : int
        Количество итераций для RandomizedSearchCV
    """
    print("\n" + "="*60)
    print("🌲 Обучение модели Random Forest")
    print("="*60)
    
    # Разделение на обучающую и тестовую выборки
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n📊 Разделение данных:")
    print(f"   - Обучающая выборка: {X_train.shape[0]} образцов")
    print(f"   - Тестовая выборка: {X_test.shape[0]} образцов")
    
    # Базовая модель Random Forest
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)
    
    # Параметры для подбора
    param_grid = {
        'n_estimators': [100, 200, 300], # количество деревьев
        'max_depth': [10, 20, 30, None], # глубина деревьев
        'min_samples_split': [2, 5, 10], # мин. samples для разделения
        'min_samples_leaf': [1, 2, 4],  # мин. samples в листе
        'max_features': ['sqrt', 'log2', None] # число признаков для рассмотрения
    }
    
    print(f"\n🔍 Подбор гиперпараметров (метод: {method})...")
    
    if method == 'grid':
        # Полный перебор (может занять много времени)
        search = GridSearchCV(
            rf, 
            param_grid, 
            cv=5, 
            scoring='roc_auc',
            n_jobs=-1,
            verbose=1
        )
    else:
        # Случайный поиск (быстрее)
        search = RandomizedSearchCV(
            rf,
            param_grid,
            n_iter=n_iter,
            cv=5,
            scoring='roc_auc',
            n_jobs=-1,
            random_state=42,
            verbose=1
        )
    
    # Обучение с подбором гиперпараметров
    search.fit(X_train, y_train)
    
    print(f"\n✅ Подбор гиперпараметров завершен!")
    print(f"\n🏆 Лучшие параметры:")
    for param, value in search.best_params_.items():
        print(f"   - {param}: {value}")
    print(f"\n📈 Лучший результат (ROC-AUC): {search.best_score_:.4f}")
    
    # Получаем лучшую модель
    best_model = search.best_estimator_
    
    # Предсказания на тестовой выборке
    y_pred = best_model.predict(X_test)
    y_pred_proba = best_model.predict_proba(X_test)[:, 1]
    
    # Оценка модели
    print("\n" + "="*60)
    print("📊 Результаты на тестовой выборке")
    print("="*60)
    
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"\n🎯 Точность (Accuracy): {accuracy:.4f}")
    print(f"📈 ROC-AUC: {roc_auc:.4f}")
    
    print("\n📋 Матрица ошибок:")
    print(confusion_matrix(y_test, y_pred))
    
    print("\n📄 Отчет о классификации:")
    print(classification_report(y_test, y_pred))
    
    # Важность признаков
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\n🔝 Топ-10 важных признаков:")
    print(feature_importance.head(10).to_string(index=False))
    
    return best_model, search, X_test, y_test, y_pred, y_pred_proba


def save_model(model, filepath='models/random_forest_model.pkl'):
    """
    Сохраняет обученную модель
    """
    import os
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    print(f"\n💾 Модель сохранена в {filepath}")


def main():
    """
    Основная функция
    """
    # Загрузка и подготовка данных
    X, y, label_encoders = load_and_prepare_data('datasets/cleaned_dataset.pkl')
    
    # Обучение модели с подбором гиперпараметров
    # Используем RandomizedSearchCV для более быстрого подбора
    best_model, search, X_test, y_test, y_pred, y_pred_proba = train_random_forest_with_hyperparameter_tuning(
        X, y, method='grid', n_iter=50
    )
    
    # Сохранение модели
    save_model(best_model, 'models/random_forest_model.pkl')
    
    # Сохранение энкодеров
    with open('models/label_encoders.pkl', 'wb') as f:
        pickle.dump(label_encoders, f)
    print("💾 Энкодеры сохранены в models/label_encoders.pkl")
    
    print("\n" + "="*60)
    print("✅ Обучение завершено успешно!")
    print("="*60)


if __name__ == "__main__":
    main()

