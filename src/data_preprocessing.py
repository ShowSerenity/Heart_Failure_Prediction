import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class DataPreprocessor:
    def __init__(self, filepath):
        self.filepath = filepath
        self.scaler = StandardScaler()
        self.feature_columns = None

    def load_data(self):
        """Загрузка данных из CSV файла"""
        try:
            df = pd.read_csv(self.filepath)
            print(f"✓ Данные успешно загружены: {df.shape[0]} строк, {df.shape[1]} колонок")
            return df
        except FileNotFoundError:
            print(f"✗ Ошибка: файл {self.filepath} не найден")
            return None

    def explore_data(self, df):
        """Базовый анализ данных"""
        print("\n" + "=" * 50)
        print("АНАЛИЗ ДАННЫХ")
        print("=" * 50)
        print(f"\nИнформация о датасете:")
        print(df.info())
        print(f"\nСтатистика:")
        print(df.describe())
        print(f"\nПропущенные значения:")
        print(df.isnull().sum())
        print(f"\nРаспределение целевой переменной DEATH_EVENT:")
        print(df['DEATH_EVENT'].value_counts())

    def prepare_data(self, df, test_size=0.2, random_state=42):
        """Подготовка данных для обучения"""
        # Разделение на признаки и целевую переменную
        X = df.drop('DEATH_EVENT', axis=1)
        y = df['DEATH_EVENT']

        self.feature_columns = X.columns.tolist()

        # Разделение на train/test
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        # Нормализация данных
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        print(f"\n✓ Данные подготовлены:")
        print(f"  - Обучающая выборка: {X_train_scaled.shape[0]} образцов")
        print(f"  - Тестовая выборка: {X_test_scaled.shape[0]} образцов")

        return X_train_scaled, X_test_scaled, y_train, y_test

    def get_feature_names(self):
        """Получить названия признаков"""
        return self.feature_columns