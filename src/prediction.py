import joblib
import numpy as np
import pandas as pd
import os


class Predictor:
    def __init__(self):
        self.model_data = None
        self.feature_info = {
            'age': 'Возраст (лет)',
            'anaemia': 'Анемия (0=Нет, 1=Да)',
            'creatinine_phosphokinase': 'Креатинфосфокиназа (mcg/L)',
            'diabetes': 'Диабет (0=Нет, 1=Да)',
            'ejection_fraction': 'Фракция выброса (%)',
            'high_blood_pressure': 'Высокое давление (0=Нет, 1=Да)',
            'platelets': 'Тромбоциты (kiloplatelets/mL)',
            'serum_creatinine': 'Сывороточный креатинин (mg/dL)',
            'serum_sodium': 'Сывороточный натрий (mEq/L)',
            'sex': 'Пол (0=Женщина, 1=Мужчина)',
            'smoking': 'Курение (0=Нет, 1=Да)',
            'time': 'Период наблюдения (дней)'
        }

    def load_model(self, model_path):
        """Загрузка сохраненной модели"""
        try:
            self.model_data = joblib.load(model_path)
            print(f"✓ Модель загружена: {model_path}")
            return True
        except FileNotFoundError:
            print(f"✗ Ошибка: файл модели не найден: {model_path}")
            return False

    def list_available_models(self, models_dir='models/'):
        """Список доступных моделей"""
        if not os.path.exists(models_dir):
            return []

        models = [f for f in os.listdir(models_dir) if f.endswith('.pkl')]
        return models

    def get_user_input(self):
        """Интерактивный ввод данных пользователя"""
        print("\n" + "=" * 50)
        print("ВВОД ДАННЫХ ПАЦИЕНТА")
        print("=" * 50)

        features = {}
        feature_names = self.model_data['feature_names']

        for feature in feature_names:
            while True:
                try:
                    description = self.feature_info.get(feature, feature)
                    value = input(f"{description}: ")
                    features[feature] = float(value)
                    break
                except ValueError:
                    print("✗ Ошибка: введите числовое значение")

        return features

    def predict(self, features):
        """Предсказание на основе введенных данных"""
        # Подготовка данных с сохранением имен признаков
        feature_names = self.model_data['feature_names']

        # Создаем DataFrame вместо numpy array для сохранения имен признаков
        X = pd.DataFrame([[features[name] for name in feature_names]],
                         columns=feature_names)

        # Нормализация
        X_scaled = self.model_data['scaler'].transform(X)

        # Предсказание
        model = self.model_data['model']
        prediction = model.predict(X_scaled)[0]
        probability = model.predict_proba(X_scaled)[0]

        return prediction, probability

    def display_prediction(self, prediction, probability):
        """Отображение результата предсказания"""
        print("\n" + "=" * 50)
        print("РЕЗУЛЬТАТ ПРЕДСКАЗАНИЯ")
        print("=" * 50)

        if prediction == 1:
            print(f"\n⚠️  ВЫСОКИЙ РИСК сердечной недостаточности")
            print(f"Вероятность: {probability[1] * 100:.2f}%")
        else:
            print(f"\n✓ НИЗКИЙ РИСК сердечной недостаточности")
            print(f"Вероятность выживания: {probability[0] * 100:.2f}%")

        print(f"\nДетальные вероятности:")
        print(f"  - Выживание: {probability[0] * 100:.2f}%")
        print(f"  - Летальный исход: {probability[1] * 100:.2f}%")