import sys
import os
from src.data_preprocessing import DataPreprocessor
from src.model_training import ModelTrainer
from src.model_evaluation import ModelEvaluator
from src.prediction import Predictor


def train_models():
    """Режим обучения моделей"""
    print("\n" + "=" * 50)
    print("РЕЖИМ ОБУЧЕНИЯ МОДЕЛЕЙ")
    print("=" * 50)

    # Загрузка и подготовка данных
    preprocessor = DataPreprocessor('data/heart_failure_clinical_records_dataset.csv')
    df = preprocessor.load_data()

    if df is None:
        return

    preprocessor.explore_data(df)
    X_train, X_test, y_train, y_test = preprocessor.prepare_data(df)

    # Обучение моделей
    trainer = ModelTrainer()
    trained_models = trainer.train_all_models(X_train, y_train)

    # Оценка моделей
    evaluator = ModelEvaluator()
    best_model_name = evaluator.evaluate_all_models(trained_models, X_test, y_test)

    # Сохранение моделей
    print("\n" + "=" * 50)
    print("СОХРАНЕНИЕ МОДЕЛЕЙ")
    print("=" * 50)
    trainer.save_all_models(preprocessor.scaler, preprocessor.get_feature_names())

    print(f"\n✓ Обучение завершено!")


def predict_mode():
    """Режим предсказания"""
    print("\n" + "=" * 50)
    print("РЕЖИМ ПРЕДСКАЗАНИЯ")
    print("=" * 50)

    predictor = Predictor()

    # Список доступных моделей
    models = predictor.list_available_models()

    if not models:
        print("\n✗ Модели не найдены. Сначала обучите модели (выберите опцию 1).")
        return

    print("\nДоступные модели:")
    for i, model in enumerate(models, 1):
        print(f"{i}. {model}")

    # Выбор модели
    while True:
        try:
            choice = int(input(f"\nВыберите модель (1-{len(models)}): "))
            if 1 <= choice <= len(models):
                selected_model = models[choice - 1]
                break
            else:
                print(f"✗ Введите число от 1 до {len(models)}")
        except ValueError:
            print("✗ Ошибка: введите число")

    # Загрузка модели
    if not predictor.load_model(f'models/{selected_model}'):
        return

    # Ввод данных и предсказание
    while True:
        features = predictor.get_user_input()
        prediction, probability = predictor.predict(features)
        predictor.display_prediction(prediction, probability)

        # Повторить предсказание?
        repeat = input("\nСделать еще одно предсказание? (да/нет): ").lower()
        if repeat not in ['да', 'yes', 'y', 'д']:
            break


def main():
    """Главное меню"""
    while True:
        print("\n" + "=" * 50)
        print("СИСТЕМА ПРОГНОЗИРОВАНИЯ СЕРДЕЧНОЙ НЕДОСТАТОЧНОСТИ")
        print("=" * 50)
        print("\n1. Обучить модели")
        print("2. Сделать предсказание")
        print("3. Выход")

        choice = input("\nВыберите опцию (1-3): ")

        if choice == '1':
            train_models()
        elif choice == '2':
            predict_mode()
        elif choice == '3':
            print("\nДо свидания!")
            sys.exit(0)
        else:
            print("\n✗ Неверный выбор. Попробуйте снова.")


if __name__ == "__main__":
    main()