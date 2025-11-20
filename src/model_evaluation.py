from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report)
import numpy as np


class ModelEvaluator:
    def __init__(self):
        self.results = {}

    def evaluate_model(self, model, X_test, y_test, model_name):
        """Оценка одной модели"""
        # Предсказания
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]

        # Метрики
        metrics = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'Recall': recall_score(y_test, y_pred),
            'F1-Score': f1_score(y_test, y_pred),
            'ROC-AUC': roc_auc_score(y_test, y_pred_proba)
        }

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)

        self.results[model_name] = {
            'metrics': metrics,
            'confusion_matrix': cm,
            'classification_report': classification_report(y_test, y_pred)
        }

        return metrics, cm

    def evaluate_all_models(self, models, X_test, y_test):
        """Оценка всех моделей"""
        print("\n" + "=" * 50)
        print("ОЦЕНКА МОДЕЛЕЙ")
        print("=" * 50)

        for name, model in models.items():
            print(f"\n{'=' * 50}")
            print(f"Модель: {name}")
            print('=' * 50)

            metrics, cm = self.evaluate_model(model, X_test, y_test, name)

            # Вывод метрик
            for metric_name, value in metrics.items():
                print(f"{metric_name:15s}: {value:.4f}")

            # Вывод Confusion Matrix
            print(f"\nConfusion Matrix:")
            print(f"  TN: {cm[0][0]:4d}  |  FP: {cm[0][1]:4d}")
            print(f"  FN: {cm[1][0]:4d}  |  TP: {cm[1][1]:4d}")

        # Сводная таблица
        self.print_summary()

        # Лучшая модель
        best_model_name = self.get_best_model()
        print(f"\n{'=' * 50}")
        print(f"🏆 ЛУЧШАЯ МОДЕЛЬ: {best_model_name}")
        print(f"{'=' * 50}")

        return best_model_name

    def print_summary(self):
        """Вывод сводной таблицы результатов"""
        print("\n" + "=" * 50)
        print("СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ")
        print("=" * 50)
        print(f"{'Модель':<25} {'Accuracy':<10} {'F1-Score':<10} {'ROC-AUC':<10}")
        print("-" * 50)

        for name, result in self.results.items():
            metrics = result['metrics']
            print(f"{name:<25} {metrics['Accuracy']:<10.4f} {metrics['F1-Score']:<10.4f} {metrics['ROC-AUC']:<10.4f}")

    def get_best_model(self, metric='F1-Score'):
        """Получить лучшую модель по заданной метрике"""
        best_score = 0
        best_model = None

        for name, result in self.results.items():
            score = result['metrics'][metric]
            if score > best_score:
                best_score = score
                best_model = name

        return best_model