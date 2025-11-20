from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
import joblib
import os


class ModelTrainer:
    def __init__(self):
        self.models = {
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'SVM': SVC(kernel='rbf', probability=True, random_state=42),
            'Decision Tree': DecisionTreeClassifier(random_state=42)
        }
        self.trained_models = {}

    def train_all_models(self, X_train, y_train):
        """Обучение всех моделей"""
        print("\n" + "=" * 50)
        print("ОБУЧЕНИЕ МОДЕЛЕЙ")
        print("=" * 50)

        for name, model in self.models.items():
            print(f"\nОбучение модели: {name}...")
            model.fit(X_train, y_train)
            self.trained_models[name] = model
            print(f"✓ {name} обучена успешно")

        return self.trained_models

    def save_model(self, model, model_name, scaler, feature_names, path='models/'):
        """Сохранение модели"""
        if not os.path.exists(path):
            os.makedirs(path)

        model_data = {
            'model': model,
            'scaler': scaler,
            'feature_names': feature_names
        }

        filename = f"{path}{model_name.replace(' ', '_').lower()}_model.pkl"
        joblib.dump(model_data, filename)
        print(f"✓ Модель {model_name} сохранена: {filename}")

    def save_all_models(self, scaler, feature_names):
        """Сохранение всех обученных моделей"""
        for name, model in self.trained_models.items():
            self.save_model(model, name, scaler, feature_names)