"""Обучение модели на data/asl_data.csv -> models/model.pkl

Запуск:
    python 2_train.py
"""
import os

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DATA_FILE = os.path.join('data', 'asl_data.csv')
MODEL_FILE = os.path.join('models', 'model.pkl')

df = pd.read_csv(DATA_FILE)
X = df.drop(columns=['label', 'person']).values
y = df['label'].values
print(f'Примеров: {len(df)}, жестов: {df.label.nunique()}, людей: {df.person.nunique()}')
print(df.groupby(['label', 'person']).size().unstack(fill_value=0), '\n')

models = {
    'RandomForest': RandomForestClassifier(n_estimators=200, random_state=42),
    'SVM': make_pipeline(StandardScaler(), SVC(C=10, probability=True, random_state=42)),
    'MLP': make_pipeline(StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=1000,
                                       early_stopping=True, random_state=42)),
}


def evaluate(name, model, X_tr, y_tr, X_te, y_te):
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    return accuracy_score(y_te, pred), f1_score(y_te, pred, average='macro'), pred


# 1) Обычная проверка: случайные 20% примеров в тест
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print('=== Случайный сплит 80/20 ===')
results = {}
for name, model in models.items():
    acc, f1, pred = evaluate(name, model, X_tr, y_tr, X_te, y_te)
    results[name] = f1
    print(f'{name:13s} accuracy={acc:.3f}  macro-F1={f1:.3f}')

# 2) Честная проверка: тест на человеке, которого модель не видела
persons = df['person'].unique()
if len(persons) >= 2:
    print('\n=== Тест на новом человеке (leave-one-person-out) ===')
    cross = {name: [] for name in models}
    for p in persons:
        tr, te = df['person'] != p, df['person'] == p
        for name, model in models.items():
            acc, f1, _ = evaluate(name, model, X[tr], y[tr], X[te], y[te])
            cross[name].append(f1)
            print(f'test={p:12s} {name:13s} accuracy={acc:.3f}  macro-F1={f1:.3f}')
    results = {name: sum(v) / len(v) for name, v in cross.items()}
    print('Средний macro-F1:', {k: round(v, 3) for k, v in results.items()})
else:
    print('\n(Для проверки на новом человеке запишите данные хотя бы от 2 людей)')

# Лучшая модель -> отчёт, confusion matrix, обучение на всех данных, сохранение
best = max(results, key=results.get)
print(f'\nЛучшая модель: {best}')
model = models[best]
model.fit(X_tr, y_tr)
pred = model.predict(X_te)
print(classification_report(y_te, pred))

os.makedirs('models', exist_ok=True)
fig, ax = plt.subplots(figsize=(8, 8))
ConfusionMatrixDisplay.from_predictions(y_te, pred, ax=ax, xticks_rotation=45, colorbar=False)
ax.set_title(f'Confusion matrix — {best}')
plt.tight_layout()
plt.savefig(os.path.join('models', 'confusion_matrix.png'), dpi=120)

model.fit(X, y)  # финальная модель — на всех данных
joblib.dump(model, MODEL_FILE)
print(f'Модель сохранена: {MODEL_FILE}, матрица ошибок: models/confusion_matrix.png')
