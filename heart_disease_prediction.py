"""
Heart Disease Prediction using Machine Learning
Simple Academic Project Implementation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

print("Heart Disease Prediction Project")
print("=" * 50)

# Load sample data (replace with actual UCI Heart Disease dataset)
np.random.seed(42)
n = 1000

data = pd.DataFrame({
    'age': np.random.randint(30, 80, n),
    'sex': np.random.choice([0, 1], n),
    'cp': np.random.choice([0, 1, 2, 3], n),  # chest pain type
    'trestbps': np.random.randint(90, 200, n),  # resting blood pressure
    'chol': np.random.randint(150, 400, n),  # cholesterol
    'fbs': np.random.choice([0, 1], n),  # fasting blood sugar
    'restecg': np.random.choice([0, 1, 2], n),
    'thalach': np.random.randint(70, 200, n),  # max heart rate
    'exang': np.random.choice([0, 1], n),  # exercise induced angina
    'oldpeak': np.random.uniform(0, 6, n),  # ST depression
    'slope': np.random.choice([0, 1, 2], n),
    'ca': np.random.choice([0, 1, 2, 3, 4], n),  # number of major vessels
    'thal': np.random.choice([0, 1, 2, 3], n)
})

# Create target variable with realistic pattern
prob = (
    0.1 +
    (data['age'] > 55) * 0.2 +
    (data['chol'] > 240) * 0.15 +
    (data['trestbps'] > 140) * 0.15 +
    (data['exang'] == 1) * 0.2 +
    np.random.uniform(0, 0.2, n)
)
data['target'] = (prob > 0.5).astype(int)

print(f"\nDataset: {data.shape[0]} rows, {data.shape[1]} columns")
print(f"Heart Disease cases: {data['target'].sum()} ({data['target'].mean()*100:.1f}%)")
print("\nSample data:")
print(data.head())

# EDA
print("\n1. Exploratory Data Analysis")
print("\nTarget Distribution:")
print(data['target'].value_counts())

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
data['target'].value_counts().plot(kind='bar', color=['green', 'red'], edgecolor='black')
plt.title('Heart Disease Distribution')
plt.xlabel('0=No Disease, 1=Disease')
plt.ylabel('Count')
plt.xticks(rotation=0)

plt.subplot(1, 3, 2)
data.groupby('target')['age'].mean().plot(kind='bar', color=['green', 'red'], edgecolor='black')
plt.title('Average Age by Disease Status')
plt.xlabel('Disease Status')
plt.ylabel('Average Age')
plt.xticks(rotation=0)

plt.subplot(1, 3, 3)
pd.crosstab(data['sex'], data['target']).plot(kind='bar', color=['green', 'red'], edgecolor='black')
plt.title('Disease by Gender')
plt.xlabel('Sex (0=Female, 1=Male)')
plt.ylabel('Count')
plt.legend(['No Disease', 'Disease'])
plt.xticks(rotation=0)

plt.tight_layout()
plt.savefig('eda_plots.png')
print("✓ Saved EDA plots")

# Correlation heatmap
plt.figure(figsize=(10, 8))
corr = data.corr()
sns.heatmap(corr, annot=False, cmap='coolwarm', center=0)
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig('correlation_heatmap.png')
print("✓ Saved correlation heatmap")

# Preprocessing
print("\n2. Data Preprocessing")
X = data.drop('target', axis=1)
y = data['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Training: {len(X_train)}, Testing: {len(X_test)}")

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("✓ Features scaled")

# Model Training
print("\n3. Model Training")
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    results[name] = {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'predictions': y_pred
    }

    print(f"\n{name}:")
    print(f"  Accuracy:  {accuracy:.3f}")
    print(f"  Precision: {precision:.3f}")
    print(f"  Recall:    {recall:.3f}")
    print(f"  F1-Score:  {f1:.3f}")

# Model Comparison
print("\n4. Model Comparison")
comparison = pd.DataFrame(results).T.drop('predictions', axis=1)
print(comparison)
comparison.to_csv('model_results.csv')
print("✓ Saved model results")

# Best model
best_model_name = max(results, key=lambda x: results[x]['F1-Score'])
print(f"\nBest Model: {best_model_name} (F1-Score: {results[best_model_name]['F1-Score']:.3f})")

# Confusion Matrix for best model
best_model = models[best_model_name]
y_pred_best = results[best_model_name]['predictions']

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
cm = confusion_matrix(y_test, y_pred_best)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title(f'Confusion Matrix\n{best_model_name}')
plt.ylabel('Actual')
plt.xlabel('Predicted')

plt.subplot(1, 3, 2)
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
values = [results[best_model_name][m] for m in metrics]
bars = plt.bar(metrics, values, color=['blue', 'green', 'orange', 'red'], edgecolor='black')
plt.ylim(0, 1)
plt.title(f'{best_model_name} Metrics')
plt.xticks(rotation=45)
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.3f}', ha='center', va='bottom')

plt.subplot(1, 3, 3)
if hasattr(best_model, 'feature_importances_'):
    importance = pd.DataFrame({
        'Feature': X.columns,
        'Importance': best_model.feature_importances_
    }).sort_values('Importance', ascending=False).head(10)
    plt.barh(range(len(importance)), importance['Importance'], color='teal', edgecolor='black')
    plt.yticks(range(len(importance)), importance['Feature'])
    plt.xlabel('Importance')
    plt.title('Top 10 Feature Importance')
    plt.gca().invert_yaxis()

plt.tight_layout()
plt.savefig('model_results.png')
print("✓ Saved model analysis plots")

# Classification Report
print("\n5. Detailed Classification Report")
print(f"\n{best_model_name}:")
print(classification_report(y_test, y_pred_best, target_names=['No Disease', 'Disease']))

print("\n" + "=" * 50)
print("Project Complete!")
print("=" * 50)
