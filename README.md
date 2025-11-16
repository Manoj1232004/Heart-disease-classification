# PBL-13: Heart Disease Prediction (Classification)

## Project Overview
Predict the likelihood of heart disease in patients based on various health metrics using classification algorithms.

## Dataset
**Source**: UCI Heart Disease Dataset
For demo purposes, synthetic data is generated in the code.

## Features
- **age**: Age of patient
- **sex**: Gender (0=Female, 1=Male)
- **cp**: Chest pain type (0-3)
- **trestbps**: Resting blood pressure
- **chol**: Cholesterol level
- **fbs**: Fasting blood sugar
- **restecg**: Resting electrocardiographic results
- **thalach**: Maximum heart rate achieved
- **exang**: Exercise induced angina
- **oldpeak**: ST depression induced by exercise
- **slope**: Slope of peak exercise ST segment
- **ca**: Number of major vessels
- **thal**: Thalassemia

## Target Variable
- **0**: No heart disease
- **1**: Heart disease present

## Models Implemented
1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier

## How to Run

### Requirements
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Execute
```bash
python heart_disease_prediction.py
```

## Output Files
- `eda_plots.png` - Exploratory data analysis visualizations
- `correlation_heatmap.png` - Feature correlation matrix
- `model_results.png` - Confusion matrix and performance metrics
- `model_results.csv` - Model comparison table

## Evaluation Metrics
- **Accuracy**: Overall correctness of predictions
- **Precision**: Proportion of positive predictions that are correct
- **Recall**: Proportion of actual positives correctly identified
- **F1-Score**: Harmonic mean of precision and recall

## Key Insights
- Age and cholesterol levels are significant predictors
- Exercise-induced symptoms strongly correlate with disease
- Random Forest typically provides best balanced performance
- Early detection can help in timely medical intervention
