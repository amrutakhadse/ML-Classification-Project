"""
Simple ML Classification Project - Breast Cancer Detection
Run this script directly: python simple_classification.py
"""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, roc_auc_score, confusion_matrix)

print("="*70)
print("ML CLASSIFICATION PROJECT - BREAST CANCER DETECTION")
print("="*70)

# Load dataset
print("\n1. Loading Dataset...")
data = load_breast_cancer()
X, y = data.data, data.target
feature_names = data.feature_names
target_names = data.target_names

print(f"   Dataset Shape: {X.shape}")
print(f"   Features: {len(feature_names)}")
print(f"   Classes: {target_names}")
print(f"   Class Distribution: Malignant={sum(y==0)}, Benign={sum(y==1)}")

# Data preprocessing
print("\n2. Data Preprocessing...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("   Features standardized")

# Train/test split
print("\n3. Train/Test Split (80-20)...")
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"   Training samples: {X_train.shape[0]}")
print(f"   Testing samples: {X_test.shape[0]}")

# Model 1: Logistic Regression
print("\n4. Training Logistic Regression...")
log_reg = LogisticRegression(random_state=42, max_iter=1000)
log_reg.fit(X_train, y_train)
y_pred_lr = log_reg.predict(X_test)
y_pred_proba_lr = log_reg.predict_proba(X_test)[:, 1]
print("   Logistic Regression trained")

# Cross-validation
cv_scores_lr = cross_val_score(log_reg, X_train, y_train, cv=5, scoring='accuracy')
print(f"   CV Accuracy: {cv_scores_lr.mean():.4f} (+/- {cv_scores_lr.std()*2:.4f})")

# Model 2: Random Forest
print("\n5. Training Random Forest...")
rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
rf_clf.fit(X_train, y_train)
y_pred_rf = rf_clf.predict(X_test)
y_pred_proba_rf = rf_clf.predict_proba(X_test)[:, 1]
print("   Random Forest trained")

# Cross-validation
cv_scores_rf = cross_val_score(rf_clf, X_train, y_train, cv=5, scoring='accuracy')
print(f"   CV Accuracy: {cv_scores_rf.mean():.4f} (+/- {cv_scores_rf.std()*2:.4f})")

# Calculate metrics
def calculate_metrics(y_true, y_pred, y_pred_proba, model_name):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_pred_proba)
    cm = confusion_matrix(y_true, y_pred)
    
    print(f"\n{model_name} Results:")
    print(f"   Accuracy:  {acc:.4f}")
    print(f"   Precision: {prec:.4f}")
    print(f"   Recall:    {rec:.4f}")
    print(f"   F1-Score:  {f1:.4f}")
    print(f"   ROC-AUC:   {roc_auc:.4f}")
    print(f"   Confusion Matrix:")
    print(f"   {cm[0]}")
    print(f"   {cm[1]}")
    
    return {'Accuracy': acc, 'Precision': prec, 'Recall': rec, 
            'F1-Score': f1, 'ROC-AUC': roc_auc}

print("\n6. Model Evaluation")
print("-" * 70)
metrics_lr = calculate_metrics(y_test, y_pred_lr, y_pred_proba_lr, "Logistic Regression")
metrics_rf = calculate_metrics(y_test, y_pred_rf, y_pred_proba_rf, "Random Forest")

# Summary comparison
print("\n7. Final Comparison")
print("="*70)
print(f"{'Metric':<15} {'Logistic Regression':<20} {'Random Forest':<20}")
print("-"*70)
for metric in ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']:
    print(f"{metric:<15} {metrics_lr[metric]:<20.4f} {metrics_rf[metric]:<20.4f}")
print("="*70)

# Feature importance (Random Forest)
print("\n8. Top 10 Important Features (Random Forest):")
feature_importance = rf_clf.feature_importances_
indices = np.argsort(feature_importance)[::-1]
for i in range(10):
    print(f"   {i+1}. {feature_names[indices[i]]}: {feature_importance[indices[i]]:.4f}")

# Recommendation
best_model = "Logistic Regression" if metrics_lr['ROC-AUC'] > metrics_rf['ROC-AUC'] else "Random Forest"
print(f"\n🏆 Recommended Model: {best_model}")
print(f"   Reason: Higher ROC-AUC score ({max(metrics_lr['ROC-AUC'], metrics_rf['ROC-AUC']):.4f})")
print("\n" + "="*70)
print("PROJECT COMPLETED SUCCESSFULLY")
print("="*70)
