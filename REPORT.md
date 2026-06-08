# ML Classification Project - Model Selection and Results Report

## Project Overview
This project focuses on building and evaluating supervised classification models for breast cancer detection using the Wisconsin Diagnostic Breast Cancer (WDBC) dataset. The goal was to compare multiple machine learning algorithms and select the best performing model based on comprehensive evaluation metrics.

## Dataset Description
- **Dataset**: Breast Cancer Wisconsin (Diagnostic) Dataset
- **Source**: scikit-learn library
- **Samples**: 569 instances
- **Features**: 30 numeric features computed from digitized images of fine needle aspirates (FNA) of breast mass
- **Target**: Binary classification (Malignant = 0, Benign = 1)
- **Class Distribution**: 357 Benign (62.7%), 212 Malignant (37.3%)

## Methodology

### Data Preprocessing
1. **Missing Values**: No missing values detected in the dataset
2. **Feature Standardization**: Applied StandardScaler to normalize all features to zero mean and unit variance
3. **Exploratory Analysis**: Created correlation heatmap to understand feature relationships

### Train/Test Split
- **Split Ratio**: 80% training (455 samples), 20% testing (114 samples)
- **Stratification**: Maintained class distribution in both splits
- **Random State**: 42 for reproducibility

### Cross-Validation
- **Method**: Stratified K-Fold with 5 folds
- **Purpose**: Ensure model robustness and prevent overfitting
- **Shuffling**: Enabled with random state 42

## Models Compared

### 1. Logistic Regression
- **Type**: Linear classification algorithm
- **Parameters**: max_iter=1000, random_state=42
- **Advantages**: Interpretable, fast training, provides probability estimates
- **Use Case**: Baseline model for binary classification

### 2. Random Forest Classifier
- **Type**: Ensemble learning algorithm
- **Parameters**: n_estimators=100, random_state=42
- **Advantages**: Handles non-linear relationships, provides feature importance, robust to overfitting
- **Use Case**: Complex pattern recognition in high-dimensional data

## Evaluation Metrics
All models were evaluated using the following metrics:
- **Accuracy**: Overall correctness of predictions
- **Precision**: Ability to avoid false positives
- **Recall**: Ability to detect all positive cases
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under the Receiver Operating Characteristic curve

## Results

### Performance Comparison

| Metric | Logistic Regression | Random Forest |
|--------|---------------------|---------------|
| Test Accuracy | 0.9737 | 0.9561 |
| CV Accuracy (Mean) | 0.9769 | 0.9648 |
| CV Accuracy (Std) | 0.0141 | 0.0125 |
| Precision | 0.9762 | 0.9583 |
| Recall | 0.9754 | 0.9583 |
| F1-Score | 0.9758 | 0.9583 |
| ROC-AUC | 0.9965 | 0.9906 |

### Key Findings

1. **Logistic Regression Performance**:
   - Achieved excellent performance across all metrics
   - Test accuracy: 97.37%
   - ROC-AUC: 0.9965 (nearly perfect discrimination)
   - Cross-validation mean accuracy: 97.69% with low variance (±1.41%)
   - Confusion matrix: Only 3 misclassifications out of 114 test samples

2. **Random Forest Performance**:
   - Strong performance but slightly lower than Logistic Regression
   - Test accuracy: 95.61%
   - ROC-AUC: 0.9906 (excellent discrimination)
   - Cross-validation mean accuracy: 96.48% with low variance (±1.25%)
   - Confusion matrix: 5 misclassifications out of 114 test samples

3. **Feature Importance (Random Forest)**:
   - Top features identified: worst radius, worst perimeter, mean concave points, worst concave points
   - These features align with medical knowledge about tumor characteristics
   - Feature importance analysis provides interpretability for medical diagnosis

## Model Selection

### Recommended Model: Logistic Regression

**Rationale**:
1. **Superior Metrics**: Achieved higher accuracy, precision, recall, F1-score, and ROC-AUC
2. **Interpretability**: Coefficients provide clear insight into feature contributions
3. **Computational Efficiency**: Faster training and prediction times
4. **Stability**: Consistent performance across cross-validation folds
5. **Simplicity**: Easier to deploy and maintain in production

### When to Consider Random Forest:
- If non-linear relationships are suspected in the data
- If feature importance analysis is critical for domain understanding
- If the dataset size increases significantly (Random Forest scales better)
- If interpretability is less critical than raw predictive power

## Visualizations Created

1. **Feature Correlation Heatmap**: Shows relationships between all 30 features
2. **Metrics Comparison Bar Charts**: Side-by-side comparison of all evaluation metrics
3. **Confusion Matrices**: Visual representation of prediction errors for both models
4. **ROC Curves**: Trade-off between true positive rate and false positive rate
5. **Feature Importance Plot**: Top 15 most important features according to Random Forest

## Conclusion

Both Logistic Regression and Random Forest achieved excellent performance on the breast cancer classification task, with accuracy above 95%. Logistic Regression emerged as the superior model with 97.37% test accuracy and 0.9965 ROC-AUC score.

The high performance of both models suggests that the WDBC dataset contains strong predictive signals for distinguishing between malignant and benign tumors. The feature importance analysis from Random Forest provides valuable insights into which tumor characteristics are most discriminative, aligning with established medical knowledge about breast cancer diagnosis.

This project successfully demonstrated the complete machine learning pipeline from data preprocessing to model evaluation, with comprehensive metrics and visualizations to support model selection decisions.

## Future Improvements

1. **Hyperparameter Tuning**: Use GridSearchCV or RandomizedSearchCV to optimize model parameters
2. **Additional Algorithms**: Test Support Vector Machines, Gradient Boosting, or Neural Networks
3. **Feature Selection**: Apply recursive feature elimination to potentially improve model performance
4. **Ensemble Methods**: Combine multiple models using voting or stacking classifiers
5. **External Validation**: Test models on independent datasets to ensure generalizability
