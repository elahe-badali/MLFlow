This project focuses on training, evaluating, and tracking machine learning models for Airbnb listing demand prediction using MLflow. The objective is to build reproducible experiments, compare multiple model versions, prevent data leakage, and select the best clean model based on evaluation metrics.

## 1. Load the Dataset

The cleaned feature dataset generated in HW01 is loaded from versioned CSV or Parquet files together with its metadata. This ensures that all experiments use the same reproducible dataset version.

## 2. Define Target and Forbidden Columns

The target variable is defined as `high_demand_proxy`, while audit fields, identifiers, future-window columns, and the target itself are excluded from model inputs to prevent data leakage.

## 3. Create a Leaky Feature Set

A separate feature set is intentionally created using `future_available_rate_30d` to demonstrate how future information can produce unrealistic model performance.

## 4. Train/Test Split

The dataset is divided into training and testing subsets using stratified sampling to preserve the original target class distribution in both sets.

## 5. Build Preprocessing Pipeline

A preprocessing pipeline is created using a ColumnTransformer. Numeric features are imputed and scaled, while categorical features are imputed and one-hot encoded before model training.

## 6. Create Evaluation Helpers

Helper functions are implemented to calculate common classification metrics including Accuracy, Precision, Recall, F1 Score, and ROC-AUC for all experiments.

## 7. Create Artifact Helpers

Additional helper functions generate artifacts such as confusion matrices, classification reports, feature lists, and dataset metadata snapshots for MLflow tracking.

## 8. Build MLflow Experiment Helper

A reusable experiment function is created to train models, evaluate performance, log parameters, metrics, tags, artifacts, and save the full sklearn pipeline to MLflow.

## 9. Run 0 — Intentionally Leaky Logistic Regression

A logistic regression model is trained using the leaky feature set. The model achieves perfect performance because it has access to future information and is used only to demonstrate data leakage.

## 10. Run 1 — Dummy Baseline

A DummyClassifier is trained as a baseline model. This provides a minimum performance benchmark that all real models should outperform.

## 11. Run 2 — Clean Logistic Regression

A logistic regression model is trained using only valid historical features. The model achieves strong predictive performance without introducing leakage.

## 12. Run 3 — Class-Weighted Logistic Regression

A second logistic regression model is trained using balanced class weights to improve class handling and compare precision and recall against the standard logistic regression.

## 13. Run 4 — Threshold Tuning

Different classification thresholds are evaluated to analyze how precision, recall, and F1 score change as the decision threshold varies.

## 14. Run 5 — Random Forest Model

A RandomForestClassifier is trained as a nonlinear alternative to logistic regression. This model achieved the strongest overall performance among all clean models.

## 15. Compare MLflow Runs

All MLflow runs are retrieved and compared using their logged metrics, model family, and leakage status to identify the strongest clean candidate.

## 16. Select Final Candidate

The best clean model is selected based on F1 score, ROC-AUC, precision-recall balance, reproducibility, and absence of leakage.

## 17. Final Model Selection

The Random Forest model was selected as the final candidate because it achieved the highest performance among all clean experiments while maintaining a fully reproducible MLflow workflow.

### Selected Model Metrics

| Metric | Value |
|----------|----------|
| Accuracy | 0.9819 |
| Precision | 0.9869 |
| Recall | 0.9894 |
| F1 Score | 0.9881 |
| ROC-AUC | 0.9939 |

## Conclusion

This project demonstrates a complete machine learning experimentation workflow using MLflow. Multiple model types were trained and compared, data leakage was explicitly identified and avoided, and all experiments were fully tracked with parameters, metrics, tags, artifacts, and model versions. The final Random Forest model provides strong predictive performance and can be used as the deployment candidate for future serving and inference tasks.
