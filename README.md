# Breast Cancer Survival Analysis and 10-Year Mortality Prediction

## 1. Project Overview

This project uses the METABRIC breast cancer dataset to explore patient survival patterns and develop a machine learning classification model for studying observed 10-year all-cause mortality.

## 2. Objectives

- Understand and explore the METABRIC dataset.
- Perform data cleaning and preprocessing.
- Conduct exploratory data analysis.
- Study survival patterns using survival analysis techniques.
- Develop and evaluate machine learning classification models.
- Compare model performance using evaluation metrics.

## 3. Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Lifelines
- Joblib
- Jupyter Notebook

## 4. Project Workflow

1. Data Understanding
2. Data Preprocessing
3. Exploratory Data Analysis
4. Survival Analysis
5. Machine Learning Model Development
6. Model Evaluation and Saving

## 5. Machine Learning Models


Three classification algorithms were evaluated:

- Logistic Regression
- Decision Tree
- Random Forest

Evaluation Metric| Logistic Regression| Decision Tree| Random Forest
Accuracy| 66.47%| 61.52%| 66.47%
Class 1 Precision| 62.00%| 56.00%| 62.00%
Class 1 Recall| 63.16%| 61.84%| 65.13%
Class 1 F1-score| 62.54%| 58.75%| 63.26%
ROC-AUC| 0.7263| 0.6742| 0.7303
Brier Score| 0.2099| 0.2380| 0.2131

### Final Model Selection: Logistic Regression

Logistic Regression was selected as the final model.

The reasons for selecting Logistic Regression include:

- It provides an interpretable relationship between input features and predictions.
- It offers a relatively simple and efficient classification approach.
- Its performance can be evaluated transparently using classification metrics.
- It provides a useful baseline for comparing more complex algorithms.

The final selection should be interpreted in the context of the complete model comparison, rather than assuming it achieved the highest score on every metric.

## 6. Final Model Results

- Accuracy: 66.47%
- Class 1 Precision: 62%
- Class 1 Recall: 63%
- Class 1 F1-score: 63%
- ROC-AUC: Approximately 0.726

The saved model was successfully loaded and produced predictions identical to the original model.

## 7. Model Files

The trained model and preprocessing object are saved in the `models` folder:

- `logistic_regression_model.pkl`
- `preprocessor.pkl`

## 8. Limitations

This project is intended for educational and research purposes. The model is not clinically validated and must not be used for individual medical decisions. Its predictions are based on the available dataset and the defined 10-year outcome classification.

## 9. Conclusion

This project demonstrates the application of Python, survival analysis, and machine learning techniques to explore breast cancer survival data and observed 10-year mortality outcomes.