# Diabetes-Prediction-using-KNN
Overview This project applies K-Nearest Neighbors (KNN) classification to predict diabetes outcomes based on patient health metrics.
The workflow includes Exploratory Data Analysis (EDA), data preprocessing, domain-specific analysis, model creation, evaluation & validation, and data balancing using SMOTE to improve accuracy.

## Dataset

Source: Pima Indians Diabetes Dataset
Rows: 768

## Features:
Pregnancies
Glucose
BloodPressure
SkinThickness
Insulin
BMI
DiabetesPedigreeFunction
Age
Target Variable: Outcome (0 = Non-diabetic, 1 = Diabetic)


## Project Workflow
1. Exploratory Data Analysis (EDA)
Checked distributions of features (histograms, boxplots).

Identified missing or zero values in Insulin, SkinThickness, and BloodPressure.

Correlation analysis showed Glucose and BMI as strong predictors.

Domain insight: High glucose levels and BMI are strongly associated with diabetes risk.

2. Preprocessing
Replaced zero values with median imputation for medical features.

Normalized numerical features (important for KNN distance calculations).

Split dataset into train/test sets.

3. Domain Analysis
Medical relevance:

Glucose is the most critical predictor.

Age and Pregnancies show moderate influence.

BMI is a strong lifestyle-related factor.

Domain insight: Recall is more important than accuracy in medical predictions (better to catch more true positives).

4. Model Creation
Implemented KNN Classifier using scikit-learn.

Tuned hyperparameters (k, distance metric, weights).

Compared performance across different k values (from 3 to 15).

5. Evaluation
Metrics: Accuracy, Precision, Recall, F1-score, ROC-AUC.

Confusion matrix used to visualize classification performance.

Example: “Model achieved 78% accuracy, but recall was 82%, which is critical for medical predictions.”

6. Validation
Applied cross-validation to ensure robustness.

Compared KNN with Logistic Regression and Random Forest as baselines.

7. Data Balancing (SMOTE)
Applied Synthetic Minority Oversampling Technique (SMOTE) to handle class imbalance.

Improved recall and F1-score significantly after balancing.

Example: “Recall improved from 74% to 88% after SMOTE.”

## Results
Best KNN model achieved:

Accuracy: ~78%

Precision: ~76%

Recall: ~88% (after SMOTE)

F1-score: ~81%

Domain insight: In healthcare, recall is prioritized to minimize false negatives.

## Tech Stack
Python

Pandas, NumPy

Scikit-learn

Matplotlib, Seaborn

Imbalanced-learn (SMOTE)
