import pandas as pd
import numpy as np
import time as time
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import RocCurveDisplay, accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance
import xgboost as xgb
from xgboost import plot_importance
import matplotlib.pyplot as plt

# Useful functions

def plot_roc_curve(model, X, Y, model_name):
    RocCurveDisplay.from_estimator(model, X, Y, name='Absent (Class 1)')
    plt.plot([0, 1], [0, 1], "k--", label="chance level (AUC = 0.5)")
    plt.title(f"ROC Curve on Test Data - {model_name}")
    plt.legend()
    plt.savefig(f"roc_{model_name}.png")
    plt.show()
    
def plot_var_importance_scale(model, model_name):
    feat_importances = pd.Series(model.coef_[0], index=X.columns)

    top = feat_importances.abs().sort_values(ascending=False).head(10)

    plt.figure(figsize=(10, 6))
    top.plot(kind='barh', color='skyblue')
    plt.gca().invert_yaxis() # Highest importance at the top
    plt.title(f"Feature Importance ({model_name})")
    plt.xlabel("Absolute Coefficient Magnitude")
    plt.savefig(f"var_scale_{model_name}", bbox_inches='tight')
    plt.show()
    
def plot_confusion_matrix(Y_test, Y_pred, target_names, model):
    # Confusion matrix
    cm = confusion_matrix(Y_test, Y_pred)
    
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)

    disp.plot(cmap=plt.cm.Blues, values_format='d')

    plt.title(f"Confusion Matrix: {model}")
    plt.savefig(f"confusion_matrix_{model}.png")
    
def get_accuracy_report(Y_pred, Y_test, model_name):
    # Calculate final accuracy and classification error rate
    test_accuracy = accuracy_score(Y_test, Y_pred)
    test_error = 1 - test_accuracy

    print(f"{model_name} Test Accuracy: {test_accuracy:.6g}")
    print(f"{model_name} Test Error: {test_error:.6g}")
    print("\nClassification Report:")
    print(classification_report(Y_test, Y_pred))
    
def plot_scores(x, y, best, parameter, model_name, score):
    # Plot cv results
    plt.figure(figsize=(10, 6))
    plt.plot(x, y, marker='o', label=f'{score} Error')
    if (best>0):
        plt.axvline(x=best, color='red', linestyle='--', label=f'Optimal ${parameter}$ ({best:.4g})')
    plt.xlabel(fr"{parameter}")
    plt.ylabel(f"{score} Error")
    plt.title(fr"{score} Error vs {parameter} for {model_name}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{score}_vs_{parameter}.png")
    
def plot_var_importance(importances, feature_names, model_name):
    # Sort indices by importance
    indices = np.argsort(importances)[::-1][:10]
    
    # Get top 10 important indices
    top_importances = importances[indices]
    top_names = feature_names[indices]

    # Create a horizontal bar chart
    plt.figure(figsize=(10, 6))
    y_pos = np.arange(len(top_names))
    plt.barh(y_pos, top_importances, align='center', color='teal')

    plt.yticks(y_pos, top_names)
    plt.gca().invert_yaxis()

    plt.xlabel("Gini Importance")
    plt.title(f"Feature Importances in {model_name}")
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(f"feature_importance_{model_name}.png")
    
def plot_combined_roc(models_list, model_names, X_test, Y_test):
    plt.figure(figsize=(10, 8))
    ax = plt.gca() # Get current axes to plot everything on one graph

    # Iterate through each model and plot its curve
    for model, name in zip(models_list, model_names):
        RocCurveDisplay.from_estimator(model, X_test, Y_test, ax=ax, name=name)

    # Add the diagonal 'chance' line
    plt.plot([0, 1], [0, 1], "k--", label="Chance level (AUC = 0.5)")
    
    plt.title("Combined ROC Curves: Model Comparison")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    # Save for your IEEE report
    plt.savefig("combined_roc_curves.png", dpi=300)
    plt.show()

# Load the data and split 80-20 training-test sets

gallstone = pd.read_excel('gallstone.xlsx',engine='openpyxl')
target_names = ['present','absent'] # gallstone present (0) or absent (1)

# See target variable distribution
print(gallstone.shape)
counts = gallstone.loc[:,'Gallstone Status'].value_counts()
print(counts)

# Isolate target and features
Y = gallstone.loc[:, 'Gallstone Status']
X = gallstone.loc[:, gallstone.columns != 'Gallstone Status']

# Split features and target into test and training data
X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)

# Scale training and test data for consistency

scaler = StandardScaler().set_output(transform="pandas")
scaler.fit(X_train)

X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test) # Use scaling parameters from training

# Set CV method and set random seed

kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Penalized logistic regression model (L2 Regularization)
print("\nPenalized Logistic Regression\n")

# Set parameter grid for ridge regression
param_grid = np.logspace(-4, 10, 100) # 100 values between 0.0001 and 10^10

start_time = time.time() # measure runtime

ridge = LogisticRegressionCV(
    Cs = param_grid,
    cv = kf,
    penalty='l2',
    random_state=42,
    max_iter=1000
)

ridge.fit(X_train_scaled, Y_train)

# Results from CV
print(f"\nBest C value (1/lambda): {ridge.C_[0]}")
print(f"Best Score: {ridge.scores_[1].mean(axis=0).max()}")
print(f"CV Error: {1-ridge.scores_[1].mean(axis=0).max()}\n")

end_time = time.time()
# Get runtime of ridge regression cross-validation
runtime = end_time - start_time
print(f"The code block took: {runtime} seconds\n")

# Plot variable importance and roc curve
plot_roc_curve(ridge, X_test_scaled, Y_test, 'Ridge')
plot_var_importance_scale(ridge, 'Ridge')

# Confusion matrix and accuracy report based on test set predictions
Y_pred = ridge.predict(X_test_scaled)
plot_confusion_matrix(Y_test, Y_pred, target_names, 'Ridge')
get_accuracy_report(Y_pred, Y_test, 'Ridge')

# Bagging
print("\nBagging\n")

# Use random forest with m=p
bagging_clf = RandomForestClassifier(
    n_estimators=1, 
    max_features=None, 
    oob_score=True, 
    bootstrap=True, 
    random_state=42,
    warm_start=True,
    n_jobs=-1
)

start_time = time.time() # measure runtime

# Get out-of-bag errors as a function of number of trees
oob_errors = []
tree_range = range(10, 501, 10) # Testing from 10 to 500 trees

for i in tree_range:
    bagging_clf.set_params(n_estimators=i)
    bagging_clf.fit(X_train_scaled, Y_train)
    
    # OOB error = 1 - OOB accuracy
    oob_error = 1 - bagging_clf.oob_score_
    oob_errors.append(oob_error)

# Plot oob classification error as a function of alpha
plot_scores(tree_range, oob_errors, -1, 'B (number of trees)', 'Bagging', 'OOB')

# Choose good enough B after OOB error stabilizes
print("\nChosen B: 300")
print(f"OOB Error at chosen B: {oob_errors[tree_range.index(300)]:.4g}\n")

end_time = time.time()
# Get runtime for bagging
runtime = end_time - start_time
print(f"The code block took: {runtime} seconds\n")

# Fit final bagging model
final_bagging = RandomForestClassifier(n_estimators=300, max_features=None, random_state=42)
final_bagging.fit(X_train_scaled, Y_train)

# Make predictions on the test set
Y_pred = final_bagging.predict(X_test_scaled)

# Classification Report for Bagging
get_accuracy_report(Y_pred, Y_test, 'Final Bagging Model')

# Confusion Matrix for Bagging
plot_confusion_matrix(Y_test, Y_pred, target_names, 'Bagging')

# Plot variable importance for bagging
plot_var_importance(final_bagging.feature_importances_, X_train_scaled.columns, "Bagging")

# Plot ROC curve for Bagging
plot_roc_curve(final_bagging, X_test_scaled, Y_test, 'Bagging')

# Random Forest
print("\nRandom Forest:\n")

# Parameters (we'll use tree range from earlier)
p = X_train_scaled.shape[1]
results = {}

# Define the feature subsets to test 3 different values of m (subset sizes)
configs = [
    ("Bagging (m=p)", None),
    ("RF (m=p/2)", p // 2),
    ("RF (m=sqrt(p))", "sqrt")
]

plt.figure(figsize=(10, 7))

# Plot error values for each of the m values
for label, m_feat in configs:
    errors = []
    # Initialize with warm_start=True to add trees incrementally
    rf = RandomForestClassifier(n_estimators=1, max_features=m_feat, 
                                oob_score=True, random_state=42, 
                                warm_start=True, n_jobs=-1)
    
    for n in tree_range:
        rf.set_params(n_estimators=n)
        rf.fit(X_train_scaled, Y_train)
        errors.append(1 - rf.oob_score_)
    
    plt.plot(tree_range, errors, label=label)
    print(f'\nOOB Error for m = {m_feat}: {errors[tree_range.index(300)]}')
    print(f'OOB Accuracy for m = {m_feat}: {1-np.array(errors[tree_range.index(300)])}\n')

plt.xlabel("Number of Trees")
plt.ylabel("OOB Classification Error Rate")
plt.title("OOB Error Rate Comparison: Bagging vs. Random Forest")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig("oob_error_vs_number_of_trees_rf.png")

start_time = time.time() # measure runtime

# Define a range of m values (max_features)
param_grid = {
    'max_features': [int(p**0.5), int(p/4), int(p/2), int(p*0.75), None]
}

# Try different m values using cross-validation
grid_search = GridSearchCV(
    RandomForestClassifier(n_estimators=300, random_state=42),
    param_grid,
    cv=kf,
    scoring='accuracy'
)

grid_search.fit(X_train_scaled, Y_train)
print(f"Best m value: {grid_search.best_params_['max_features']}")
print(f"Best CV Accuracy: {grid_search.best_score_:.4f}")
print(f"Best CV Error: {1-grid_search.best_score_:.4f}\n")

end_time = time.time()
# Get runtime of random forest
runtime = end_time - start_time
print(f"The code block took: {runtime} seconds\n")

# Fit final random forest model
best_m = grid_search.best_params_['max_features']
final_rf = RandomForestClassifier(n_estimators=300, max_features=best_m, random_state=42)
final_rf.fit(X_train_scaled, Y_train)

# Make predictions on the test set
Y_pred = final_rf.predict(X_test_scaled)

# Classification Report for Random Forest
get_accuracy_report(Y_pred, Y_test, 'Final Random Forest Model')

# Confusion Matrix for Random Forest
plot_confusion_matrix(Y_test, Y_pred, target_names, 'RF')

# Plot variable importance for Random Forest
plot_var_importance(final_rf.feature_importances_, X_train_scaled.columns, 'RF')

# Plot ROC curve for Random Forest
plot_roc_curve(final_rf, X_test_scaled, Y_test, 'RF')

# Boosting
print("\nBoosting:\n")

# max_depth=d, n_estimators=B, learning_rate=shrinkage
xgb_model = xgb.XGBClassifier(
    objective='binary:logistic',
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss'
)

start_time = time.time() # measure runtime

# Parameter grid for model Selection
param_grid = {
    'n_estimators': [500, 1000],   # B
    'max_depth': [3, 6],           # d
    'learning_rate': [0.01, 0.05], # lambda
    'reg_lambda': [0.1, 1]         # XGBoost L2 penalty
}

# Select best model
boost = GridSearchCV(xgb_model, param_grid, cv=kf, scoring='accuracy')
boost.fit(X_train_scaled, Y_train)

print(f"Best Parameters: {boost.best_params_}")
print(f"Best CV Accuracy: {boost.best_score_:.4f}")
print(f"Best CV Error: {1-boost.best_score_:.4f}\n")

end_time = time.time()
# Get runtime of boosting
runtime = end_time - start_time
print(f"The code block took: {runtime} seconds\n")

# Make predictions on the test set
Y_pred = boost.predict(X_test_scaled)

# Classification Report for xgboost
get_accuracy_report(Y_pred, Y_test, 'XGBoost')

# Confusion Matrix for xgboost
plot_confusion_matrix(Y_test, Y_pred, target_names, 'XGBoost')

# Plot variable importance for xgboost
best_boost = boost.best_estimator_
fig, ax = plt.subplots(figsize=(10, 6))
plot_importance(
    best_boost,
    importance_type='gain',
    ax=ax,
    show_values=False,
    max_num_features=10
)
plt.title("XGBoost Feature Importance by Gain")
plt.savefig("var_importance_xgboost.png", bbox_inches='tight')
plt.show()

# Plot ROC curve for XGBoost
plot_roc_curve(best_boost, X_test_scaled, Y_test, 'XGBoost')

# SVM (Linear Kernel)
print("\nSVM - Linear Kernel:\n")

# Initialize and fit SVM model
svm_linear = SVC(kernel='linear', random_state=42)
param_grid = {'C': np.logspace(-3, 2, 6)}

start_time = time.time() # measure runtime

# Use cross-validation to find best cost parameter
grid_svm = GridSearchCV(svm_linear, param_grid, cv=kf, scoring='accuracy')

grid_svm.fit(X_train_scaled, Y_train)

print(f"Best Cost (C): {grid_svm.best_params_['C']}")
print(f"Best CV Accuracy: {grid_svm.best_score_:.4f}\n")

end_time = time.time()
# Get runtime of SVM-Linear
runtime = end_time - start_time
print(f"The code block took: {runtime} seconds\n")

# Plot ROC curve for linear SVM
plot_roc_curve(grid_svm, X_test_scaled, Y_test, 'SVM-Linear')

# Make predictions on the test set
Y_pred = grid_svm.predict(X_test_scaled)

# Classification Report for SVM Linear
get_accuracy_report(Y_pred, Y_test, 'SVM-Linear')

# Confusion Matrix for SVM Linear
plot_confusion_matrix(Y_test, Y_pred, target_names, 'SVM-Linear')

# Plot variable importance for SVM Linear
plot_var_importance_scale(grid_svm.best_estimator_, 'SVM-Linear')

# SVM (Gaussian Kernel)
print("\nSVM - Gaussian Kernel:\n")

# Initialize and fit SVM Gaussian
svm_rbf = SVC(kernel='rbf', random_state=42)
param_grid = {
    'C': np.logspace(-2, 3, 6),      # 0.01, 0.1, 1, 10, 100, 1000
    'gamma': np.logspace(-4, 1, 6)   # 0.0001, 0.001, 0.01, 0.1, 1, 10
}

start_time = time.time() # measure runtime

# Tune cost and gamma parameters
grid_rbf = GridSearchCV(
    svm_rbf, 
    param_grid, 
    cv=kf, 
    scoring='accuracy', # Or 'neg_log_loss'
    n_jobs=-1           # Use all CPU cores to speed this up
)

grid_rbf.fit(X_train_scaled, Y_train)

print(f"Best Parameters: {grid_rbf.best_params_}")
print(f"Best CV Accuracy: {grid_rbf.best_score_:.4f}\n")

end_time = time.time()
# Get runtime of SVM-Gaussian
runtime = end_time - start_time
print(f"The code block took: {runtime} seconds\n")

# Importance based on how much accuracy drops when feature is shuffled
result = permutation_importance(
    grid_rbf.best_estimator_, 
    X_test_scaled, 
    Y_test, 
    n_repeats=10, 
    random_state=42
)

# Plot Variable importance for Gaussian SVM
feat_imp = pd.Series(result.importances_mean, index=X.columns).sort_values(ascending=False)
feat_imp.head(10).plot(kind='barh', color='orchid')
plt.gca().invert_yaxis()
plt.title("Permutation Importance (Gaussian SVM)")
plt.show()

# Plot ROC curve for Gaussian SVM
plot_roc_curve(grid_rbf, X_test_scaled, Y_test, 'SVM-Gaussian')

# Make predictions on the test set
Y_pred = grid_rbf.predict(X_test_scaled)

# Classification Report for SVM Linear
get_accuracy_report(Y_pred, Y_test, 'SVM-Gaussian')

# Confusion Matrix for SVM Linear
plot_confusion_matrix(Y_test, Y_pred, target_names, 'SVM-Gaussian')

# Consolidate all ROC plots
all_models = [
    ridge, 
    final_bagging, 
    final_rf, 
    boost.best_estimator_, 
    grid_svm.best_estimator_, 
    grid_rbf.best_estimator_
]

model_labels = [
    'L2 Logistic', 
    'Bagging', 
    'Random Forest', 
    'XGBoost', 
    'Linear SVM', 
    'Gaussian SVM'
]

# Generate the single consolidated plot
plot_combined_roc(all_models, model_labels, X_test_scaled, Y_test)
