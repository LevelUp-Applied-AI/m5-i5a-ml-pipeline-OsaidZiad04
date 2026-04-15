"""
Module 5 Week A — Challenge Extensions
Independent implementation of Tier 1, Tier 2, and Tier 3 challenges.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import classification_report
from sklearn.preprocessing import PolynomialFeatures, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# Import dependencies from the main assignment file
# Ensure your main file is named 'evaluation_pipeline.py'
from evaluation_pipeline import (
    load_and_prepare,
    define_models,
    evaluate_models,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)

# ==========================================
# TIER 1: PER-CLASS ANALYSIS
# ==========================================
def run_per_class_analysis(models, X, y, cv=5):
    """
    Run cross_val_predict to get out-of-fold predictions and generate
    a full classification_report to analyze per-class performance.
    """
    print("\n" + "="*50)
    print("TIER 1: PER-CLASS ANALYSIS")
    print("="*50)
    
    for name, pipeline in models.items():
        if "Dummy" in name:
            continue  # Focus per-class analysis on real models
            
        print(f"\n--- Classification Report: {name} ---")
        y_pred_cv = cross_val_predict(pipeline, X, y, cv=cv)
        report = classification_report(y, y_pred_cv)
        print(report)


# ==========================================
# TIER 2: PIPELINE FACTORY & FEATURE ENGINEERING
# ==========================================
def build_pipeline(classifier, use_poly=False):
    """
    Factory function that constructs a ColumnTransformer + model pipeline.
    Adds interaction features if use_poly is True.
    """
    encoder = OneHotEncoder(drop="first", sparse_output=False, handle_unknown='ignore')
    
    if use_poly:
        num_transformer = Pipeline([
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=2, interaction_only=True))
        ])
    else:
        num_transformer = StandardScaler()

    preprocessor = ColumnTransformer(transformers=[
        ("num", num_transformer, NUMERIC_FEATURES),
        ("cat", encoder, CATEGORICAL_FEATURES)
    ])
    
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])


def test_feature_engineering(X, y):
    """
    Compare a base Logistic Regression model with one using polynomial interaction features.
    """
    print("\n" + "="*50)
    print("TIER 2: FEATURE ENGINEERING COMPARISON")
    print("="*50)
    
    clf = LogisticRegression(C=1.0, random_state=42, max_iter=1000, class_weight="balanced")
    
    pipe_standard = build_pipeline(clf, use_poly=False)
    pipe_poly = build_pipeline(clf, use_poly=True)
    
    custom_models = {
        "LogReg_Base": pipe_standard,
        "LogReg_With_Interactions": pipe_poly
    }
    
    results = evaluate_models(custom_models, X, y)
    print(results[['model', 'f1_mean', 'accuracy_mean']].to_string(index=False))


# ==========================================
# TIER 3: CUSTOM STRATIFIED K-FOLD
# ==========================================
def custom_stratified_kfold(X, y, k=5, random_state=42):
    """
    Implement stratified k-fold cross-validation from scratch using only NumPy and pandas.
    Preserves class proportions and handles edge cases where k doesn't divide evenly.
    """
    np.random.seed(random_state)
    
    # Reset indices to ensure positional slicing works correctly
    X_reset = X.reset_index(drop=True)
    y_reset = y.reset_index(drop=True)
    
    # Dictionary mapping each class to its array of indices
    indices_by_class = {c: np.where(y_reset == c)[0] for c in np.unique(y_reset)}
    
    for c in indices_by_class:
        np.random.shuffle(indices_by_class[c])
        
    folds = [[] for _ in range(k)]
    
    # Distribute indices proportionally
    for c, indices in indices_by_class.items():
        base_size = len(indices) // k
        remainder = len(indices) % k
        
        fold_sizes = np.full(k, base_size, dtype=int)
        fold_sizes[:remainder] += 1
        
        current_idx = 0
        for i in range(k):
            folds[i].extend(indices[current_idx:current_idx + fold_sizes[i]])
            current_idx += fold_sizes[i]
            
    # Yield train and test index arrays for each fold
    for i in range(k):
        test_idx = np.array(folds[i])
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        
        np.random.shuffle(test_idx)
        np.random.shuffle(train_idx)
        
        yield train_idx, test_idx


def test_custom_cv(X, y):
    """
    Validate the custom CV engine by checking fold sizes and class distribution.
    """
    print("\n" + "="*50)
    print("TIER 3: CUSTOM CV ENGINE VALIDATION")
    print("="*50)
    
    fold_num = 1
    for train_idx, test_idx in custom_stratified_kfold(X, y, k=5):
        y_test_fold = y.iloc[test_idx]
        churn_rate = y_test_fold.mean()
        
        print(f"Fold {fold_num} - Test Size: {len(test_idx)} | "
              f"Churn Rate (Target ~16%): {churn_rate:.2%}")
        fold_num += 1


# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    print("Loading data via evaluation_pipeline...")
    data = load_and_prepare()
    
    if data is not None:
        X, y = data
        
        # We use the full training subset for CV as instructed in Task 1
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Run Tier 1
        models = define_models()
        run_per_class_analysis(models, X_train, y_train)
        
        # Run Tier 2
        test_feature_engineering(X_train, y_train)
        
        # Run Tier 3
        test_custom_cv(X_train, y_train)