#!/usr/bin/env python3
"""
Credit Risk Model Training Script - Adaptive Categorical Encoding
Trains and saves the best XGBoost model for credit risk classification
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV
from xgboost import XGBClassifier
import joblib


def train_and_save_model():
    """Train XGBoost model with adaptive categorical encoding and L2 regularization"""
    
    print("Loading and preprocessing data...")
    
    # Load dataset
    df = pd.read_csv("credit_risk_dataset_50_entities.csv")
    
    # Drop duplicates
    print("Number of duplicate rows:", df.duplicated().sum())
    df = df.drop_duplicates()
    
    # Drop identifiers
    df = df.drop(["entity_id", "entity_name"], axis=1)
    
    # Fill missing values
    df["hedging_policy"] = df["hedging_policy"].fillna("Unknown")
    df["sanctions_exposure"] = df["sanctions_exposure"].fillna("Unknown")
    
    # Separate features and target
    X = df.drop("risk_bucket", axis=1)
    y = df["risk_bucket"]
    
    # Split first (avoid leakage)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.1, stratify=y, random_state=42
    )
    
    # Encode target
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc = le.transform(y_test)
    
    # Identify categorical & numeric cols
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = X.select_dtypes(exclude=["object"]).columns.tolist()
    
    # Adaptive encoders
    transformers = [("num", StandardScaler(), numeric_cols)]
    for col in categorical_cols:
        n_unique = X_train[col].nunique()
        if n_unique >= 10:
            print(f"Using OrdinalEncoder for {col} ({n_unique} unique values)")
            transformers.append((f"ord_{col}", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), [col]))
        else:
            print(f"Using OneHotEncoder for {col} ({n_unique} unique values)")
            transformers.append((f"ohe_{col}", OneHotEncoder(handle_unknown="ignore"), [col]))
    
    # Column transformer
    xgb_preprocessor = ColumnTransformer(transformers=transformers)
    
    # XGBoost pipeline
    xgb_pipeline = Pipeline(steps=[
        ("preprocessor", xgb_preprocessor),
        ("classifier", XGBClassifier(
            use_label_encoder=False,
            eval_metric='logloss',
            random_state=42
        ))
    ])
    
    # Parameter grid
    param_grid = {
        'classifier__n_estimators': [50, 100, 150],
        'classifier__max_depth': [3, 4, 5,7],
        'classifier__learning_rate': [0.01, 0.1, 0.2],
        'classifier__subsample': [0.8, 1.0],
        'classifier__colsample_bytree': [0.8, 1.0],
        'classifier__reg_lambda': [0.1, 1, 5, 10]  # L2 regularization
    }
    
    print("Starting GridSearch for XGBoost optimization...")
    
    # GridSearch
    grid = GridSearchCV(
        estimator=xgb_pipeline,
        param_grid=param_grid,
        scoring='accuracy',
        cv=5,
        verbose=1,
        n_jobs=-1
    )
    
    grid.fit(X_train, y_train_enc)
    
    print("Best Parameters:", grid.best_params_)
    print("Best CV Accuracy:", grid.best_score_)
    
    # Evaluate on test
    y_pred_xgb = grid.best_estimator_.predict(X_test)
    test_acc = accuracy_score(y_test_enc, y_pred_xgb)
    print("XGBoost Test Accuracy:", test_acc)
    
    # Save best model
    joblib.dump(grid.best_estimator_, "credit_risk_xgboost_model.pkl")
    print("✓ Saved XGBoost model as 'credit_risk_xgboost_model.pkl'")
    
    # Save label encoder
    joblib.dump(le, "label_encoder.pkl")
    print("✓ Saved label encoder as 'label_encoder.pkl'")
    
    # Save metadata
    model_info = {
        'feature_names': X.columns.tolist(),
        'categorical_cols': categorical_cols,
        'numeric_cols': numeric_cols,
        'target_classes': list(le.classes_),
        'encoded_classes': list(grid.best_estimator_.classes_),
        'model_params': grid.best_params_,
        'cv_accuracy': grid.best_score_,
        'test_accuracy': test_acc
    }
    joblib.dump(model_info, "model_info.pkl")
    print("✓ Saved model metadata as 'model_info.pkl'")
    
    print("\n🎉 Training completed successfully!")
    print(f"📊 Final Test Accuracy: {test_acc:.4f}")
    print(f"🎯 Target classes: {le.classes_}")
    
    return grid.best_estimator_


if __name__ == "__main__":
    train_and_save_model()