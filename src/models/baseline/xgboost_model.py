"""
XGBoost baseline model for stock price direction prediction.
"""

import xgboost as xgb
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from preprocess import full_preprocessing_pipeline


def train_xgboost():
    """
    Train and evaluate an XGBoost model for stock price direction prediction.

    Returns:
        dict: Contains model, evaluation metrics, and predictions
    """
    data = full_preprocessing_pipeline(
        ticker='AAPL',
        start_date='2020-01-01',
        end_date='2020-12-31',
        model_name='xgboost',
        save_intermediate=True
    )

    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']

    xgb_train = xgb.DMatrix(X_train, label=y_train, enable_categorical=True)
    xgb_test = xgb.DMatrix(X_test, label=y_test, enable_categorical=True)

    params = {
        'objective': 'binary:logistic',
        'max_depth': 5,
        'learning_rate': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'min_child_weight': 1,
        'eval_metric': 'auc'
    }
    n = 500

    print("\n=== Training XGBoost ===")
    model = xgb.train(params=params, dtrain=xgb_train, num_boost_round=n)

    prediction_proba = model.predict(xgb_test)
    predictions = np.round(prediction_proba).astype(int)

    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions)

    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"\nClassification Report:\n{report}")

    return {
        'model': model,
        'accuracy': accuracy,
        'predictions': predictions,
        'prediction_proba': prediction_proba,
        'y_test': y_test
    }


if __name__ == '__main__':
    results = train_xgboost()
    print("\n=== XGBoost Training Complete ===")
