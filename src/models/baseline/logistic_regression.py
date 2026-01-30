"""
Logistic Regression baseline model for stock price direction prediction.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from preprocess import full_preprocessing_pipeline


def train_logistic_regression():
    """
    Train and evaluate a Logistic Regression model for stock price direction prediction.

    Returns:
        dict: Contains model, scaler, and evaluation metrics
    """
    # Run full preprocessing pipeline
    data = full_preprocessing_pipeline(
        ticker='AAPL',
        start_date='2020-01-01',
        end_date='2020-12-31',
        model_name='logistic_regression',
        save_intermediate=True
    )

    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)  # No fit to avoid data leakage

    # Train model
    print("\n=== Training Logistic Regression ===")
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_scaled, y_train)

    # Make predictions
    predictions = model.predict(X_test_scaled)

    # Evaluate
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions)

    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"\nClassification Report:\n{report}")

    return {
        'model': model,
        'scaler': scaler,
        'accuracy': accuracy,
        'predictions': predictions,
        'y_test': y_test
    }


if __name__ == '__main__':
    results = train_logistic_regression()
    print("\n=== Logistic Regression Training Complete ===")
