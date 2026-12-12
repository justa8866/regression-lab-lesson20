"""Lekcja 20, zadanie 3: MSE, RMSE, MAE i R2 na train/test."""

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def calculate_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        'MSE': mse,
        'RMSE': np.sqrt(mse),
        'MAE': mean_absolute_error(y_true, y_pred),
        'R2': r2_score(y_true, y_pred),
    }


def main():
    X, y = fetch_california_housing(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression().fit(X_train, y_train)
    train = calculate_metrics(y_train, model.predict(X_train))
    test = calculate_metrics(y_test, model.predict(X_test))
    print('Zadanie 3 - metryki regresji (California Housing)')
    print(pd.DataFrame({'Train': train, 'Test': test}).round(4).to_string())
    print(f'R2 test = {test["R2"]:.4f}: model wyjasnia okolo '
          f'{test["R2"] * 100:.2f}% zmiennosci targetu na zbiorze testowym.')
    print('Uwaga: cel w zbiorze California Housing jest wyrazony w jednostkach 100 000 USD.')


if __name__ == '__main__':
    main()
