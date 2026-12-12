"""Lekcja 20, zadanie 4: DummyRegressor vs LinearRegression."""

import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def main():
    X, y = fetch_california_housing(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    models = {
        'Baseline (srednia)': DummyRegressor(strategy='mean'),
        'LinearRegression': LinearRegression(),
    }
    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        results.append({'Model': name, 'MSE': mean_squared_error(y_test, y_pred),
                        'R2': r2_score(y_test, y_pred)})
    table = pd.DataFrame(results)
    mse_base = table.loc[0, 'MSE']
    mse_linear = table.loc[1, 'MSE']
    improvement = 100 * (mse_base - mse_linear) / mse_base
    print('Zadanie 4 - porownanie z baseline')
    print(table.round(4).to_string(index=False))
    print(f'Redukcja bledu MSE wzgledem baseline: {improvement:.2f}%.')
    print('Wybrana metryka poprawy: procentowe zmniejszenie MSE (nie R2).')


if __name__ == '__main__':
    main()
