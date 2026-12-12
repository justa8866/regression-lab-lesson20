"""Lekcja 20, zadanie 9: analityczne OLS vs iteracyjny SGDRegressor."""

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main():
    data = fetch_california_housing()
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    models = {
        'OLS': LinearRegression(),
        'SGD': Pipeline([
            ('scaler', StandardScaler()),
            ('sgd', SGDRegressor(penalty=None, max_iter=4000, tol=1e-5,
                                 eta0=0.005, average=True, random_state=42)),
        ]),
    }
    rows = []
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(X_train, y_train)
        duration = time.perf_counter() - start
        rows.append({
            'Model': name,
            'R2_train': r2_score(y_train, model.predict(X_train)),
            'R2_test': r2_score(y_test, model.predict(X_test)),
            'MSE_test': mean_squared_error(y_test, model.predict(X_test)),
            'Czas_s': duration,
        })

    scaler = models['SGD'].named_steps['scaler']
    sgd = models['SGD'].named_steps['sgd']
    coef_ols = models['OLS'].coef_
    coef_sgd_original = sgd.coef_ / scaler.scale_
    intercept_sgd_original = sgd.intercept_[0] - np.sum(
        sgd.coef_ * scaler.mean_ / scaler.scale_
    )
    coef_compare = pd.DataFrame({
        'Cecha': data.feature_names,
        'OLS_raw': coef_ols,
        'SGD_raw': coef_sgd_original,
        'Abs_roznica': np.abs(coef_ols - coef_sgd_original),
    })
    print('Zadanie 9 - OLS vs SGD')
    print(pd.DataFrame(rows).round(5).to_string(index=False))
    print('\nWspolczynniki w tej samej, oryginalnej skali:')
    print(coef_compare.round(5).to_string(index=False))
    print(f'Intercept OLS: {models["OLS"].intercept_:.5f}; '
          f'intercept SGD przeliczony: {intercept_sgd_original:.5f}')
    print('SGD wymaga standaryzacji z uwagi na wspolny rozmiar kroku gradientowego '
          'dla cech o roznych skalach. OLS nie wymaga jej do poprawnego dopasowania.')
    print('SGD moze miec minimalnie inne parametry, bo jest metoda przyblizona.')

    # Porownanie w JEDNEJ skali: efekt zmiany cechy o 1 odchylenie standardowe.
    coef_ols_std = coef_ols * scaler.scale_
    coef_sgd_std = sgd.coef_
    positions = np.arange(len(data.feature_names))
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(positions - 0.18, coef_ols_std, 0.36, label='OLS')
    ax.bar(positions + 0.18, coef_sgd_std, 0.36, label='SGD')
    ax.set_xticks(positions, data.feature_names, rotation=40, ha='right')
    ax.set(title='Porownanie wspolczynnikow w skali standaryzowanej', ylabel='Wspolczynnik')
    ax.legend()
    ax.axhline(0, color='black', linewidth=0.7)
    fig.tight_layout()
    fig.savefig('zadanie_09_wykres.png', dpi=150)
    plt.close(fig)
    print('Wykres: zadanie_09_wykres.png')


if __name__ == '__main__':
    main()
