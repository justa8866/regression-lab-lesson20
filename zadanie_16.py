"""Lekcja 20, zadanie 16: OLS w czystym NumPy i stabilnosc numeryczna."""

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression


def main():
    data = fetch_california_housing()
    X, y = data.data, data.target

    # Przeskalowanie X poprawia kondycje X^T X, nie zmienia modelu.
    x_mean = X.mean(axis=0)
    x_std = X.std(axis=0)
    Z = (X - x_mean) / x_std
    design = np.column_stack([np.ones(len(X)), Z])  # kolumna intercept
    beta_std = np.linalg.inv(design.T @ design) @ design.T @ y
    beta_manual = np.r_[
        beta_std[0] - np.sum(beta_std[1:] * x_mean / x_std),
        beta_std[1:] / x_std,
    ]

    # np.linalg.lstsq: rozwiazywanie bez budowania X^T X.
    design_raw = np.column_stack([np.ones(len(X)), X])
    beta_lstsq = np.linalg.lstsq(design_raw, y, rcond=None)[0]
    sklearn_model = LinearRegression().fit(X, y)
    beta_sklearn = np.r_[sklearn_model.intercept_, sklearn_model.coef_]
    table = pd.DataFrame({
        'Parametr': ['Intercept'] + data.feature_names,
        'OLS_manual': beta_manual,
        'sklearn': beta_sklearn,
        'lstsq': beta_lstsq,
    })
    diff_manual = np.max(np.abs(beta_manual - beta_sklearn))
    diff_lstsq = np.max(np.abs(beta_lstsq - beta_sklearn))
    print('Zadanie 16 - analityczne OLS')
    print(table.round(9).to_string(index=False))
    print(f'Max abs(manual - sklearn): {diff_manual:.12g}')
    print(f'Max abs(lstsq - sklearn): {diff_lstsq:.12g}')
    print('Zgodnosc manual do 1e-6:', diff_manual < 1e-6)
    print(f'cond(X^T X) po standaryzacji: {np.linalg.cond(design.T @ design):.3e}')

    rng = np.random.default_rng(123)
    x1 = rng.normal(size=500)
    x2 = x1 + rng.normal(scale=1e-10, size=500)  # prawie identyczna cecha
    X_problem = np.column_stack([np.ones(len(x1)), x1, x2])
    y_problem = 3 + 2 * x1 + rng.normal(scale=0.01, size=len(x1))
    cond = np.linalg.cond(X_problem.T @ X_problem)
    print('\nPrzyklad skrajnej wspolliniowosci:')
    print(f'cond(X_problem^T X_problem): {cond:.3e}')
    stable = np.linalg.lstsq(X_problem, y_problem, rcond=None)[0]
    print('Wspolczynniki lstsq:', np.round(stable, 5))
    try:
        unstable = np.linalg.inv(X_problem.T @ X_problem) @ X_problem.T @ y_problem
        print('Wspolczynniki inv(X^T X) X^T y:', np.round(unstable, 5))
        print('Roznica maksymalna:', np.max(np.abs(stable - unstable)))
    except np.linalg.LinAlgError as error:
        print('Metoda z inv nie udala sie:', error)
    print('Wniosek: przy niemal zaleznych kolumnach X^T X jest zle uwarunkowana. '
          'Preferuj np.linalg.lstsq (SVD), ewentualnie regularyzacje.')


if __name__ == '__main__':
    main()
