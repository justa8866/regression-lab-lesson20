"""Lekcja 20, zadanie 6: porownanie 5-fold i 10-fold CV."""

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score


def main():
    X, y = fetch_california_housing(return_X_y=True)
    results = {}
    print('Zadanie 6 - cross-validation')
    for folds in (5, 10):
        # Shuffle zapewnia podobna reprezentacje roznych regionow w foldach.
        cv = KFold(n_splits=folds, shuffle=True, random_state=42)
        scores = cross_val_score(LinearRegression(), X, y, scoring='r2', cv=cv)
        results[folds] = scores
        print(f'K = {folds}; R2 foldow: {np.round(scores, 4)}')
        print(f'K = {folds}; srednia R2 = {scores.mean():.4f}, '
              f'odchylenie std = {scores.std():.4f}')
    most_stable = min(results, key=lambda k: results[k].std())
    print(f'W tej konkretnej realizacji bardziej stabilne (mniejsza std): K={most_stable}.')
    print('Uwaga: mniejsza zmiennosc foldow nie dowodzi, ze dane K '
          'zawsze jest lepsze; rozmiary walidacji roznia sie.')


if __name__ == '__main__':
    main()
