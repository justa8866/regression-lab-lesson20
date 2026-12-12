"""Lekcja 20, zadanie 5: analiza reszt i Q-Q plot bez scipy."""

import math
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


def jarque_bera(values):
    """Statystyka JB; dla chi2(df=2) wartosc p = exp(-JB/2)."""
    v = np.asarray(values, dtype=float)
    centered = v - v.mean()
    std = np.sqrt(np.mean(centered**2))
    skewness = np.mean((centered / std)**3)
    excess_kurtosis = np.mean((centered / std)**4) - 3
    jb = len(v) / 6 * (skewness**2 + excess_kurtosis**2 / 4)
    return jb, math.exp(-jb / 2)


def main():
    X, y = fetch_california_housing(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression().fit(X_train, y_train)
    predicted = model.predict(X_test)
    residuals = y_test - predicted
    jb, p = jarque_bera(residuals)
    print('Zadanie 5 - analiza reszt')
    print(f'Srednia reszt: {residuals.mean():.4f}; odchylenie: {residuals.std():.4f}')
    print(f'Jarque-Bera: {jb:.3f}; przyblizone p-value: {p:.7f}')
    print('Wniosek (alpha=0.05):',
          'odrzucamy normalnosc reszt.' if p < 0.05 else
          'brak podstaw do odrzucenia normalnosci reszt.')

    sorted_residuals = np.sort(residuals)
    theoretical = np.array([NormalDist().inv_cdf((i + 0.5) / len(residuals))
                            for i in range(len(residuals))])
    standardized = (sorted_residuals - residuals.mean()) / residuals.std()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].hist(residuals, bins=40, edgecolor='white')
    axes[0].set(title='Histogram reszt', xlabel='Reszta')
    axes[1].scatter(predicted, residuals, s=9, alpha=0.35)
    axes[1].axhline(0, linestyle='--', color='red')
    axes[1].set(title='Reszty vs predykcje', xlabel='Predykcja', ylabel='Reszta')
    axes[2].scatter(theoretical, standardized, s=9, alpha=0.35)
    axes[2].plot([theoretical.min(), theoretical.max()],
                 [theoretical.min(), theoretical.max()], '--', color='red')
    axes[2].set(title='Q-Q plot', xlabel='Kwantyl teoretyczny', ylabel='Reszta standaryzowana')
    fig.tight_layout()
    fig.savefig('zadanie_05_wykres.png', dpi=150)
    plt.close(fig)
    print('Wykres: zadanie_05_wykres.png')


if __name__ == '__main__':
    main()
