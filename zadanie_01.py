"""Lekcja 20, zadanie 1: regresja liniowa OLS od podstaw.

Uruchom: python zadanie_01.py
Wymaga: numpy, matplotlib, scikit-learn.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


def main():
    rng = np.random.default_rng(42)
    x = np.linspace(0, 10, 50)
    y = 3 * x + 2 + rng.normal(0, 1.5, len(x))

    # Analityczna metoda najmniejszych kwadratow (bez sklearn).
    x_avg, y_avg = x.mean(), y.mean()
    w = np.sum((x - x_avg) * (y - y_avg)) / np.sum((x - x_avg) ** 2)
    b = y_avg - w * x_avg

    sklearn_model = LinearRegression().fit(x.reshape(-1, 1), y)
    print('Zadanie 1 - prosta regresja liniowa od zera')
    print(f'OLS recznie: y = {w:.4f}x + {b:.4f}')
    print(f'sklearn:     y = {sklearn_model.coef_[0]:.4f}x + {sklearn_model.intercept_:.4f}')
    print(f'Roznica nachylenia: {abs(w - sklearn_model.coef_[0]):.12f}')
    print(f'Roznica intercept: {abs(b - sklearn_model.intercept_):.12f}')
    print('Oczekiwane parametry: w = 3, b = 2 (roznice wynikaja z szumu).')

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(x, y, alpha=0.75, label='Dane z szumem')
    ax.plot(x, 3 * x + 2, '--', label='Prawdziwa relacja: 3x + 2')
    ax.plot(x, w * x + b, label=f'OLS: {w:.2f}x + {b:.2f}', linewidth=2)
    ax.set(title='Zadanie 1: OLS od podstaw', xlabel='x', ylabel='y')
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig('zadanie_01_wykres.png', dpi=150)
    plt.close(fig)
    print('Wykres: zadanie_01_wykres.png')


if __name__ == '__main__':
    main()
