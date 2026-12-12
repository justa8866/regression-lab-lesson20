"""Lekcja 20, zadanie 12: 95% przedzialy predykcji i pokrycie.

Przedzial dla NOWEJ obserwacji (prediction interval), a nie przedzial
ufnosci dla sredniej E[y|x]. Tylko ten pierwszy sluzy do coverage y_test.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


def main():
    X, y = fetch_california_housing(return_X_y=True)
    rng = np.random.default_rng(42)
    sample = rng.choice(len(y), size=1000, replace=False)
    X, y = X[sample], y[sample]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression().fit(X_train, y_train)
    pred_train = model.predict(X_train)
    pred_test = model.predict(X_test)

    n, p = X_train.shape
    residual_var = np.sum((y_train - pred_train)**2) / (n - p - 1)
    design_train = np.column_stack([np.ones(n), X_train])
    design_test = np.column_stack([np.ones(len(X_test)), X_test])
    # Pseudoodwrotnosc zapobiega niestabilnosci przy korelacji kolumn.
    inv_xtx = np.linalg.pinv(design_train.T @ design_train)
    leverage = np.einsum('ij,jk,ik->i', design_test, inv_xtx, design_test)
    se_new = np.sqrt(residual_var * (1 + np.maximum(leverage, 0)))
    z_975 = 1.96  # Przy n_train ~800: z bliskie t_(n-p-1; 0.975).
    lower, upper = pred_test - z_975 * se_new, pred_test + z_975 * se_new
    covered = (y_test >= lower) & (y_test <= upper)
    coverage = 100 * covered.mean()

    print('Zadanie 12 - przedzialy predykcji 95% dla nowych obserwacji')
    print(f'Zbior treningowy: {n} probek; testowy: {len(X_test)}')
    print(f'Pokrycie (coverage): {coverage:.2f}% ({covered.sum()}/{len(covered)}).')
    print('Wynik moze odbiegac od 95%: model liniowy i zalozenia o bledach '
          'nie musza byc spelnione w rzeczywistych danych.')
    print('UWAGA: przedzial ufnosci dla sredniej bylby wezszy '
          '(bez skladnika +1 w wariancji predykcji).')

    order = np.argsort(pred_test)
    # 80 z 200 probek, zeby przedzialy byly czytelne.
    selected = order[::max(1, len(order) // 80)]
    indices = np.arange(len(selected))
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.errorbar(indices, pred_test[selected],
                yerr=[pred_test[selected] - lower[selected],
                      upper[selected] - pred_test[selected]],
                fmt='o', markersize=3, capsize=1.5, label='95% przedzial predykcji')
    ax.scatter(indices, y_test[selected], s=15, color='red', label='Wartosc rzeczywista')
    ax.set(title=f'Przedzialy predykcji 95% (coverage={coverage:.1f}%)',
           xlabel='Obserwacje testowe (posortowane wg predykcji)',
           ylabel='Wartosc domu [100 tys. USD]')
    ax.legend()
    fig.tight_layout()
    fig.savefig('zadanie_12_wykres.png', dpi=150)
    plt.close(fig)
    print('Wykres: zadanie_12_wykres.png')


if __name__ == '__main__':
    main()
