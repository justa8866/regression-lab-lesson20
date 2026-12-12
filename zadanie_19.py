"""Lekcja 20, zadanie 19: wielomiany d=1,2,3,5,10 dla sygnalu 3 stopnia."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures


def main():
    rng = np.random.default_rng(42)
    X = rng.uniform(-3, 3, 200).reshape(-1, 1)
    x = X[:, 0]
    y = 0.5 * x**3 - 2 * x**2 + x + rng.normal(0, 2.5, len(x))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    grid = np.linspace(-3, 3, 400).reshape(-1, 1)
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.scatter(X_train[:, 0], y_train, s=12, alpha=0.35, label='Train')
    ax.scatter(X_test[:, 0], y_test, s=22, alpha=0.7, label='Test')
    results = []
    for degree in (1, 2, 3, 5, 10):
        model = make_pipeline(PolynomialFeatures(degree=degree, include_bias=False),
                              LinearRegression())
        model.fit(X_train, y_train)
        train_r2 = r2_score(y_train, model.predict(X_train))
        test_r2 = r2_score(y_test, model.predict(X_test))
        results.append({'Stopien': degree, 'R2_train': train_r2,
                        'R2_test': test_r2, 'Luka': train_r2 - test_r2})
        ax.plot(grid[:, 0], model.predict(grid), linewidth=1.6,
                label=f'd={degree}, R2 test={test_r2:.3f}')
    table = pd.DataFrame(results)
    best = int(table.loc[table['R2_test'].idxmax(), 'Stopien'])
    print('Zadanie 19 - regresja wielomianowa vs liniowa')
    print(table.round(4).to_string(index=False))
    print(f'Najlepszy stopien wg R2 test: {best}. Oczekiwany ksztalt to 3 stopien.')
    print('d=1 niedopasowuje krzywizny (underfitting).')
    print('d=10 moze nadmiernie dopasowac szum; sprawdz luke train-test. '
          'Dodatni, duzy wzrost luki sygnalizuje overfitting.')
    ax.set(title='Sygnal wielomianowy: stopnie 1/2/3/5/10', xlabel='x', ylabel='y')
    ax.set_ylim(np.min(y) - 6, np.max(y) + 6)
    ax.legend(ncol=2, fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig('zadanie_19_wykres.png', dpi=150)
    plt.close(fig)
    print('Wykres: zadanie_19_wykres.png')


if __name__ == '__main__':
    main()
