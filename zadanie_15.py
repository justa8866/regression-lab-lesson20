"""Lekcja 20, zadanie 15: regresja liniowa a wielomiany 2, 3 i 5 stopnia."""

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
    X = np.linspace(-3, 3, 75).reshape(-1, 1)
    y = X[:, 0] ** 2 + 2 * X[:, 0] + 1 + rng.normal(0, 2, len(X))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    grid = np.linspace(-3.2, 3.2, 250).reshape(-1, 1)
    results = []
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(X_train[:, 0], y_train, s=22, alpha=0.7, label='Train')
    ax.scatter(X_test[:, 0], y_test, s=25, alpha=0.7, label='Test')
    for degree in (1, 2, 3, 5):
        model = make_pipeline(PolynomialFeatures(degree=degree, include_bias=False),
                              LinearRegression())
        model.fit(X_train, y_train)
        train_score = r2_score(y_train, model.predict(X_train))
        test_score = r2_score(y_test, model.predict(X_test))
        results.append({'Stopien': degree, 'R2_train': train_score,
                        'R2_test': test_score, 'Luka': train_score - test_score})
        ax.plot(grid[:, 0], model.predict(grid), label=f'd={degree}; test R2={test_score:.3f}')

    table = pd.DataFrame(results)
    best = int(table.loc[table['R2_test'].idxmax(), 'Stopien'])
    print('Zadanie 15 - regresja wielomianowa')
    print(table.round(4).to_string(index=False))
    print(f'Najlepszy R2 na tescie ma stopien: {best}. Prawdziwy sygnal ma stopien 2.')
    print('Stopien 1 ma zbyt malo elastyczny ksztalt (underfitting).')
    print('O overfittingu swiadczy duzy wzrost R2 train przy spadku R2 test. '
          'Przy tym losowaniu stopien 5 nie musi jeszcze bardzo przeuczac.')
    ax.set(title='Regresja liniowa vs wielomianowa', xlabel='x', ylabel='y')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig('zadanie_15_wykres.png', dpi=150)
    plt.close(fig)
    print('Wykres: zadanie_15_wykres.png')


if __name__ == '__main__':
    main()
