"""Lekcja 20, zadanie 14: LinearRegression vs HuberRegressor z outlierami."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import HuberRegressor, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def contaminate(values, rng, fraction=0.05):
    values = np.asarray(values).copy()
    indices = rng.choice(len(values), size=round(len(values) * fraction), replace=False)
    values[indices] += rng.uniform(10, 20, size=len(indices))
    return values, indices


def main():
    data = fetch_california_housing()
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    rng = np.random.default_rng(42)
    y_train_bad, outlier_train_idx = contaminate(y_train, rng)
    y_test_bad, _ = contaminate(y_test, rng)

    models = {
        'OLS': LinearRegression(),
        'Huber': Pipeline([
            ('scaler', StandardScaler()),
            ('huber', HuberRegressor(epsilon=1.35, max_iter=1500)),
        ]),
    }
    results = []
    predictions = {}
    for name, model in models.items():
        model.fit(X_train, y_train_bad)
        pred = model.predict(X_test)
        predictions[name] = pred
        for label, y_reference in [('czysty test', y_test), ('test z outlierami', y_test_bad)]:
            results.append({
                'Model': name, 'Dane': label,
                'R2': r2_score(y_reference, pred),
                'MSE': mean_squared_error(y_reference, pred),
                'MAE': mean_absolute_error(y_reference, pred),
            })

    table = pd.DataFrame(results)
    print('Zadanie 14 - odpornosc na outliery')
    print(f'Wprowadzono {len(outlier_train_idx)} outlierow do y_train '
          f'({100 * len(outlier_train_idx) / len(y_train):.1f}%).')
    print(table.round(4).to_string(index=False))
    clean_rows = table[table['Dane'] == 'czysty test']
    best = clean_rows.loc[clean_rows['MAE'].idxmin(), 'Model']
    print(f'Wedlug MAE na CZYSTYM tescie lepszy: {best}.')
    print('Na skazonym tescie zadna regresja nie musi dobrze przewidywac '
          'losowo wprowadzonych ekstremow.')

    # Wykres 1: przekroj wielowymiarowego modelu przy medianach innych cech.
    medians = np.median(X_train, axis=0)
    grid = np.linspace(*np.quantile(X_train[:, 0], [0.01, 0.99]), 150)
    slice_X = np.tile(medians, (len(grid), 1))
    slice_X[:, 0] = grid
    sample_idx = rng.choice(len(y_train_bad), min(1800, len(y_train_bad)), replace=False)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].scatter(X_train[sample_idx, 0], y_train_bad[sample_idx],
                    alpha=0.2, s=8, label='Dane z outlierami')
    for name, model in models.items():
        axes[0].plot(grid, model.predict(slice_X), linewidth=2, label=name)
    axes[0].set(title='MedInc vs sprzedaz: przekroj modeli',
                xlabel='MedInc', ylabel='Target [100 tys. USD]')
    axes[0].legend()
    for name, pred in predictions.items():
        axes[1].hist(y_test - pred, bins=40, alpha=0.5, label=name)
        axes[2].hist(y_test_bad - pred, bins=40, alpha=0.5, label=name)
    axes[1].set(title='Reszty na czystym tescie', xlabel='Reszta')
    axes[2].set(title='Reszty na skazonym tescie', xlabel='Reszta')
    axes[1].legend()
    axes[2].legend()
    fig.tight_layout()
    fig.savefig('zadanie_14_wykres.png', dpi=150)
    plt.close(fig)
    print('Wykres: zadanie_14_wykres.png')


if __name__ == '__main__':
    main()
