"""Lekcja 20, zadanie 2: interpretacja wspolczynnikow regresji."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def main():
    rng = np.random.default_rng(42)
    n = 500
    df = pd.DataFrame({
        'cena': rng.uniform(50, 200, n),
        'reklama': rng.uniform(100, 5000, n),
        'sezon': rng.integers(1, 5, n),
    })
    df['sprzedaz'] = (
        -2 * df['cena'] + 0.5 * df['reklama'] +
        100 * df['sezon'] + 5000 + rng.normal(0, 100, n)
    )

    X, y = df.drop(columns='sprzedaz'), df['sprzedaz']
    model = LinearRegression().fit(X, y)
    print('Zadanie 2 - interpretacja wspolczynnikow')
    print(f'Wyraz wolny: {model.intercept_:.2f}')
    print('Przy pozostalych cechach bez zmian:')
    for feature, coefficient in zip(X.columns, model.coef_):
        direction = 'wzrost' if coefficient >= 0 else 'spadek'
        print(f'- {feature}: wzrost o 1 jednostke powoduje {direction} przewidywanej '
              f'sprzedazy o {abs(coefficient):.2f} jednostek.')
    advertising_index = X.columns.get_loc('reklama')
    increase = 1000 * model.coef_[advertising_index]
    print(f'Zwiekszenie budzetu reklamowego o 1000: zmiana sprzedazy o {increase:.2f}.')
    print('Oczekiwane: okolo +500 jednostek sprzedazy.')
    print(f'R2 na danych treningowych: {model.score(X, y):.4f}')


if __name__ == '__main__':
    main()
