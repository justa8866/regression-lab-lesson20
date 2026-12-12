"""Lekcja 20, zadanie 7: ranking cech wg standaryzowanych wspolczynnikow."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def main():
    data = fetch_california_housing()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    X_train, X_test, y_train, y_test = train_test_split(
        X, data.target, test_size=0.2, random_state=42
    )
    scaler = StandardScaler().fit(X_train)
    model = LinearRegression().fit(scaler.transform(X_train), y_train)
    ranking = pd.DataFrame({'Cecha': X.columns, 'Wspolczynnik': model.coef_})
    ranking['Waznosc_abs'] = ranking['Wspolczynnik'].abs()
    ranking = ranking.sort_values('Waznosc_abs', ascending=False)
    print('Zadanie 7 - ranking cech wg bezwzglednych wartosci wspolczynnikow')
    print(ranking.round(4).to_string(index=False))
    print('Trzy najwazniejsze cechy:', ', '.join(ranking['Cecha'].head(3)))
    print(f'R2 test: {model.score(scaler.transform(X_test), y_test):.4f}')
    print('Uwaga: to wielkosc wspolczynnikow, a nie przyczynowe znaczenie cech.')

    ascending = ranking.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(ascending['Cecha'], ascending['Wspolczynnik'])
    ax.axvline(0, color='black', linewidth=1)
    ax.set(title='Standaryzowane wspolczynniki', xlabel='Wspolczynnik regresji')
    fig.tight_layout()
    fig.savefig('zadanie_07_wykres.png', dpi=150)
    plt.close(fig)
    print('Wykres: zadanie_07_wykres.png')


if __name__ == '__main__':
    main()
