"""Lekcja 20, zadanie 8: prognozy California Housing dla 5 nowych obserwacji."""

import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


def main():
    data = fetch_california_housing()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    X_train, X_test, y_train, y_test = train_test_split(
        X, data.target, test_size=0.2, random_state=42
    )
    model = LinearRegression().fit(X_train, y_train)

    # Kolejnosc cech jest identyczna jak w oryginalnym zbiorze.
    observations = pd.DataFrame([
        [3.2, 25, 5.2, 1.1, 1250, 2.7, 34.05, -118.25],  # Los Angeles
        [7.1, 18, 6.4, 1.0, 900, 2.5, 37.77, -122.42],   # San Francisco
        [2.4, 40, 4.3, 1.2, 1800, 3.1, 36.74, -119.79],  # Fresno
        [5.0, 12, 5.8, 1.0, 1600, 2.8, 32.72, -117.16],  # San Diego
        [4.1, 30, 5.5, 1.1, 1100, 2.6, 38.58, -121.49],  # Sacramento
    ], columns=data.feature_names)
    results = observations.copy()
    results.insert(0, 'Region', ['Los Angeles', 'San Francisco', 'Fresno',
                                 'San Diego', 'Sacramento'])
    predictions = model.predict(observations)
    results['Prognoza_x100000_USD'] = predictions
    results['Prognoza_USD'] = predictions * 100000

    print('Zadanie 8 - prognozy dla 5 nowych obserwacji')
    print(results.round(2).to_string(index=False))
    print(f'R2 na zbiorze testowym: {model.score(X_test, y_test):.4f}')
    if (predictions < 0).any():
        print('UWAGA: wystapila ujemna predykcja, ktora nie ma sensu ekonomicznego.')
    if (predictions > 5.00001).any():
        print('UWAGA: predykcja przewyzsza zakres ocenzurowanego targetu (~500 000 USD).')
    print('Ocena: wartosci to szacunki dla cech dzielnic, nie ceny pojedynczych domow; '
          'model liniowy moze zawyzac lub zanizac ceny i nie uwzglednia pelnego kontekstu.')


if __name__ == '__main__':
    main()
