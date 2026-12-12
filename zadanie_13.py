"""Lekcja 20, zadanie 13: feature engineering i porownanie R2."""

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split


def engineering(X):
    """Nowe cechy tylko na podstawie X (bez uzycia targetu i data leakage)."""
    X = X.copy()
    # Interakcje i nieliniowe transformacje.
    X['MedInc_x_AveRooms'] = X['MedInc'] * X['AveRooms'].clip(upper=15)
    X['MedInc_squared'] = X['MedInc'] ** 2
    X['log_Population'] = np.log1p(X['Population'].clip(lower=0))
    X['log_AveOccup'] = np.log1p(X['AveOccup'].clip(lower=0))
    X['sqrt_AveRooms'] = np.sqrt(X['AveRooms'].clip(lower=0))
    # Bins dla dochodu: stale granice, niezalezne od podzialu train/test.
    for low, high in zip((0, 2, 4, 6, 8), (2, 4, 6, 8, np.inf)):
        X[f'MedInc_bin_{low}_{high}'] = ((X['MedInc'] >= low) & (X['MedInc'] < high)).astype(int)
    # Nieliniowa geografia: odleglosc od znanych osrodkow Kalifornii.
    lat, lon = X['Latitude'], X['Longitude']
    X['Latitude_squared'] = lat**2
    X['Longitude_squared'] = lon**2
    X['Latitude_x_Longitude'] = lat * lon
    for name, central_lat, central_lon in [
        ('LA', 34.05, -118.25), ('SF', 37.77, -122.42),
        ('SD', 32.72, -117.16), ('SAC', 38.58, -121.49),
        ('FRESNO', 36.74, -119.79), ('SJ', 37.33, -121.89),
    ]:
        distance2 = (lat - central_lat)**2 + (lon - central_lon)**2
        X[f'proximity_{name}'] = np.exp(-distance2 / (2 * 0.65**2))
    return X


def main():
    data = fetch_california_housing()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    base = LinearRegression().fit(X_train, y_train)
    base_r2 = r2_score(y_test, base.predict(X_test))

    full_train, full_test = engineering(X_train), engineering(X_test)
    full_model = LinearRegression().fit(full_train, y_train)
    engineered_r2 = r2_score(y_test, full_model.predict(full_test))
    delta_abs = engineered_r2 - base_r2
    delta_relative = 100 * delta_abs / abs(base_r2)
    new_features = [name for name in full_train.columns if name not in X.columns]

    # Grupowa analiza: ktore RODZAJE nowych cech najbardziej pomagaja?
    groups = {
        'interakcje': ['MedInc_x_AveRooms', 'MedInc_squared'],
        'transformacje': ['log_Population', 'log_AveOccup', 'sqrt_AveRooms'],
        'bins': [name for name in new_features if name.startswith('MedInc_bin_')],
        'geografia': [name for name in new_features if name.startswith('proximity_') or
                      name in ('Latitude_squared', 'Longitude_squared', 'Latitude_x_Longitude')],
    }
    gains = []
    for group, cols in groups.items():
        chosen = list(X.columns) + cols
        model = LinearRegression().fit(full_train[chosen], y_train)
        score = r2_score(y_test, model.predict(full_test[chosen]))
        gains.append({'Grupa nowych cech': group, 'R2_test': score,
                      'Przyrost_R2': score - base_r2})

    print('Zadanie 13 - feature engineering')
    print('Nowe cechy:', ', '.join(new_features))
    print(f'R2 bazowe: {base_r2:.4f}; R2 po zmianach: {engineered_r2:.4f}')
    print(f'Poprawa: {delta_abs:+.4f} punktu R2; wzglednie {delta_relative:+.2f}%')
    print(pd.DataFrame(gains).sort_values('Przyrost_R2', ascending=False)
          .round(4).to_string(index=False))
    print('Cel poprawy o co najmniej 5%:',
          'OSIAGNIETY' if delta_relative >= 5 else 'NIE OSIAGNIETY na tym podziale')
    print('Interpretacja grupowa jest przyblizona: interakcje miedzy grupami '
          'powoduja, ze ich przyrostow nie mozna sumowac.')


if __name__ == '__main__':
    main()
