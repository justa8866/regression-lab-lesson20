"""Lekcja 20, zadanie 10: VIF i usuwanie wspolliniowej cechy."""

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split


def calculate_vif(X):
    """Regresja kazdej cechy na pozostale; VIF = 1/(1-R2)."""
    rows = []
    for feature in X.columns:
        y_aux = X[feature]
        X_aux = X.drop(columns=feature)
        r2_aux = LinearRegression().fit(X_aux, y_aux).score(X_aux, y_aux)
        vif = 1 / (1 - r2_aux) if r2_aux < 1 else np.inf
        rows.append({'Cecha': feature, 'VIF': vif})
    return pd.DataFrame(rows).sort_values('VIF', ascending=False).reset_index(drop=True)


def main():
    data = fetch_california_housing()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    X_train, X_test, y_train, y_test = train_test_split(
        X, data.target, test_size=0.2, random_state=42
    )
    before = calculate_vif(X_train)
    drop_feature = before.loc[0, 'Cecha']
    X_train_reduced = X_train.drop(columns=drop_feature)
    X_test_reduced = X_test.drop(columns=drop_feature)
    after = calculate_vif(X_train_reduced)

    full_model = LinearRegression().fit(X_train, y_train)
    reduced_model = LinearRegression().fit(X_train_reduced, y_train)
    score_full = r2_score(y_test, full_model.predict(X_test))
    score_reduced = r2_score(y_test, reduced_model.predict(X_test_reduced))

    print('Zadanie 10 - wykrywanie multikolinearnosci')
    print('VIF przed usunieciem:\n', before.round(3).to_string(index=False))
    print('Cechy z VIF > 5:', ', '.join(before.loc[before['VIF'] > 5, 'Cecha']) or 'brak')
    print(f'Najwyzszy VIF: {drop_feature} - usuwamy te ceche.')
    print('VIF po usunieciu:\n', after.round(3).to_string(index=False))
    print(f'R2 modelu przed: {score_full:.5f}; R2 po: {score_reduced:.5f}; '
          f'roznica: {score_reduced - score_full:+.5f}')
    print('Spadek VIF oznacza mniejsza wspolliniowosc, ale nie musi poprawiac R2.')


if __name__ == '__main__':
    main()
