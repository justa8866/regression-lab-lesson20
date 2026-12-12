"""Lekcja 20, zadanie 20: pelny projekt regresji California Housing.

Sekcje oznaczone # %% sa rozpoznawane przez VS Code jako komorki notebooka.
Uruchom: python zadanie_20.py
Wymaga: numpy, pandas, matplotlib, seaborn, scikit-learn.
Oczekiwany wynik: R2 test > 0.60, jesli engineering jest pomocny.
"""

from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def create_features(frame):
    """Deterministyczne feature engineering bez uzycia targetu."""
    X = frame.copy()
    # Minimum dwie cechy wymagane w poleceniu.
    X['RoomsPerHousehold'] = X['AveRooms'] / X['AveOccup'].clip(lower=0.1)
    X['BedroomsPerRoom'] = X['AveBedrms'] / X['AveRooms'].clip(lower=0.1)
    # Dodatkowe nieliniowe zaleznosci (potencjalna poprawa >0.60 R2).
    X['MedIncSquared'] = X['MedInc'] ** 2
    X['MedInc_x_AveRooms'] = X['MedInc'] * X['AveRooms'].clip(upper=15)
    X['logPopulation'] = np.log1p(X['Population'].clip(lower=0))
    X['logAveOccup'] = np.log1p(X['AveOccup'].clip(lower=0))
    latitude = X['Latitude']
    longitude = X['Longitude']
    X['LatitudeSquared'] = latitude**2
    X['LongitudeSquared'] = longitude**2
    X['LatitudeLongitude'] = latitude * longitude
    for name, lat_center, lon_center in [
        ('LosAngeles', 34.05, -118.25),
        ('SanFrancisco', 37.77, -122.42),
        ('SanDiego', 32.72, -117.16),
        ('Sacramento', 38.58, -121.49),
        ('Fresno', 36.74, -119.79),
        ('SanJose', 37.33, -121.89),
    ]:
        dist2 = (latitude - lat_center)**2 + (longitude - lon_center)**2
        X[f'GeoProximity_{name}'] = np.exp(-dist2 / (2 * 0.65**2))
    return X


def calculate_vif(features):
    """Manualny VIF (regresja kazdej cechy na pozostale)."""
    scaled = StandardScaler().fit_transform(features)
    rows = []
    for idx, name in enumerate(features.columns):
        chosen = [i for i in range(scaled.shape[1]) if i != idx]
        score = LinearRegression().fit(scaled[:, chosen], scaled[:, idx]).score(
            scaled[:, chosen], scaled[:, idx]
        )
        vif = 1 / max(1e-12, 1 - score)
        rows.append({'Cecha': name, 'VIF': vif})
    return pd.DataFrame(rows).sort_values('VIF', ascending=False)


def make_figure_eda(X, y):
    """EDA: histogramy, boxploty, mapa korelacji, outliery targetu."""
    print('\n=== 1. EDA ===')
    print(f'Liczba rekordow: {len(X)}, liczba cech: {X.shape[1]}')
    print('Braki danych:')
    print(X.isna().sum().to_string())
    print('Statystyki opisowe:')
    print(X.describe().round(2).to_string())
    q1, q3 = np.quantile(y, [0.25, 0.75])
    iqr = q3 - q1
    outside = (y < q1 - 1.5 * iqr) | (y > q3 + 1.5 * iqr)
    at_ceiling = np.sum(y >= 5.0)
    print(f'Outliery targetu wg 1.5*IQR: {outside.sum()} '
          f'({100 * outside.mean():.2f}%).')
    print(f'Wartosci targetu przy limicie ok. 500 tys. USD: {at_ceiling}.')
    print('California Housing przedstawia mediany wartosci w dzielnicach; '
          'target jest ograniczony od gory w zrodle danych.')

    X.hist(bins=30, figsize=(15, 9), edgecolor='white')
    plt.suptitle('EDA: histogramy oryginalnych cech')
    plt.tight_layout()
    plt.savefig('zadanie_20_eda_histogramy.png', dpi=130)
    plt.close('all')

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, col in zip(axes.flat, X.columns):
        sns.boxplot(y=X[col], ax=ax, showfliers=False, color='lightblue')
        ax.set_title(col)
        ax.set_ylabel('')
    fig.suptitle('EDA: boxploty (bez widocznych fliers dla czytelnosci)')
    fig.tight_layout()
    fig.savefig('zadanie_20_eda_boxploty.png', dpi=130)
    plt.close(fig)

    corr_data = X.assign(MedHouseVal=y).corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_data, annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax)
    ax.set_title('EDA: macierz korelacji cech i targetu')
    fig.tight_layout()
    fig.savefig('zadanie_20_eda_korelacje.png', dpi=150)
    plt.close(fig)


def main():
    # %% 1. EDA
    raw = fetch_california_housing()
    X = pd.DataFrame(raw.data, columns=raw.feature_names)
    y = pd.Series(raw.target, name='MedHouseVal')
    make_figure_eda(X, y)

    # %% 2. Preprocessing i feature engineering
    print('\n=== 2. PODZIAL DANYCH I FEATURE ENGINEERING ===')
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    train_fe, test_fe = create_features(X_train), create_features(X_test)
    added_features = [name for name in train_fe.columns if name not in X.columns]
    print(f'Podzial: train={len(X_train)}, test={len(X_test)}')
    print(f'Nowe cechy ({len(added_features)}):', ', '.join(added_features))
    print('Standaryzacja jest wewnatrz Pipeline, aby CV nie przeciekal informacjami.')

    # %% 3. Modelowanie i walidacja krzyzowa
    print('\n=== 3. MODELOWANIE I 5-FOLD CROSS-VALIDATION ===')
    models = {
        'Baseline': DummyRegressor(strategy='mean'),
        'OLS': Pipeline([
            ('scaler', StandardScaler()),
            ('model', LinearRegression()),
        ]),
        'SGD': Pipeline([
            ('scaler', StandardScaler()),
            ('model', SGDRegressor(penalty=None, random_state=42,
                                   max_iter=4000, tol=1e-5,
                                   eta0=0.005, average=True)),
        ]),
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    for name, model in models.items():
        scores = cross_val_score(model, train_fe, y_train,
                                 cv=cv, scoring='r2', n_jobs=1)
        model.fit(train_fe, y_train)
        y_pred = model.predict(test_fe)
        mse = mean_squared_error(y_test, y_pred)
        rows.append({
            'Model': name, 'CV_R2_mean': scores.mean(), 'CV_R2_std': scores.std(),
            'Test_R2': r2_score(y_test, y_pred), 'Test_RMSE': np.sqrt(mse),
            'Test_MAE': mean_absolute_error(y_test, y_pred),
        })
    results = pd.DataFrame(rows).sort_values('CV_R2_mean', ascending=False)
    print(results.round(4).to_string(index=False))
    best_name = results.iloc[0]['Model']  # wybieramy TYLKO na podstawie CV
    best = models[best_name]
    pred = best.predict(test_fe)
    r2_test = r2_score(y_test, pred)
    print(f'Wybrany model: {best_name}; R2 test = {r2_test:.4f}')
    print('Cel R2 > 0.60:', 'SPELNIONY' if r2_test > 0.60 else 'NIESPELNIONY')

    # %% 4. Diagnostyka: reszty, Q-Q, VIF
    print('\n=== 4. DIAGNOSTYKA ===')
    errors = y_test.to_numpy() - pred
    print(f'Srednia reszt: {errors.mean():.5f}, odchylenie std: {errors.std():.5f}')
    sorted_errors = np.sort(errors)
    standardized = (sorted_errors - sorted_errors.mean()) / sorted_errors.std()
    normal = NormalDist()
    normal_quantiles = np.array([
        normal.inv_cdf((i + 0.5) / len(errors)) for i in range(len(errors))
    ])
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    axes[0].hist(errors, bins=40, edgecolor='white')
    axes[0].set(title='Histogram reszt', xlabel='y - predykcja')
    axes[1].scatter(pred, errors, s=9, alpha=0.25)
    axes[1].axhline(0, color='red', linestyle='--')
    axes[1].set(title='Reszty vs predykcje', xlabel='Predykcje', ylabel='Reszty')
    axes[2].scatter(normal_quantiles, standardized, s=9, alpha=0.25)
    range_q = [normal_quantiles.min(), normal_quantiles.max()]
    axes[2].plot(range_q, range_q, linestyle='--', color='red')
    axes[2].set(title='Q-Q plot', xlabel='Kwantyl teoretyczny', ylabel='Reszty std')
    fig.tight_layout()
    fig.savefig('zadanie_20_diagnostyka.png', dpi=150)
    plt.close(fig)

    vif_table = calculate_vif(train_fe)
    print('\nVIF dla wszystkich cech (na train):')
    print(vif_table.round(3).to_string(index=False))
    print('Cechy VIF > 5:', ', '.join(vif_table.loc[vif_table['VIF'] > 5, 'Cecha']) or 'brak')
    print('Duzy VIF utrudnia interpretacje pojedynczych wspolczynnikow.')

    # %% 5. Wnioski biznesowe i interpretacja wspolczynnikow
    print('\n=== 5. WNIOSKI BIZNESOWE ===')
    print(f'Najlepszy model wg sredniego R2 z CV: {best_name}.')
    print(f'Wynik testowy R2: {r2_test:.4f}; '
          f'RMSE: {np.sqrt(mean_squared_error(y_test, pred)) * 100000:,.0f} USD.')
    if best_name == 'Baseline':
        print('Baseline wygral CV - nie ma sensownych wspolczynnikow do interpretacji.')
    else:
        coefficients = best.named_steps['model'].coef_
        ranking = pd.DataFrame({'Cecha': train_fe.columns, 'Wspolczynnik_std': coefficients})
        ranking['Abs_wspolczynnika'] = ranking['Wspolczynnik_std'].abs()
        ranking = ranking.sort_values('Abs_wspolczynnika', ascending=False)
        print('Ranking wspolczynnikow (wszystkie cechy standaryzowane):')
        print(ranking.round(4).to_string(index=False))
        print('Top 3 cechy:', ', '.join(ranking.head(3)['Cecha']))
        for _, row in ranking.head(3).iterrows():
            direction = 'zwieksza' if row['Wspolczynnik_std'] >= 0 else 'zmniejsza'
            print(f'- {row["Cecha"]}: wzrost o 1 odchylenie standardowe '
                  f'{direction} prognoze o ok. {abs(row["Wspolczynnik_std"]):.3f} '
                  'jednostki targetu (ceteris paribus).')
        print('Uwaga: korelacje i multikolinearnosc oznaczaja, ze ranking '
              'nie jest dowodem zwiazku przyczynowego.')
    print('Zastosowanie: analiza cen medianowych domow na poziomie dzielnic, '
          'a nie precyzyjna wycena pojedynczej nieruchomosci.')
    print('Wykresy zapisane jako zadanie_20_eda_*.png i zadanie_20_diagnostyka.png.')


if __name__ == '__main__':
    main()
