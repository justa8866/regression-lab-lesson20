"""Lekcja 20, zadanie 17: manualny test Breuscha-Pagana bez statsmodels."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split


def main():
    data = fetch_california_housing()
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression().fit(X_train, y_train)
    pred_train = model.predict(X_train)
    pred_test = model.predict(X_test)
    residuals = y_train - pred_train
    squared_residuals = residuals**2

    # Wersja LM testu BP: e^2 regresujemy na cechy, a LM = n * R2_aux.
    # Wnioskowanie za pomoca rozkladu chi-kwadrat z p stopniami swobody.
    auxiliary = LinearRegression().fit(X_train, squared_residuals)
    r2_aux = auxiliary.score(X_train, squared_residuals)
    n, k = X_train.shape
    bp_stat = n * r2_aux
    bp_pvalue = chi2.sf(bp_stat, df=k)

    correlations = [np.corrcoef(np.abs(residuals), X_train[:, col])[0, 1]
                    for col in range(k)]
    rank = pd.DataFrame({'Cecha': data.feature_names, 'Corr_|e|': correlations})
    rank['Abs_korelacji'] = rank['Corr_|e|'].abs()
    rank = rank.sort_values('Abs_korelacji', ascending=False)

    # R2 na oryginalnej skali y porownuje przewidywania obu wersji.
    log_model = LinearRegression().fit(X_train, np.log1p(y_train))
    back_transformed = np.expm1(log_model.predict(X_test))
    r2_orig = r2_score(y_test, pred_test)
    r2_log = r2_score(y_test, back_transformed)

    print('Zadanie 17 - heteroskedastycznosc: test BP')
    print(f'R2 pomocnicze dla e^2: {r2_aux:.6f}')
    print(f'Statystyka LM = n * R2: {bp_stat:.4f}, df={k}, p-value={bp_pvalue:.8g}')
    print('Wniosek:', 'odrzucamy stala wariancje reszt.' if bp_pvalue < 0.05
          else 'brak podstaw do odrzucenia stalej wariancji reszt.')
    print('\nRanking korelacji Pearsona |e| z cechami:')
    print(rank.round(4).to_string(index=False))
    print(f'R2 test na skali oryginalnej, model zwykly: {r2_orig:.5f}')
    print(f'R2 test na skali oryginalnej, log1p(y) i expm1: {r2_log:.5f}')
    print('Transformacja log nie musi poprawic R2; warto rowniez porownac '
          'wzgledne bledy i wykresy reszt.')

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(pred_train, np.abs(residuals), s=10, alpha=0.2)
    axes[0].set(title='Czy rozrzut |reszt| tworzy lejek?',
                xlabel='Predykcje', ylabel='Wartosc bezwzgledna reszt')
    axes[1].scatter(y_test, pred_test, s=8, alpha=0.25, label='Model zwykly')
    axes[1].scatter(y_test, back_transformed, s=8, alpha=0.25, label='log1p(y)')
    v = [y_test.min(), y_test.max()]
    axes[1].plot(v, v, '--', color='black', linewidth=1)
    axes[1].set(title='Wplyw transformacji targetu',
                xlabel='Rzeczywista cena', ylabel='Przewidziana cena')
    axes[1].legend()
    fig.tight_layout()
    fig.savefig('zadanie_17_wykres.png', dpi=150)
    plt.close(fig)
    print('Wykres: zadanie_17_wykres.png')


if __name__ == '__main__':
    main()
