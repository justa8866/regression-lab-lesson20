"""Lekcja 20, zadanie 11: krzywe uczenia i diagnoza dopasowania."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, learning_curve


def main():
    X, y = fetch_california_housing(return_X_y=True)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    sizes, train_scores, val_scores = learning_curve(
        LinearRegression(), X, y, cv=cv, scoring='r2',
        train_sizes=np.linspace(0.1, 1.0, 9), n_jobs=1
    )
    train_mean, val_mean = train_scores.mean(axis=1), val_scores.mean(axis=1)
    train_std, val_std = train_scores.std(axis=1), val_scores.std(axis=1)
    train_final, val_final = train_mean[-1], val_mean[-1]
    gap = train_final - val_final

    print('Zadanie 11 - learning curves')
    print(f'Najwiekszy rozmiar: {sizes[-1]} probek')
    print(f'R2 train: {train_final:.4f}; R2 CV: {val_final:.4f}; roznica: {gap:.4f}')
    if gap > 0.10:
        diagnosis = 'Mozliwy overfitting (duza luka train-CV).'
        remedy = 'Ogranicz zlozonosc cech, wybierz cechy lub zastosuj regularyzacje.'
    elif train_final < 0.70 and val_final < 0.70:
        diagnosis = 'Prawdopodobny underfitting / duzy bias modelu liniowego.'
        remedy = 'Sprobuj cech nieliniowych, interakcji lub bogatszego modelu.'
    else:
        diagnosis = 'Brak oczywistego overfittingu; dopasowanie wzglednie stabilne.'
        remedy = 'Sprawdz diagnostyke reszt i wyniki na oddzielnym tescie.'
    print('Diagnoza:', diagnosis)
    print('Rekomendacja:', remedy)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(sizes, train_mean, 'o-', label='Train R2')
    ax.plot(sizes, val_mean, 'o-', label='Validation R2')
    ax.fill_between(sizes, train_mean - train_std, train_mean + train_std, alpha=0.15)
    ax.fill_between(sizes, val_mean - val_std, val_mean + val_std, alpha=0.15)
    ax.set(title='Krzywe uczenia: LinearRegression',
           xlabel='Liczba przykladow treningowych', ylabel='R2')
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig('zadanie_11_wykres.png', dpi=150)
    plt.close(fig)
    print('Wykres: zadanie_11_wykres.png')


if __name__ == '__main__':
    main()
