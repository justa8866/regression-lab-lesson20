"""Lekcja 20, zadanie 18: forward stepwise selection z 5-fold CV."""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score, train_test_split


def main():
    data = fetch_california_housing()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    X_train, X_test, y_train, y_test = train_test_split(
        X, data.target, test_size=0.2, random_state=42
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    # Bazowy model bez cech: przewidywanie sredniej.
    baseline = cross_val_score(DummyRegressor(strategy='mean'),
                               X_train.iloc[:, :1], y_train, cv=cv, scoring='r2').mean()
    current_features = []
    remaining_features = list(X.columns)
    current_cv = baseline
    history = [{'Liczba_cech': 0, 'Wybrana_cecha': '(baseline)',
                'CV_R2': baseline, 'Przyrost_R2': 0.0}]
    min_gain = 0.001  # Minimalna istotna praktycznie poprawa sredniego R2.

    print('Zadanie 18 - forward stepwise selection')
    while remaining_features:
        candidates = []
        for candidate in remaining_features:
            trial = current_features + [candidate]
            score = cross_val_score(
                LinearRegression(), X_train[trial], y_train, scoring='r2', cv=cv
            ).mean()
            candidates.append((score, candidate))
        best_score, best_feature = max(candidates)
        gain = best_score - current_cv
        if gain < min_gain:
            print(f'STOP: najlepsza dodatkowa cecha {best_feature} '
                  f'poprawilaby CV R2 tylko o {gain:.6f} (< {min_gain}).')
            break
        current_features.append(best_feature)
        remaining_features.remove(best_feature)
        history.append({'Liczba_cech': len(current_features),
                        'Wybrana_cecha': best_feature, 'CV_R2': best_score,
                        'Przyrost_R2': gain})
        current_cv = best_score
        print(f'{len(current_features)}: {best_feature}; '
              f'CV R2={best_score:.5f}; przyrost={gain:+.5f}')

    if not current_features:
        print('Zaden model nie przewyzszyl baseline o minimalny przyrost.')
        return
    selected_model = LinearRegression().fit(X_train[current_features], y_train)
    all_features_model = LinearRegression().fit(X_train, y_train)
    print('\nHistoria:\n', pd.DataFrame(history).round(5).to_string(index=False))
    print('Wybrane cechy:', current_features)
    print('Najlepszy wariant wg CV:', len(current_features), 'cech.')
    print(f'R2 test (selekcja): {selected_model.score(X_test[current_features], y_test):.5f}')
    print(f'R2 test (pelne 8 cech): {all_features_model.score(X_test, y_test):.5f}')
    print('Selekcja korzysta tylko z train/CV; test nie sluzyl do wyboru cech.')

    history_df = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(history_df['Liczba_cech'], history_df['CV_R2'], 'o-')
    ax.set(title='Forward selection: R2 CV vs liczba cech',
           xlabel='Liczba wybranych cech', ylabel='Srednie R2 CV')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig('zadanie_18_wykres.png', dpi=150)
    plt.close(fig)
    print('Wykres: zadanie_18_wykres.png')


if __name__ == '__main__':
    main()
