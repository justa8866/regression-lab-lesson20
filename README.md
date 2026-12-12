# Regression Lab — lekcja 20

20 zadań z regresji w Pythonie: od metody najmniejszych kwadratów po pełny projekt analizy zbioru California Housing.

## Uruchomienie

Utwórz środowisko wirtualne i zainstaluj zależności (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Każde zadanie można uruchomić osobno:

```powershell
python zadanie_01.py
python zadanie_20.py
```

Przy pierwszym uruchomieniu zadań korzystających z California Housing potrzebne jest połączenie z internetem do pobrania danych. Skrypty wypisują wyniki w terminalu, a zadania z wizualizacjami zapisują wykresy PNG w bieżącym katalogu.

## Zadania

| Plik | Temat |
| --- | --- |
| [zadanie_01.py](zadanie_01.py) | Regresja liniowa OLS od podstaw |
| [zadanie_02.py](zadanie_02.py) | Interpretacja współczynników regresji |
| [zadanie_03.py](zadanie_03.py) | Metryki MSE, RMSE, MAE i R² na zbiorach train/test |
| [zadanie_04.py](zadanie_04.py) | Porównanie DummyRegressor i LinearRegression |
| [zadanie_05.py](zadanie_05.py) | Analiza reszt i wykres Q-Q |
| [zadanie_06.py](zadanie_06.py) | Walidacja krzyżowa: 5 i 10 foldów |
| [zadanie_07.py](zadanie_07.py) | Ranking cech według standaryzowanych współczynników |
| [zadanie_08.py](zadanie_08.py) | Prognozy California Housing dla nowych obserwacji |
| [zadanie_09.py](zadanie_09.py) | Analityczne OLS i iteracyjny SGDRegressor |
| [zadanie_10.py](zadanie_10.py) | VIF i współliniowość cech |
| [zadanie_11.py](zadanie_11.py) | Krzywe uczenia i diagnoza dopasowania |
| [zadanie_12.py](zadanie_12.py) | Przedziały predykcji i ich pokrycie |
| [zadanie_13.py](zadanie_13.py) | Inżynieria cech i porównanie R² |
| [zadanie_14.py](zadanie_14.py) | Odporność na obserwacje odstające: OLS i HuberRegressor |
| [zadanie_15.py](zadanie_15.py) | Regresja liniowa i wielomiany stopnia 2, 3 i 5 |
| [zadanie_16.py](zadanie_16.py) | OLS w NumPy i stabilność numeryczna |
| [zadanie_17.py](zadanie_17.py) | Test Breuscha-Pagana i transformacja zmiennej docelowej |
| [zadanie_18.py](zadanie_18.py) | Selekcja cech metodą forward selection z walidacją krzyżową |
| [zadanie_19.py](zadanie_19.py) | Niedopasowanie i przeuczenie w regresji wielomianowej |
| [zadanie_20.py](zadanie_20.py) | Pełny projekt California Housing: EDA, cechy, modele i diagnostyka |

## Biblioteki

NumPy, pandas, Matplotlib, seaborn, SciPy i scikit-learn.
