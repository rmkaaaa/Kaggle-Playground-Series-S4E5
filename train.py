from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, accuracy_score, confusion_matrix, mean_absolute_error
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import (HistGradientBoostingRegressor, HistGradientBoostingClassifier,
                              RandomForestClassifier, ExtraTreesClassifier)
out = Path('output')
out.mkdir(exist_ok=True)
# %% Read the three tables | Загрузка таблиц
train, test, sample = [pd.read_csv(f'data/{n}.csv') for n in ('train','test','sample_submission')]
print(train.shape, test.shape, sample.shape)
# %% Audit identifiers | Проверка идентификаторов
assert train.id.is_unique and test.id.is_unique
assert test.id.equals(sample.id)
print('Shared IDs', train.id.isin(test.id).sum())
# %% Count missing values | Подсчёт пропусков
for frame in (train,test):
    print(frame.isna().sum().loc[lambda s:s>0].to_dict())
# %% Isolate the target | Выделение цели
target = sample.columns[1]
X, y = train[test.columns[1:]], train[target]
assert set(train) == set(test) | {target}
assert not X.isna().any().any()
print(target, X.shape)
# %% Freeze the split | Фиксация выборок
def split(rows, seed):
    return train_test_split(rows, test_size=.2, random_state=seed, stratify=None)
dev, hold = split(train.index, 51)
fit, val = split(dev, 52)
print(len(fit), len(val), len(hold))
# %% Profile the training labels | Распределение цели
print(y.loc[fit].describe())
# %% Inspect feature ranges | Диапазоны признаков
print(X.loc[fit].agg(['min','max','nunique']).T)
# %% Check duplicate patterns | Повторы признаков
print('Repeated rows', X.loc[fit].duplicated().sum())
# %% Compare test means | Сдвиг средних
print((test[X.columns].mean()-X.loc[fit].mean()).abs().nlargest(5))
# %% Rank linear associations | Корреляции
print(X.loc[fit].corrwith(y.loc[fit]).sort_values())
# %% Inspect total risk | Сумма факторов
print(X.loc[fit].sum(axis=1).corr(y.loc[fit]))
# %% Track comparable scores | Журнал экспериментов
scores, preds, recipes = {}, {}, {}
def evaluate(rows,p):
    return float(r2_score(y.loc[rows], p))

def record(name,p):
    preds[name] = p
    scores[name] = evaluate(val,p)
    print(name, round(scores[name],7))
# %% Fit and predict on fixed rows | Общий цикл обучения
def raw(x):
    return x

def predict(recipe, rows, data):
    model, transform = recipe
    model.fit(transform(X.loc[rows]), y.loc[rows])
    return model.predict(transform(data))

def run(name, model, transform=raw):
    recipes[name] = model, transform
    record(name, predict(recipes[name], fit, X.loc[val]))
# %% Mean baseline | Среднее
run('mean', DummyRegressor())
# %% Ridge on raw inputs | Линейная регрессия
run('ridge', Ridge())
# %% Sum as one predictor | Единственный признак суммы
def total(x):
    return x.sum(axis=1).to_frame('total')
run('total', Ridge(), total)
# %% Split by total | Дерево по сумме
run('tree', DecisionTreeRegressor(max_depth=6, random_state=42), total)
# %% Estimate a nonlinear total effect | Нелинейная зависимость
def boost(leaves, steps, rate=.12):
    return HistGradientBoostingRegressor(max_leaf_nodes=leaves, max_iter=steps, learning_rate=rate,
        early_stopping=False, random_state=42)
run('curve', boost(7,60), total)
# %% Count extreme inputs | Число крайних значений
def tails(x):
    return total(x).assign(low=(x<=2).sum(axis=1), high=(x>=8).sum(axis=1))
run('tails', boost(12,65), tails)
# %% Include spread | Разброс факторов
def spread(x):
    return tails(x).assign(sd=x.std(axis=1), smallest=x.min(axis=1), largest=x.max(axis=1))
run('spread', boost(12,65), spread)
# %% Count each risk level | Частоты уровней риска
def hist(x):
    return total(x).assign(**{f'level_{i}':(x==i).sum(axis=1) for i in range(13)})
run('hist', boost(15,90), hist)
# %% Add tail above twelve | Значения выше двенадцати
def full(x):
    return hist(x).assign(upper=(x>=13).sum(axis=1), excess=(x-12).clip(lower=0).sum(axis=1))
run('tail13', boost(15,90), full)
# %% Sort the factors | Упорядоченные факторы
def ordered(x):
    a = np.sort(x.to_numpy(),axis=1)
    return pd.DataFrame(a,index=x.index).assign(total=a.sum(axis=1)).rename(columns=str)
run('sorted', boost(15,90), ordered)
# %% Fit level coefficients | Коэффициенты уровней
run('linear_hist', Ridge(), full)
# %% Regularize coefficients | Усиление регуляризации
run('strong', Ridge(alpha=500), full)
# %% Tune leaf count | Подбор числа листьев
run('wide', boost(31,90), full)
# %% Reduce learning rate | Снижение шага
run('slow', boost(31,150,.065), full)
# %% Combine counts and dispersion | Частоты и разброс
def combined(x):
    return full(x).assign(sd=x.std(axis=1), median=x.median(axis=1))
run('combined', boost(20,110), combined)
# %% Average probabilities or scores | Усреднение прогнозов
groups = {}
groups['mix0'] = ['slow', 'linear_hist']
record('mix0', np.mean([preds[n] for n in groups['mix0']],axis=0))
# %% Diversify the ensemble | Изменение состава ансамбля
groups['mix1'] = ['wide', 'combined', 'sorted']
record('mix1', np.mean([preds[n] for n in groups['mix1']],axis=0))
# %% Lock the winner | Выбор модели
best = max(scores,key=scores.get)
chosen = groups.get(best,[best])
print(best, chosen)
# %% Inspect validation errors | Ошибки валидации
def inspect(rows,p):
    print('MAE',mean_absolute_error(y.loc[rows],p))
    print(pd.Series(p-y.loc[rows]).groupby(pd.cut(y.loc[rows],5),observed=True).mean())
inspect(val,preds[best])
# %% Refit on development rows | Проверка на отложенной части
def refit(rows,data):
    return np.mean([predict(recipes[n],rows,data) for n in chosen],axis=0)

p = refit(dev,X.loc[hold])
scores['holdout'] = evaluate(hold,p)
print(scores['holdout'])
# %% Audit held-out errors | Анализ итоговых ошибок
inspect(hold,p)
# %% Retrain on all labels | Обучение на всех данных
submission = sample.copy()
p = refit(train.index,test[X.columns])
submission[target] = np.clip(p,0,1)
print(submission[target].describe())
# %% Save predictions and scores | Сохранение результатов
submission.to_csv(out/'submission.csv',index=False)
(out/'trials.json').write_text(json.dumps(scores,indent=2)+'\n')
print(submission.shape)
