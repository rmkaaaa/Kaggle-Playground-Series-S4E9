from pathlib import Path
import json
import numpy as np
import pandas as pd
out = Path('output')
out.mkdir(exist_ok=True)
scores = {}
def log(name, value):
    scores[name] = float(value)
    print(name,round(value,7))
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.dummy import DummyRegressor
target, key = 'price', 'id'
# %% Load labeled and unseen rows | Размеры таблиц
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')
print(train.shape,test.shape)
# %% Check identifiers | Проверка ключей
assert train[key].is_unique and test[key].is_unique
print('Shared keys',train[key].isin(test[key]).sum())
# %% Check template order | Порядок строк шаблона
submission = pd.read_csv('data/sample_submission.csv')
assert submission.columns[1]==target and len(submission)==len(test)
assert test.id.equals(submission.id)
# %% Define the response | Целевая переменная
assert train[target].notna().all()
y = train[target].astype(float)
print(y.dtype)
# %% Fix the sampling scheme | Схема разбиения
def split(rows,seed):
    return train_test_split(rows,test_size=.2,random_state=seed,stratify=None)
# %% Reserve the holdout | Отложенная выборка
dev,hold = split(train.index,91)
fit,val = split(dev,92)
assert not set(dev)&set(hold)
print(len(fit),len(val),len(hold))
# %% Inspect training targets | Распределение цели
print(y.loc[fit].quantile([0,.5,.9,.99,.999,1]))
# %% Profile missing values | Пропуски
print(train.loc[fit].isna().mean().nlargest(8))
# %% Remove identifiers and labels | Исключение ключей и цели
raw = pd.concat([train,test],ignore_index=True).drop(columns=[key,target])
future = raw.index[len(train):]
x = raw.copy()
print(x.shape)
# %% Derive age | Новый признак — возраст
x['age'] = 2024-x.model_year
print('Missing',x.loc[fit,'age'].isna().sum())
# %% Derive annual_miles | Новый признак — пробег за год
x['annual_miles'] = x.milage/(x.age.clip(lower=0)+1)
print('Missing',x.loc[fit,'annual_miles'].isna().sum())
# %% Derive power | Новый признак — мощность
x['power'] = pd.to_numeric(x.engine.str.extract(r'([\d.]+)HP',expand=False),errors='coerce')
print('Missing',x.loc[fit,'power'].isna().sum())
# %% Derive liters | Новый признак — объём
x['liters'] = pd.to_numeric(x.engine.str.extract(r'([\d.]+)L',expand=False),errors='coerce')
print('Missing',x.loc[fit,'liters'].isna().sum())
# %% Derive cylinders | Новый признак — цилиндры
x['cylinders'] = pd.to_numeric(x.engine.str.extract(r'(\d+) Cylinder',expand=False),errors='coerce')
print('Missing',x.loc[fit,'cylinders'].isna().sum())
# %% Derive specific_power | Новый признак — удельная мощность
x['specific_power'] = x.power/x.liters.clip(lower=.1)
print('Missing',x.loc[fit,'specific_power'].isna().sum())
# %% Derive automatic | Новый признак — автоматическая коробка
x['automatic'] = x.transmission.str.contains('A/T|Automatic|CVT',case=False,na=False).astype(int)
print('Missing',x.loc[fit,'automatic'].isna().sum())
# %% Derive gears | Новый признак — передачи
x['gears'] = pd.to_numeric(x.transmission.str.extract(r'(\d+)-Speed',expand=False),errors='coerce')
print('Missing',x.loc[fit,'gears'].isna().sum())
# %% Derive electric | Новый признак — электропривод
x['electric'] = x.engine.str.contains('electric',case=False,na=False).astype(int)
print('Missing',x.loc[fit,'electric'].isna().sum())
# %% Derive family | Новый признак — семейство модели
x['family'] = x.model.str.split().str[0]
print('Missing',x.loc[fit,'family'].isna().sum())
# %% Derive title_missing | Новый признак — пропуски документов
x['title_missing'] = x.clean_title.isna().astype(int)
print('Missing',x.loc[fit,'title_missing'].isna().sum())
# %% Derive brand_model | Новый признак — марка и модель
x['brand_model'] = x.brand+' '+x.model
print('Missing',x.loc[fit,'brand_model'].isna().sum())
# %% Identify discrete fields | Категориальные поля
cats = x.select_dtypes(exclude='number').columns
print(list(cats))
# %% Learn categories on fitting rows | Словарь обучающей части
def encode(rows):
    frame = x.copy()
    for c in cats:
        values = frame[c].fillna('missing').astype(str)
        counts = values.loc[rows].value_counts()
        order = counts[counts>=5].index
        frame[c] = values.map(dict(zip(order,range(len(order))))).fillna(-1)
    return frame.astype(float).fillna(-1)
X = encode(fit)
print(X.shape)
# %% Check numeric consistency | Проверка чисел
assert np.isfinite(X.to_numpy()).all()
print('Duplicate features',X.loc[fit].duplicated().sum())
# %% Define validation metric | Метрика сравнения
def metric(rows,p,t=.5):
    return root_mean_squared_error(y.loc[rows],p)
preds, models = {}, {}
def record(name,p):
    preds[name] = p
    log(name,metric(val,p))
# %% Fit independent candidates | Обучение моделей
def predict(recipe,frame,rows,dest):
    model,columns,mode = recipe
    labels = y.loc[rows]
    if mode=='log':
        labels = np.log1p(labels)
    if mode=='cap':
        labels = labels.clip(upper=labels.quantile(.995))
    model.fit(frame.loc[rows,columns],labels)
    p = model.predict(frame.loc[dest,columns])
    return np.maximum(0,np.expm1(p) if mode=='log' else p)

def run(name,model,columns=X.columns,mode='raw'):
    models[name] = model, columns,mode
    record(name,predict(models[name],X,fit,val))
# %% Constant baseline | Постоянный прогноз
run('baseline',DummyRegressor())
# %% Fit the linear baseline | Линейная модель
run('linear',make_pipeline(StandardScaler(),Ridge(alpha=10)))
# %% Test median pricing | Медианная цена
run('median',DummyRegressor(strategy='median'))
# %% Shrink price outliers | Ограничение дорогих машин
run('capped',make_pipeline(StandardScaler(),Ridge(alpha=10)),mode='cap')
# %% Build shallow probes | Проверка отдельных факторов
def probe(c):
    model = DecisionTreeRegressor(max_depth=4,min_samples_leaf=60,random_state=9)
    record('only_'+c,predict((model,[c],'raw'),X,fit,val))
# %% Test brand alone | Отдельный признак brand
probe('brand')
# %% Test model alone | Отдельный признак model
probe('model')
# %% Test model_year alone | Отдельный признак model_year
probe('model_year')
# %% Test milage alone | Отдельный признак milage
probe('milage')
# %% Test fuel_type alone | Отдельный признак fuel_type
probe('fuel_type')
# %% Test engine alone | Отдельный признак engine
probe('engine')
# %% Test transmission alone | Отдельный признак transmission
probe('transmission')
# %% Test ext_col alone | Отдельный признак ext_col
probe('ext_col')
# %% Test int_col alone | Отдельный признак int_col
probe('int_col')
# %% Test accident alone | Отдельный признак accident
probe('accident')
# %% Test clean_title alone | Отдельный признак clean_title
probe('clean_title')
# %% Test age alone | Отдельный признак age
probe('age')
# %% Test annual_miles alone | Отдельный признак annual_miles
probe('annual_miles')
# %% Test power alone | Отдельный признак power
probe('power')
# %% Tree depth 4 | Дерево глубины 4
run('tree4',DecisionTreeRegressor(max_depth=4,min_samples_leaf=25,random_state=9))
# %% Tree depth 8 | Дерево глубины 8
run('tree8',DecisionTreeRegressor(max_depth=8,min_samples_leaf=25,random_state=9))
# %% Tree depth 14 | Дерево глубины 14
run('tree14',DecisionTreeRegressor(max_depth=14,min_samples_leaf=25,random_state=9))
# %% Average randomized trees | Случайные пороги
run('extra',ExtraTreesRegressor(n_estimators=32,min_samples_leaf=5,max_features=.8,random_state=9))
# %% Define boosting parameters | Параметры бустинга
def boost(leaves=15,steps=80,rate=.1,penalty=1):
    return HistGradientBoostingRegressor(max_leaf_nodes=leaves,max_iter=steps,learning_rate=rate,
        l2_regularization=penalty,early_stopping=False,random_state=9)
# %% Boosting small | Бустинг — малые деревья
run('small',boost(7,60))
# %% Boosting medium | Бустинг — увеличение глубины
run('medium',boost(15,90))
# %% Boosting wide | Бустинг — больше листьев
run('wide',boost(31,100))
# %% Boosting slow | Бустинг — снижение шага
run('slow',boost(31,160,.055))
# %% Log price target | Логарифм цены
run('log_price',boost(),mode='log')
# %% Cap the top half percent | Ограничение верхних цен
run('cap_price',boost(31,100),mode='cap')
# %% Blend log and clipped fits | Смесь устойчивых оценок
record('robust',(preds['log_price']+preds['cap_price'])/2)
# %% Blend two boosters | Смесь бустингов
mix = {'pair':['medium','slow'],'robust':['log_price','cap_price']}
record('pair',np.mean([preds[n] for n in mix['pair']],axis=0))
# %% Diversify with Extra Trees | Добавление Extra Trees
mix['three'] = ['medium','wide','extra']
record('three',np.mean([preds[n] for n in mix['three']],axis=0))
# %% Choose by validation | Выбор модели
best = min([*models,*mix],key=scores.get)
chosen = mix.get(best,[best])
print(best,chosen)
# %% Inspect validation errors | Ошибки валидации
def diagnose(rows,p):
    print('MAE',mean_absolute_error(y.loc[rows],p))
    print(pd.Series(p-y.loc[rows]).groupby(pd.qcut(y.loc[rows],5,duplicates='drop'),observed=True).mean())
diagnose(val,preds[best])
# %% Refit without holdout | Обучение без отложенной части
def refit(rows,dest):
    frame = encode(rows)
    return np.mean([predict(models[n],frame,rows,dest) for n in chosen],axis=0)
p = refit(dev,hold)
# %% Measure holdout performance | Итоговая оценка
log('holdout',metric(hold,p))
diagnose(hold,p)
# %% Use all labeled rows | Обучение на всех метках
test_p = refit(train.index,future)
assert len(test_p)==len(test) and np.isfinite(test_p).all()
print(len(test_p))
# %% Save ordered predictions | Экспорт по порядку
submission[target] = test_p
submission.to_csv(out/'submission.csv',index=False)
# %% Save the experiment log | Сохранение журнала
(out/'trials.json').write_text(json.dumps(scores,indent=2)+'\n')
print(len(scores))
