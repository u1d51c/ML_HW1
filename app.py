"""Streamlit-приложение к домашнему заданию по регрессии: EDA данных об автомобилях и прогноз цены

Приложение использует модель, обученную в ноутбуке HW1_Regression_with_inference_base_DemyanovaYS.ipynb
и сохраненную в model.pickle: Ridge-регрессию на стандартизованных вещественных признаках и
OHE-закодированных категориальных признаках. Вкладки приложения:

- EDA: распределения и связи признаков на очищенной обучающей выборке;
- прогноз: по CSV-файлу в формате исходного датасета или по признакам одного автомобиля;
- веса модели: коэффициенты Ridge и их интерпретация.

Очистка сырых данных повторяет шаги ноутбука: из mileage, engine и max_power удаляются единицы
измерения, нулевые mileage и max_power считаются пропусками, пропуски заполняются медианами
обучающей выборки. Медианы, допустимые категории и сама модель берутся из model.pickle.

Запуск: streamlit run app.py
"""

import pickle
from pathlib import Path

import matplotlib

# графики рендерятся в картинки на сервере; GUI-бэкенд (например, macosx) падает вне главного потока
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import mean_squared_error, r2_score

# файл модели лежит рядом с приложением, поэтому путь не зависит от рабочей директории
MODEL_PATH = Path(__file__).parent / 'model.pickle'

# те же данные, что загружаются в ноутбуке
TRAIN_URL = 'https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv'
TEST_URL = 'https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_test.csv'

TARGET = 'selling_price'
# признаки, которые в исходных данных записаны строками с единицами измерения
UNIT_COLUMNS = ['mileage', 'engine', 'max_power']
# нулевые значения этих признаков физически невозможны и в ноутбуке считаются пропусками
ZERO_AS_MISSING = ['mileage', 'max_power']


@st.cache_resource
def load_artifacts():
    """Загружает модель и связанные с ней объекты, сохраненные в ноутбуке (Часть 5)"""
    with open(MODEL_PATH, 'rb') as f:
        return pickle.load(f)


def parse_number(series):
    """Извлекает число из строки вида '23.4 kmpl' или '1248 CC'; уже числовые значения возвращает как float"""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    return series.astype('string').str.extract(r'^\s*([\d.]+)', expand=False).astype(float)


def prepare_features(raw, artifacts):
    """Приводит сырые признаки к виду, на котором обучена модель

    Args:
        raw: DataFrame в формате исходного датасета (лишние столбцы, например name и torque,
            игнорируются; mileage, engine и max_power могут быть как строками с единицами, так и числами).
        artifacts: словарь из model.pickle.

    Returns:
        Кортеж (features, notes): DataFrame с признаками модели в нужном порядке и список
        текстовых замечаний о заполненных пропусках и незнакомых категориях.

    Raises:
        ValueError: если во входных данных нет нужных столбцов или year и km_driven не числа.
    """
    numeric = artifacts['numeric_features']
    categorical = artifacts['categorical_features']
    missing_columns = [col for col in numeric + categorical if col not in raw.columns]
    if missing_columns:
        raise ValueError(f'Нет обязательных столбцов: {", ".join(missing_columns)}')

    features = raw[numeric + categorical].copy()

    # числовые признаки: убираем единицы измерения, невозможные нули превращаем в пропуски
    for col in UNIT_COLUMNS:
        features[col] = parse_number(features[col])
    for col in ZERO_AS_MISSING:
        features.loc[features[col] == 0, col] = np.nan
    for col in ['year', 'km_driven']:
        features[col] = pd.to_numeric(features[col], errors='coerce')
        if features[col].isna().any():
            raise ValueError(f'В столбце {col} есть пустые или нечисловые значения')
    features['seats'] = pd.to_numeric(features['seats'], errors='coerce')

    # пропуски заполняем медианами трейна, как в ноутбуке (Задание 4)
    notes = []
    for col, value in artifacts['fill_values'].items():
        n_missing = int(features[col].isna().sum())
        if n_missing:
            notes.append(f'{col}: {n_missing} пропуск(ов) заполнено медианой трейна {value:g}')
        features[col] = features[col].fillna(value)
    features[['engine', 'seats']] = features[['engine', 'seats']].astype(int)

    # незнакомая категория кодируется нулями, то есть как базовая категория признака
    for col in categorical:
        known = set(artifacts['categories'][col])
        unknown = sorted(set(features[col]) - known, key=str)
        if unknown:
            notes.append(f'{col}: неизвестные модели значения {unknown} обработаны как базовая категория')
    return features, notes


def business_metric(y_true, y_pred):
    """Доля прогнозов, отклоняющихся от реальной цены не более чем на 10% от этой цены"""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return np.mean(np.abs(y_pred - y_true) / y_true <= 0.1)


@st.cache_data(show_spinner='Загружаю обучающую выборку')
def load_train_data():
    """Загружает трейн и очищает его так же, как в ноутбуке: удаляет повторы и приводит признаки к числам"""
    artifacts = load_artifacts()
    raw = pd.read_csv(TRAIN_URL)
    # повтор: одинаковое признаковое описание, оставляем первую строку (Задание 2)
    feature_cols = raw.columns.drop(TARGET).tolist()
    raw = raw.drop_duplicates(subset=feature_cols, keep='first').reset_index(drop=True)
    features, _ = prepare_features(raw, artifacts)
    return pd.concat([features, raw[TARGET]], axis=1)


def show_eda(train):
    """Вкладка EDA: распределение цены, корреляции и связь цены с отдельными признаками"""
    st.caption(f'Обучающая выборка после удаления повторов: {len(train)} автомобилей')
    numeric = train.select_dtypes('number').columns.tolist()
    categorical = ['fuel', 'seller_type', 'transmission', 'owner']

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader('Распределение цены')
        log_scale = st.checkbox('Логарифм цены', value=True)
        values = np.log(train[TARGET]) if log_scale else train[TARGET]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(values, bins=60)
        ax.set_xlabel('log(selling_price)' if log_scale else 'selling_price')
        ax.set_title(f'skew = {values.skew():.2f}')
        st.pyplot(fig)
        plt.close(fig)
        st.caption('Цена сильно скошена вправо, после логарифмирования распределение почти симметрично')

    with col_right:
        st.subheader('Корреляции Пирсона')
        fig, ax = plt.subplots(figsize=(6, 4.6))
        sns.heatmap(train[numeric].corr(), annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, ax=ax)
        st.pyplot(fig)
        plt.close(fig)

    st.subheader('Цена и признаки')
    col_left, col_right = st.columns(2)
    with col_left:
        feature = st.selectbox('Вещественный признак', [c for c in numeric if c not in (TARGET, 'seats')],
                               index=4)
        hue = st.selectbox('Цвет точек', ['нет'] + categorical, index=3)
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=train, x=feature, y=TARGET, hue=None if hue == 'нет' else hue,
                        s=10, alpha=0.4, ax=ax)
        ax.set_yscale('log')
        st.pyplot(fig)
        plt.close(fig)
    with col_right:
        category = st.selectbox('Категориальный признак', categorical + ['seats'], index=2)
        order = train.groupby(category)[TARGET].median().sort_values().index
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=train, x=category, y=TARGET, order=order, ax=ax)
        ax.set_yscale('log')
        ax.tick_params(axis='x', rotation=30)
        st.pyplot(fig)
        plt.close(fig)
    st.caption('Ось цены логарифмическая, иначе несколько дорогих машин сжимают остальные точки')


def show_prediction_table(raw, artifacts):
    """Делает прогноз для загруженной таблицы, показывает результат и метрики, если в файле есть цена"""
    try:
        features, notes = prepare_features(raw, artifacts)
    except ValueError as error:
        st.error(str(error))
        return
    for note in notes:
        st.info(note)

    predictions = artifacts['model'].predict(features)
    result = raw.copy()
    result['predicted_price'] = predictions.round(0)

    n_negative = int((predictions < 0).sum())
    if n_negative:
        st.warning(f'Для {n_negative} объектов модель предсказала отрицательную цену: линейная модель '
                   'не ограничена снизу и плохо работает на самых дешевых машинах')

    # если в файле есть реальная цена, оцениваем качество теми же метриками, что в ноутбуке
    if TARGET in raw.columns and raw[TARGET].notna().all():
        y_true = raw[TARGET].astype(float)
        cols = st.columns(3)
        cols[0].metric('R2', f'{r2_score(y_true, predictions):.4f}')
        cols[1].metric('RMSE', f'{mean_squared_error(y_true, predictions) ** 0.5:.0f}')
        cols[2].metric('Доля прогнозов с ошибкой до 10%', f'{business_metric(y_true, predictions):.1%}')

    st.dataframe(result, width='stretch')
    st.download_button('Скачать прогнозы (CSV)', result.to_csv(index=False).encode('utf-8'),
                       file_name='predictions.csv', mime='text/csv')


def show_manual_input(artifacts):
    """Форма для признаков одного автомобиля; значения по умолчанию равны медианам трейна"""
    ranges = artifacts['numeric_ranges']
    categories = artifacts['categories']

    with st.form('manual_input'):
        col_left, col_right = st.columns(2)
        with col_left:
            year = st.number_input('Год выпуска (year)', min_value=1980, max_value=2030,
                                   value=int(ranges['year']['50%']), step=1)
            km_driven = st.number_input('Пробег, км (km_driven)', min_value=0,
                                        value=int(ranges['km_driven']['50%']), step=1000)
            mileage = st.number_input('Экономичность, км/л (mileage)', min_value=0.0,
                                      value=float(ranges['mileage']['50%']), step=0.5)
            engine = st.number_input('Объем двигателя, куб. см (engine)', min_value=0,
                                     value=int(ranges['engine']['50%']), step=50)
            max_power = st.number_input('Мощность, bhp (max_power)', min_value=0.0,
                                        value=float(ranges['max_power']['50%']), step=1.0)
        with col_right:
            # по умолчанию выбираем самую частую категорию трейна (у seats это 5 мест)
            fuel = st.selectbox('Топливо (fuel)', categories['fuel'], index=categories['fuel'].index('Diesel'))
            seller_type = st.selectbox('Продавец (seller_type)', categories['seller_type'],
                                       index=categories['seller_type'].index('Individual'))
            transmission = st.selectbox('Коробка (transmission)', categories['transmission'],
                                        index=categories['transmission'].index('Manual'))
            owner = st.selectbox('Владелец (owner)', categories['owner'],
                                 index=categories['owner'].index('First Owner'))
            seats = st.selectbox('Число мест (seats)', categories['seats'], index=categories['seats'].index(5))
        submitted = st.form_submit_button('Предсказать цену')

    if submitted:
        raw = pd.DataFrame([{'year': year, 'km_driven': km_driven, 'mileage': mileage, 'engine': engine,
                             'max_power': max_power, 'fuel': fuel, 'seller_type': seller_type,
                             'transmission': transmission, 'owner': owner, 'seats': seats}])
        features, notes = prepare_features(raw, artifacts)
        for note in notes:
            st.info(note)
        price = float(artifacts['model'].predict(features)[0])
        st.metric('Прогноз цены', f'{price:,.0f}'.replace(',', ' '))
        if price < 0:
            st.warning('Отрицательный прогноз: для таких параметров линейная модель неадекватна')
        st.caption('Только у четверти прогнозов на тестовой выборке ошибка не превышает 10%, '
                   'поэтому прогноз стоит воспринимать как ориентир')


def show_prediction(artifacts):
    """Вкладка прогноза: выбор между загрузкой CSV и ручным вводом"""
    mode = st.radio('Источник данных', ['Загрузить CSV', 'Ввести признаки вручную'], horizontal=True)
    if mode == 'Загрузить CSV':
        st.caption('Нужны столбцы year, km_driven, mileage, engine, max_power, fuel, seller_type, '
                   'transmission, owner, seats; формат как в исходном датасете, например '
                   f'[cars_test.csv]({TEST_URL}). Если есть столбец selling_price, будут посчитаны метрики')
        uploaded = st.file_uploader('CSV-файл с признаками', type='csv')
        if uploaded is not None:
            show_prediction_table(pd.read_csv(uploaded), artifacts)
    else:
        show_manual_input(artifacts)


def show_weights(artifacts):
    """Вкладка весов: коэффициенты Ridge, отсортированные по модулю"""
    model = artifacts['model']
    coefs = pd.Series(model['ridge'].coef_, index=model['preprocess'].get_feature_names_out())
    coefs = coefs.reindex(coefs.abs().sort_values(ascending=False).index)

    top_n = st.slider('Сколько признаков показать', min_value=5, max_value=len(coefs), value=len(coefs))
    shown = coefs.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.32 * top_n + 1))
    ax.barh(shown.index, shown.values, color=np.where(shown.values > 0, 'tab:blue', 'tab:red'))
    ax.axvline(0, color='gray', lw=0.8)
    ax.set_xlabel('коэффициент, рупий')
    st.pyplot(fig)
    plt.close(fig)

    # базовые категории OHE: относительно них читаются коэффициенты dummy-признаков
    encoder = model['preprocess'].named_transformers_['cat']
    base = {col: cats[idx] for col, cats, idx in
            zip(artifacts['categorical_features'], encoder.categories_, encoder.drop_idx_)}
    st.markdown(
        f'Свободный член: {model["ridge"].intercept_:,.0f}. '.replace(',', ' ')
        + 'Коэффициент вещественного признака показывает изменение прогноза при росте признака на одно '
        'стандартное отклонение трейна, коэффициент категории показывает разницу с базовой категорией: '
        + ', '.join(f'{col} = {value}' for col, value in base.items()) + '. '
        'Крупные веса редких категорий (например, Test Drive Car, 4 объекта в трейне) оценены по нескольким '
        'машинам и ненадежны')
    st.dataframe(coefs.round(0).rename('coef').to_frame(), width='stretch')


def main():
    """Собирает страницу приложения"""
    st.set_page_config(page_title='Прогноз цены автомобиля', layout='wide')
    st.title('Прогноз цены подержанного автомобиля')
    artifacts = load_artifacts()
    metrics = artifacts['test_metrics']
    st.caption(f'Модель: Ridge + OHE. На тестовой выборке R2 = {metrics["R2 test"]:.3f}, '
               f'доля прогнозов с ошибкой до 10% = {metrics["business_metric test"]:.1%}')

    tab_eda, tab_predict, tab_weights = st.tabs(['EDA', 'Прогноз', 'Веса модели'])
    with tab_eda:
        try:
            show_eda(load_train_data())
        except Exception as error:  # нет сети или источник данных недоступен
            st.error(f'Не удалось загрузить обучающую выборку: {error}')
    with tab_predict:
        show_prediction(artifacts)
    with tab_weights:
        show_weights(artifacts)


if __name__ == '__main__':
    main()
