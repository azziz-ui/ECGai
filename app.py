"""Local demonstrator using the first 12 sampled records from each test source."""
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from threadpoolctl import threadpool_limits

from ecg_core import LEADS, FEATURES, make_case, reconstruct, feature_vector
from run_experiment import case_seed

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='ECG Trust | Исследовательский просмотрщик', layout='wide')
st.title('ECG Trust')
st.caption('Восстановление фрагментов ЭКГ · исследовательский просмотрщик')
st.info('Оценка относится к ошибке сигнала. Она не является вероятностью заболевания или подтверждением клинической безопасности.')


@st.cache_resource
def load_artifacts():
    bundle = joblib.load(ROOT / 'artifacts' / 'models.joblib')
    with np.load(ROOT / 'artifacts' / 'demo.npz', allow_pickle=False) as pack:
        demo = {k: pack[k] for k in pack.files}
    return bundle, demo


if not (ROOT / 'artifacts' / 'models.joblib').exists() or not (ROOT / 'artifacts' / 'demo.npz').exists():
    st.error('Не найдены результаты эксперимента. Выполните python prepare_data.py и python run_experiment.py.')
    st.stop()

bundle, demo = load_artifacts()
with st.sidebar:
    st.header('Условия эксперимента')
    source = st.selectbox('Источник', ['internal', 'external'],
                          format_func=lambda x: 'PTB-XL · внутренний тест' if x == 'internal' else 'CSN · внешний тест')
    available = np.flatnonzero(demo['splits'] == source)
    index = st.selectbox('Запись', available.tolist(), format_func=lambda i: str(demo['ids'][i]))
    lead_name = st.selectbox('Повреждённое отведение', LEADS[6:])
    duration = st.select_slider('Длительность пропуска, с', options=[.2, .5, 1.], value=.5)
    target = st.selectbox('Доля принятия на калибровке', [.8, .5], format_func=lambda x: f'{x:.0%}')
    reveal = st.checkbox('Показать скрытый эталон', value=False)
    st.caption('Для каждой комбинации используется тот же пропуск, что и в исследовании. Остальные 11 отведений доступны модели.')

signal = demo['signals'][index]
record = str(demo['ids'][index])
lead = LEADS.index(lead_name)
length = int(round(duration * 100))
with threadpool_limits(limits=1):
    observed, mask = make_case(signal, lead, length, case_seed(source, record, lead, length))
    recs = reconstruct(observed, mask, bundle['global_models'])
    features = feature_vector(observed, mask, recs)
    score = max(0., .01 * np.expm1(bundle['risk_model'].predict(pd.DataFrame([features], columns=FEATURES))[0]))
threshold = bundle['thresholds']['learned_risk'][str(target)]
missing = np.flatnonzero(mask[:, lead])

st.header(f'Запись {record} / {lead_name}')
a, b, c = st.columns(3)
a.metric('Оценка ошибки, мВ', f'{score:.4f}')
b.metric('Порог принятия, мВ', f'{threshold:.4f}')
c.metric('Пропуск', f'{missing[0] / 100:.2f}–{(missing[-1] + 1) / 100:.2f} с')
if score <= threshold:
    st.success('Принято по исследовательскому порогу. Восстановленный участок остаётся предположением модели.')
else:
    st.warning('Отклонено по исследовательскому порогу: восстановление требует проверки.')
st.caption('Порог выбран на PTB-XL fold 9 и не меняется при переходе на CSN. Фактическая доля принятия на новом источнике может отличаться.')

time_axis = np.arange(1000) / 100
fig, ax = plt.subplots(figsize=(12, 3.5))
ax.plot(time_axis, observed[:, lead], color='#263238', linewidth=1, label='Измерено')
ax.axvspan(missing[0] / 100, (missing[-1] + 1) / 100, color='#f5dfa9', alpha=.5)
ax.plot(time_axis[missing], recs['local_ridge'][missing, lead], '--', color='#a04c00',
        linewidth=1.8, label='Восстановлено (local ridge)')
if reveal:
    ax.plot(time_axis[missing], signal[missing, lead], ':', color='#147d92', linewidth=2, label='Скрытый эталон')
ax.set(xlabel='Время, с', ylabel='Амплитуда, мВ', xlim=(0, 10))
ax.legend(loc='upper right')
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)
st.caption('Сплошная линия — измерения; штриховая — оценка модели; затенённая область — искусственный пропуск.')

if reveal:
    st.subheader('Ретроспективная проверка по эталону')
    measured = pd.DataFrame([{'Метод': name, 'MAE в пропуске, мВ': np.abs(value[mask] - signal[mask]).mean()}
                             for name, value in recs.items()])
    st.dataframe(measured, hide_index=True, use_container_width=True)
    st.caption('Эталон используется только для этой таблицы и визуализации. Реконструкция и оценка риска его не получают.')

with st.expander('Что учитывает оценка риска'):
    st.dataframe(pd.DataFrame({'Признак': FEATURES, 'Значение': features}), hide_index=True, use_container_width=True)
    st.write('Модель оценивает ошибку по наблюдаемому сигналу и расхождению восстановлений. Интервалов с гарантированным покрытием в этой версии нет.')

st.caption('Данные: PTB-XL v1.0.3 (Wagner et al.) и CSN v1.0.0 (Zheng et al.), CC BY 4.0. В демонстрации — по 12 записей каждого теста, выбранных порядком фиксированной случайной выборки.')
