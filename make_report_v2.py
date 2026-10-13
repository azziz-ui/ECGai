"""Render a separate Russian V2 supplement using only executed results."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from make_report import render, number, percent
from prepare_v2 import ROOT, DATA, protect_original
from run_v2 import ART, POLICIES

STEM = 'ECG_Trust_Research_V2_RU'
NAMES = {'old': 'V1: исходная система', 'expanded_local': 'Новый score, прежний local ridge',
         'system': 'V2: выбранная реконструкция + новый score'}


def verdict(comparison):
    low, high = comparison['ci95']
    if high < 0:
        return 'средняя ошибка ниже; 95% ДИ разности не включает ноль'
    if low > 0:
        return 'средняя ошибка выше; 95% ДИ разности не включает ноль'
    return 'убедительное преимущество не установлено: 95% ДИ включает ноль'


def plots(summary, frames):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'figure.dpi': 140})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, split, title in zip(axes, ['internal', 'external'], ['Новые PTB пациенты', 'LUDB: новый внешний тест']):
        stats = summary[split]
        values = [stats['policies'][p]['mean_mae'] for p in ['old', 'system']]
        ci = np.array([stats['bootstrap'][p]['ci95'] for p in ['baseline_mae', 'system_mae']])
        ax.bar([0, 1], values, color=['#7b8f9c', '#176f61'])
        ax.errorbar([0, 1], values, yerr=[np.maximum(0, np.array(values) - ci[:, 0]),
                    np.maximum(0, ci[:, 1] - np.array(values))], fmt='none', color='black', capsize=4)
        ax.set(xticks=[0, 1], xticklabels=['V1 local ridge', 'V2'], ylabel='MAE, мВ', title=title)
    fig.tight_layout()
    fig.savefig(ART / 'v2_reconstruction.png')
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7))
    for ax, split, title in zip(axes, ['internal', 'external'], ['Новые PTB пациенты', 'LUDB']):
        frame = frames[split]
        coverage = np.linspace(.2, 1, 17)
        for policy, (method, score) in POLICIES.items():
            errors = frame[f'{method}_mae'].to_numpy()
            risks = frame[score].to_numpy()
            values = [errors[np.lexsort((frame.tie_break.to_numpy(), risks))[:int(np.ceil(c * len(frame)))]].mean()
                      for c in coverage]
            ax.plot(coverage, values, label={'old': 'V1', 'expanded_local': 'Новый score / local', 'system': 'V2'}[policy])
        ax.set(xlabel='Доля принятых сценариев', ylabel='MAE принятых, мВ', title=title)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ART / 'v2_risk_coverage.png')
    plt.close(fig)


def content(summary, provenance, frames):
    blocks = [('title', 'ECG Trust V2'), ('subtitle', 'Расширенное обучение, временная реконструкция\nи два новых тестовых набора')]
    h = lambda text: blocks.append(('h', text))
    p = lambda text: blocks.append(('p', text))
    table = lambda caption, rows: blocks.append(('table', (caption, rows)))
    p('Дополнение к исходному исследованию. Это выполненный вычислительный эксперимент, не план обучения. '
      'Исходные модель, результаты и отчёт V1 сохранены без изменения. Протокол V2 согласован до нового обучения '
      'и оценки тестов; seed 20261014. Авторы, клиническое одобрение, рецензирование и научный приоритет не заявляются.')
    h('Коротко и простыми словами')
    name, radius, penalty = summary['selection']['selected_reconstruction']
    p('Раньше восстановление использовало другие отведения в тот же момент времени. Теперь отдельно проверено, '
      'помогают ли также соседние отсчёты. Оценка ошибки обучена на 1 600 ЭКГ вместо 400; '
      '600 записей обучения получены из Georgia, ещё 600 — от новых PTB пациентов. '
      'LUDB не использовалась для обучения: это отдельная проверка переноса на другой источник.')
    p(f'Validation выбрала {name}: радиус {radius} отсчёта при 100 Hz, множитель ridge {penalty}. '
      'Выбор сделан по ошибке на validation, не по приведённым ниже тестовым результатам.')
    for split, title in [('internal', 'Новые PTB пациенты'), ('external', 'LUDB')]:
        result = summary[split]
        old, new = result['policies']['old'], result['policies']['system']
        reduction = 1 - new['mean_mae'] / old['mean_mae']
        p(f'{title}: MAE изменилась с {number(old["mean_mae"], 6)} до {number(new["mean_mae"], 6)} мВ; '
          f'относительное снижение {reduction * 100:.2f}% (отрицательное число означает ухудшение). '
          f'Парное сравнение: {verdict(result["bootstrap"]["reconstruction"])}.')
    p('Меньшая ошибка цифрового сигнала не доказывает более точную диагностику. Высокая accuracy обнаружения '
      'ошибок может быть обманчивой, если крупных ошибок мало: ниже отдельно показано правило «принимать всё».')
    h('1. Данные и защита от утечки')
    table('Состав V2 и роли данных', [['Источник / роль', 'ЭКГ', 'Сценарии'],
        ['Прежняя PTB risk-выборка: обучение', 400, 7200], ['Новые PTB folds 1–8: обучение', 600, 10800],
        ['Georgia: обучение', 600, 10800], ['Новые PTB fold 9: validation', 200, 3600],
        ['Другие новые PTB fold 9: calibration', 200, 3600], ['Новые PTB fold 10: тест', 300, 5400],
        ['LUDB 1.0.1: новый внешний тест', 200, 3600], ['Итого в V2', 2500, 45000]])
    p('PTB-XL v1.0.3: одна запись на patient_id; новые 1 300 пациентов исключают всех пациентов прежней '
      'подвыборки, а новые роли не пересекаются. Популяционный ridge V1 не переобучался: это фиксированная '
      'составляющая признаков риска. Прежние PTB internal и CSN external не использовались для настройки V2 '
      'и не выдаются за новые независимые тесты. Правила сравнения и объёмы заданы в PROTOCOL_V2.md.')
    p(f'Все выбранные новые waveform-файлы проверены по SHA256 исходных manifest. '
      f'Общий аудит охватывает {provenance["audited_unique_records"]} прежних и новых записей: точных дублей '
      f'{provenance["exact_duplicates"]}, нормализованных дублей {provenance["normalized_duplicates"]}. '
      f'Исключений Georgia по заранее заданному фильтру длительности: {len(provenance["exclusions"])}. '
      'Полный manifest Georgia содержит 10 344 заголовка; недоступные файлы не заменялись другим источником.')
    p('Georgia/G12EC из Challenge 2020 v1.0.2 содержит повторные записи пациентов; публичные record ID не '
      'обеспечивают проверяемое patient-wise разделение. Здесь Georgia используется только для обучения. '
      'Нормализованные хеши сравнивают сигнал после центрирования и RMS-нормализации каждого отведения '
      'с округлением до 4 знаков; отсутствие дублей не доказывает отсутствия общих пациентов между источниками.')
    p('LUDB v1.0.1 содержит 200 десятисекундных записей от 200 участников, 12 отведений, 500 Hz, '
      'Schiller Cardiovit AT-101. ADC gain и baseline читаются из заголовка; версия 1.0.1 исправляет '
      'масштабирование более ранней публикации. Врачебная разметка P/QRS/T в этом эксперименте не использовалась.')
    h('2. Методы и честное сравнение')
    p('Сценарий сохранён: один пропуск V1–V6 длиной 0.2/0.5/1.0 с, другие 11 отведений полностью доступны. '
      'Сигналы в физических мВ приведены к 100 Hz антиалиасинговым resample_poly; маска применяется после '
      'ресэмплинга. Отступ от границы записи не менее 0.5 с. Все измеренные отсчёты сохраняются точно. '
      'Используются данные до и после пропуска: это офлайн-метод, не потоковый прогноз.')
    p('Временной ridge добавляет другие отведения на смещениях ±1 либо ±2 отсчёта и в момент t. '
      'Целевое отведение удалено из design до любых смещений. Fit использует наблюдаемую часть той же записи '
      'вне пропуска и буфера 0.1 с; крайние отсчёты с искусственным padding исключены из fit. '
      'Intercept не штрафуется. Проверены только множители ridge 0.001/0.01 и базовый local ridge.')
    table('Validation MAE — единственный критерий выбора реконструкции', [['Вариант', 'MAE, мВ']] +
          [[key, number(value, 6)] for key, value in summary['selection']['reconstruction_validation_mae'].items()])
    for key, title in [('local_risk', 'Score для прежнего local ridge'), ('system_risk', 'Score для выбранной реконструкции')]:
        choice = summary['selection'][key]
        params = choice['candidates'][choice['selected_index']]
        p(f'{title}: выбраны {params["max_iter"]} итераций и {params["max_leaf_nodes"]} листьев. '
          f'Validation MAE при 80% принятия — {number(params["validation_selected_80_mae"], 6)} мВ. '
          'Сравнивались только 100/7 и 300/15; learning_rate 0.05, min_samples_leaf 30, L2 1, early_stopping=False.')
    p('Цель бустинга: log(1 + MAE/0.01); обратное преобразование score не даёт несмещённой арифметической '
      'ожидаемой MAE, вероятности болезни или гарантированной верхней границы ошибки. Исходные 12 '
      'observable-only признаков дополнены для временного варианта MAE/P95 наблюдаемого остатка и '
      'расхождением с local ridge. Скрытая истина не используется для вычисления признаков и inference.')
    p('Новый score на неизменном local ridge выделяет эффект переобучения контроля качества отдельно '
      'от изменения реконструкции. Однако эффект новых данных не изолирован от смены масок и выбора '
      'параметров: ablation «без Georgia» не проводилась. V1 — реальная ранее сохранённая модель, '
      'а не вновь настроенный слабый baseline.')
    p('Номинальные 50%/80% пороги нового score — квантили отдельной calibration-выборки. V1 сохраняет '
      'свой прежний рабочий порог. При сравнении ранжирования обе системы принимают ровно 80% сценариев; '
      'фиксированный порог может давать другие доли. Модели, параметры и пороги сохранены и захешированы '
      'в artifacts/v2/frozen_before_test.json до начала двух новых тестов.')
    h('3. Результаты на двух новых тестах')
    table('Средняя ошибка реконструкции и отбора', [['Тест / система', 'MAE, мВ', 'RMSE, мВ', 'MAE при 80%, мВ']] + [
        [f'{title} / {NAMES[policy]}', number(stats['mean_mae'], 6), number(stats['mean_rmse'], 6),
         number(stats['selected_80_mae'], 6)]
        for split, title in [('internal', 'PTB'), ('external', 'LUDB')]
        for policy, stats in summary[split]['policies'].items()])
    blocks.append(('image', (ART / 'v2_reconstruction.png', 'Средняя MAE и 95% кластерные ДИ; сценарии имеют одинаковый вес.')))
    blocks.append(('image', (ART / 'v2_risk_coverage.png', 'Ретроспективный отбор при одинаковой доле принятия. Реконструкция V2 может отличаться от V1.')))
    table('Парные разности: новое минус прежнее, отрицательное значение лучше',
        [['Тест / сравнение', 'Разность, мВ', '95% ДИ, мВ']] + [
            [f'{title} / {label}', number(result['estimate'], 6),
             f'[{number(result["ci95"][0], 6)}; {number(result["ci95"][1], 6)}]']
            for split, title in [('internal', 'PTB'), ('external', 'LUDB')]
            for key, label in [('reconstruction', 'Реконструкция'), ('risk_training_only_80', 'Только новый score, 80%'),
                               ('full_system_80', 'Полная V2, 80%')]
            for result in [summary[split]['bootstrap'][key]]])
    p('ДИ получены percentile cluster bootstrap, 1 000 повторов. Все 18 масок одной записи выбираются вместе; '
      'системы сравниваются на одной resample-выборке. В PTB и LUDB одна запись на пациента. '
      'ДИ условны на уже обученной модели; вариация повторного обучения и seeds не оценивалась. '
      'Это два endpoint плюс описательные вторичные метрики, без поправки на множественность.')
    for split, title in [('internal', 'PTB'), ('external', 'LUDB')]:
        p(f'{title}, переобучение score при прежней реконструкции: '
          f'{verdict(summary[split]["bootstrap"]["risk_training_only_80"])}. '
          f'{title}, полная система при 80% принятия: {verdict(summary[split]["bootstrap"]["full_system_80"])}.')
    table('Детектор инженерного события MAE > 0.1 мВ', [['Тест / система', 'AUROC', 'AUPRC', 'Частота события']] + [
        [f'{title} / {policy}', number(stats['auroc']), number(stats['auprc']), percent(stats['large_error_prevalence'])]
        for split, title in [('internal', 'PTB'), ('external', 'LUDB')]
        for policy, stats in summary[split]['policies'].items()])
    table('Фиксированный nominal-80% порог, не перенастроенный на тесте',
        [['Тест / система', 'Порог score', 'Принято', 'MAE принятых, мВ', 'Пропущено крупных ошибок']] + [
            [f'{title} / {policy}', number(stats['threshold'], 6), percent(stats['fixed_coverage']),
             number(stats['fixed_accepted_mae'], 6), percent(stats['missed_large_error_fraction'])]
            for split, title in [('internal', 'PTB'), ('external', 'LUDB')]
            for policy, stats in summary[split]['policies'].items()])
    h('4. Что означает accuracy')
    table('Accuracy предупреждений, а не диагнозов',
        [['Тест / система', 'Accuracy', 'Balanced accuracy', 'Всегда принимать']] + [
            [f'{title} / {policy}', percent(stats['accuracy']), percent(stats['balanced_accuracy']),
             percent(stats['always_accept_accuracy'])]
            for split, title in [('internal', 'PTB'), ('external', 'LUDB')]
            for policy, stats in summary[split]['policies'].items()])
    table('Матрицы предупреждений при фиксированных порогах',
        [['Тест / система', 'TN', 'FP', 'FN', 'TP']] + [
            [f'{title} / {policy}'] + stats['tn_fp_fn_tp']
            for split, title in [('internal', 'PTB'), ('external', 'LUDB')]
            for policy, stats in summary[split]['policies'].items()])
    p('Positive = фактическая MAE > 0.1 мВ; positive prediction = отказ по score. TN — принятый участок '
      'без крупной ошибки, FP — лишний отказ, FN — крупная ошибка без предупреждения, TP — обнаруженная '
      'крупная ошибка. Balanced accuracy — среднее чувствительности и специфичности. Порог выбирался '
      'по доле принятия на calibration, а не для максимизации accuracy. Для V2 событие относится к её '
      'собственной реконструкции, поэтому снижение числа крупных ошибок меняет распространённость '
      'классов. Прямое сравнение детекторов на неизменном событии — old против expanded_local.')
    h('5. Ограничения и воспроизведение')
    p('Работа не доказывает клиническую безопасность, научную новизну или SOTA. Нет сравнения с нейронными '
      'реконструкторами, clinician review, диагностики патологий, оценки ST/QRS/QT и использования разметки '
      'LUDB. Порог 0.1 мВ инженерный, не медицинский. Пропуски искусственные, наблюдаются только одно '
      'грудное отведение и 11 синхронных исправных каналов; иных устройств и длительностей пропуска '
      'этот эксперимент не валидирует. Более низкая средняя ошибка допускает плохие отдельные случаи.')
    p(f'Выполнено локально на CPU, без GPU, BLAS/OpenMP 1 поток. Время полного V2 runner: '
      f'{summary["runtime"]["total_seconds"] / 60:.2f} мин; Python {summary["runtime"]["python"]}. '
      'Время скачивания не входит в это число. Серверы пользователя не использовались. '
      'Исходный Streamlit-прототип остаётся V1; V2 доступна как обученный bundle и функция ecg_v2.predict_v2.')
    blocks.append(('code', '.\\.venv\\Scripts\\python.exe prepare_v2.py\n'
                   '.\\.venv\\Scripts\\python.exe run_v2.py\n'
                   '.\\.venv\\Scripts\\python.exe verify_v2.py\n'
                   '.\\.venv\\Scripts\\python.exe make_report_v2.py'))
    p('Полное воспроизведение сначала требует исходных данных и артефактов V1 по README. '
      'Новый portable ZIP содержит обученные модели, результаты, provenance, состав выборок и 16 demo-ЭКГ; '
      'полные prepared-массивы, raw-данные, Git и окружение исключены. verify_v2.py сверяет CSV, '
      'фиксированные файлы, исходные SHA256 и 16 inference-сценариев; доступные полные prepared-массивы '
      'проверяются дополнительно. Joblib загружать только из этого доверенного проекта.')
    h('6. Источники и лицензии')
    p('PTB-XL v1.0.3: Wagner et al., PhysioNet, DOI 10.13026/kfzx-aw45; оригинальная статья '
      'Scientific Data 7, 154 (2020), DOI 10.1038/s41597-020-0495-6. CC BY 4.0. '
      'Новые сигналы читаются из официального открытого S3 после ошибок 429/500 старого Hugging Face '
      'зеркала; их хеши согласованы с обоими manifest. Состав пациентов не менялся.')
    p('Georgia/G12EC: Perez Alday et al., Challenge 2020 v1.0.2, PhysioNet, DOI 10.13026/dvyd-kd57; '
      'Physiological Measurement (2020), DOI 10.1088/1361-6579/abc960. Файлы Challenge — CC BY 4.0. '
      'Источник: https://physionet.org/content/challenge-2020/1.0.2/. Полный manifest и выбранные файлы '
      'получены с официального сайта; partial manifest из preflight не использовался для отбора.')
    p('LUDB v1.0.1: Kalyakulina et al., PhysioNet (2021), DOI 10.13026/eegm-h675; IEEE Access 8, '
      '186181–186190 (2020), DOI 10.1109/ACCESS.2020.3029211. Лицензия — Open Data Commons Attribution '
      'License v1.0, не CC BY. Источник: https://physionet.org/content/ludb/1.0.1/. '
      '16 demo-ЭКГ V2: 8 производных PTB и 8 производных LUDB; атрибуция и условия — DATA_LICENSES.md. '
      'Авторы источников не одобряли этот проект; анализ и текст подготовлены с помощью AI.')
    return blocks


def main():
    from verify_v2 import main as verify_results
    verify_results()
    summary = json.loads((ART / 'summary.json').read_text(encoding='utf-8'))
    provenance = json.loads((DATA / 'provenance.json').read_text(encoding='utf-8'))
    frames = {split: pd.read_csv(ART / f'{split}_cases.csv') for split in ['internal', 'external']}
    plots(summary, frames)
    render(content(summary, provenance, frames), stem=STEM)
    # Shared V1 renderer assumes images live directly in artifacts/; V2 images are nested.
    markdown = ROOT / 'reports' / f'{STEM}.md'
    text = markdown.read_text(encoding='utf-8')
    for name in ['v2_reconstruction.png', 'v2_risk_coverage.png']:
        text = text.replace(f'../artifacts/{name}', f'../artifacts/v2/{name}')
    markdown.write_text(text, encoding='utf-8')
    protect_original()
    print(f'Generated reports/{STEM}.pdf, .docx, .md; original report unchanged.')


if __name__ == '__main__':
    main()
