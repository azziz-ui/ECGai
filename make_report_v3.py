"""Russian V3 supplement generated exclusively from executed, verified results."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from make_report import render, number, percent
from make_report_v2 import verdict
from prepare_v3 import ROOT, DATA, protect_baseline
from run_v3 import ART, POLICIES

STEM = 'ECG_Trust_Research_V3_RU'
TESTS = [('internal', 'Новые PTB пациенты'), ('external', 'CPSC2018')]


def findings(summary):
    rows = [['Тест', 'MAE V2, мВ', 'MAE V3, мВ', 'Изменение']]
    paragraphs = []
    for split, title in TESTS:
        result = summary[split]
        before, after = result['policies']['v2'], result['policies']['system']
        rows.append([title, number(before['mean_mae'], 6), number(after['mean_mae'], 6),
                     f'{(after["mean_mae"] / before["mean_mae"] - 1) * 100:+.2f}%'])
        paragraphs.append(('p', f'{title}, реконструкция: {verdict(result["bootstrap"]["reconstruction"])}. '
                           f'Полная система при одинаковых 80% принятия: {verdict(result["bootstrap"]["full_system_80"])}.'))
    return [('h', 'Что изменилось относительно V2'),
            ('table', ('Ошибка скрытого участка: отрицательное изменение лучше', rows)), *paragraphs,
            ('p', 'Меньшая MAE цифрового сигнала не доказывает более точной диагностики. '
             'Улучшение и ухудшение показываются отдельно для каждого теста; V2 не заменяется автоматически.')]


def plots(summary, frames):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'figure.dpi': 140})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (split, title) in zip(axes, TESTS):
        stats = summary[split]
        values = [stats['policies'][p]['mean_mae'] for p in ['v2', 'system']]
        ci = np.array([stats['bootstrap'][p]['ci95'] for p in ['baseline_mae', 'system_mae']])
        ax.bar([0, 1], values, color=['#7b8f9c', '#176f61'])
        ax.errorbar([0, 1], values, yerr=[np.maximum(0, np.array(values) - ci[:, 0]),
                    np.maximum(0, ci[:, 1] - np.array(values))], fmt='none', color='black', capsize=4)
        ax.set(xticks=[0, 1], xticklabels=['V2', 'V3'], ylabel='MAE, мВ', title=title)
    fig.tight_layout()
    fig.savefig(ART / 'v3_reconstruction.png')
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, (split, title) in zip(axes, TESTS):
        frame = frames[split]
        coverage = np.linspace(.2, 1, 17)
        for policy, (method, score) in POLICIES.items():
            order = np.lexsort((frame.tie_break.to_numpy(), frame[score].to_numpy()))
            values = [frame[f'{method}_mae'].to_numpy()[order[:int(np.ceil(c * len(frame)))]].mean() for c in coverage]
            ax.plot(coverage, values, label={'v2': 'V2', 'score_only': 'Новый score / V2', 'system': 'V3'}[policy])
        ax.set(xlabel='Доля принятых сценариев', ylabel='MAE принятых, мВ', title=title)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ART / 'v3_risk_coverage.png')
    plt.close(fig)


def content(summary, provenance):
    blocks = [('title', 'ECG Trust V3'), ('subtitle', 'Следующий цикл обучения\nи проверка на новых PTB и CPSC2018')]
    h = lambda text: blocks.append(('h', text))
    p = lambda text: blocks.append(('p', text))
    table = lambda caption, rows: blocks.append(('table', (caption, rows)))
    p('Выполненный вычислительный эксперимент по согласованному PROTOCOL_V3.md, seed 20261015. '
      'Исходные модели, результаты, отчёты V1/V2 и архив V2 сохранены. Это исследование восстановления '
      'сигнала и обнаружения крупных ошибок, не диагностика заболеваний, клиническая валидация или SOTA.')
    blocks.extend(findings(summary))
    h('1. Что именно обучалось')
    p('Оценка ошибки обучена на 4 000 ЭКГ / 72 000 искусственных пропусков вместо V2 1 600 / 28 800. '
      'Добавлены 2 400 новых PTB пациентов; прежние 1 000 PTB и 600 Georgia risk-записей повторно используются '
      'только для обучения. Все прежние validation/calibration/test записи исключены из новых ролей.')
    table('Непересекающиеся роли V3', [['Роль', 'ЭКГ', 'Сценарии'],
        ['Обучение: 3 400 PTB + 600 Georgia', 4000, 72000], ['Новые PTB validation', 300, 5400],
        ['Другие новые PTB calibration', 300, 5400], ['Новые PTB internal test', 500, 9000],
        ['CPSC2018 external test', 200, 3600], ['Всего', 5300, 95400]])
    p('PTB: одна запись с минимальным ecg_id на patient_id, официальные folds 1–8 для новых training '
      'пациентов, fold 9 для раздельных validation/calibration и fold 10 для теста. Всего выбраны 3 500 '
      'новых PTB и 200 CPSC, то есть 3 700 новых записей. Прежние CSN и LUDB не переоцениваются '
      'как независимые тесты V3. Популяционные коэффициенты ridge остаются фиксированными с V1.')
    p(f'Все выбранные новые raw-файлы проверены по SHA256. Аудит {provenance["audited_unique_records"]} '
      f'прежних/новых ЭКГ: точных и нормализованных дублей нет. Коротких CPSC исключено '
      f'{sum(r["reason"] == "Shorter than ten seconds" for r in provenance["exclusions"])}, '
      f'повторных сигналов — {sum(r["reason"] == "Duplicate signal" for r in provenance["exclusions"])}. '
      'Дубли удалены по согласованной до обучения поправке PROTOCOL_V3_AMENDMENT_01.md; '
      'исходный состав и raw сохранены. Отбор — первые 200 подходящих уникальных записей '
      'в фиксированной перестановке полного manifest из 6 877 '
      'заголовков CPSC2018; CPSC-Extra не смешивается с ним. Использованы первые 5 000 отсчётов при '
      '500 Hz, обрезанные до антиалиасингового resample_poly(1,5). Хешируется целиком исходный MAT-файл.')
    p('У CPSC и Georgia публичный record ID не доказывает независимость людей. Georgia используется '
      'только для обучения; внешний bootstrap CPSC кластеризуется по записи, не по установленному '
      'patient ID. Отсутствие waveform-дублей также не доказывает отсутствие общих пациентов.')
    h('2. Выбор только по validation')
    name, radius, penalty = summary['selection']['selected_reconstruction']
    p(f'Выбрана реконструкция {name}: радиус ±{radius} отсчётов (±{radius * 10} мс), множитель ridge '
      f'{penalty}. Сетка: V2 ±2 / 0.01 и четыре кандидата ±4/±8 / 0.01/0.1. '
      'Критерий — средняя validation MAE; при равенстве предпочтителен более простой вариант.')
    table('Все validation-результаты реконструкции', [['Кандидат', 'MAE, мВ']] + [
        [key, number(value, 6)] for key, value in summary['selection']['reconstruction_validation_mae'].items()])
    p('Метод офлайн: 10 с при 100 Hz, mV; 11 синхронных исправных отведений, один пропуск V1–V6 '
      '0.2/0.5/1.0 с, отступы ≥0.5 с. Целевое отведение удалено из design до временных смещений. '
      'Fit использует только наблюдаемый target вне пропуска и буфера 0.1 с; padded-края исключены, '
      'intercept не штрафуется. Все измеренные значения сохраняются точно. Будущие отсчёты используются.')
    for key, label in [('score_only', 'Новый score для неизменной V2'), ('system_risk', 'Score полной V3')]:
        choice = summary['selection'][key]
        params = choice['candidates'][choice['selected_index']]
        p(f'{label}: цель {params["target"]}, {params["max_iter"]} итераций, лимит листьев {params["max_leaf_nodes"]}. '
          f'Validation MAE при 80% принятия {number(params["validation_selected_80_mae"], 6)} мВ. '
          'Выбор из шести заранее заданных вариантов: log/raw MAE × 300/15, 600/15, 600/31; '
          'HistGradientBoostingRegressor, learning_rate 0.05, min_samples_leaf 30, L2 1, early_stopping=False.')
    p('Те же 15 наблюдаемых признаков V2; скрытая истина доступна только как training target и для '
      'оценки ошибки, но не при inference. log = log(1 + MAE/0.01), mae = непосредственно MAE в mV. '
      'Цель и обратное преобразование записаны в bundle. Score не вероятность болезни и не '
      'гарантированная верхняя граница; обратная log-цель не даёт несмещённую арифметическую ожидаемую MAE.')
    p('Новый score при неизменной V2-реконструкции отделяет изменение контроля ошибки от изменения '
      'реконструкции. Эффект дополнительных данных не изолирован от смены масок, цели и параметров. '
      'Новые пороги — квантили отдельной calibration при 50%/80%; V2 сохраняет прежние пороги. '
      'Модели, цели, параметры, пороги, исходники и данные заморожены до тестов в frozen_before_test.json.')
    h('3. Новые тестовые результаты')
    table('Ошибка реконструкции и ретроспективного отбора', [['Тест / система', 'MAE', 'RMSE', 'MAE при 80%']] + [
        [f'{title} / {policy}', number(stats['mean_mae'], 6), number(stats['mean_rmse'], 6), number(stats['selected_80_mae'], 6)]
        for split, title in TESTS for policy, stats in summary[split]['policies'].items()])
    p('Все ошибки в mV; сценарии имеют одинаковый вес независимо от длительности пропуска. '
      'score_only — новый контроль ошибки при прежней V2-реконструкции, system — полная V3.')
    blocks.append(('image', (ART / 'v3_reconstruction.png', 'Средняя MAE и 95% кластерные ДИ.')))
    blocks.append(('image', (ART / 'v3_risk_coverage.png', 'Ранжирование при одинаковой доле принятия, не рабочий порог.')))
    table('Парные разности V3 минус V2: отрицательная лучше', [['Тест / сравнение', 'Разность, мВ', '95% ДИ, мВ']] + [
        [f'{title} / {label}', number(result['estimate'], 6), f'[{number(result["ci95"][0], 6)}; {number(result["ci95"][1], 6)}]']
        for split, title in TESTS for key, label in [('reconstruction', 'Реконструкция'),
        ('risk_training_only_80', 'Только score, 80%'), ('full_system_80', 'Полная V3, 80%')]
        for result in [summary[split]['bootstrap'][key]]])
    for split, title in TESTS:
        p(f'{title}, только новый score: {verdict(summary[split]["bootstrap"]["risk_training_only_80"])}.')
    p('Парный percentile cluster bootstrap, 1 000 повторов; все 18 масок записи вместе. PTB: одна '
      'запись на пациента; CPSC: независимость пациентов не установлена. ДИ условны на фиксированной '
      'модели; повторное обучение с разными seeds и поправка на множественные endpoints не выполнялись.')
    h('4. Рабочий порог и accuracy')
    table('Детектор MAE > 0.1 mV: описательные показатели', [['Тест / система', 'AUROC', 'AUPRC', 'Крупных ошибок']] + [
        [f'{title} / {policy}', number(stats['auroc']), number(stats['auprc']), percent(stats['large_error_prevalence'])]
        for split, title in TESTS for policy, stats in summary[split]['policies'].items()])
    table('Фиксированный nominal-80% порог', [['Тест / система', 'Порог', 'Принято', 'MAE принятых', 'Пропущено крупных']] + [
        [f'{title} / {policy}', number(stats['threshold'], 6), percent(stats['fixed_coverage']),
         number(stats['fixed_accepted_mae'], 6), percent(stats['missed_large_error_fraction'])]
        for split, title in TESTS for policy, stats in summary[split]['policies'].items()])
    table('Accuracy предупреждений, не диагнозов', [['Тест / система', 'Accuracy', 'Balanced accuracy', 'Всегда принимать']] + [
        [f'{title} / {policy}', percent(stats['accuracy']), percent(stats['balanced_accuracy']), percent(stats['always_accept_accuracy'])]
        for split, title in TESTS for policy, stats in summary[split]['policies'].items()])
    table('Матрица предупреждений', [['Тест / система', 'TN', 'FP', 'FN', 'TP']] + [
        [f'{title} / {policy}'] + stats['tn_fp_fn_tp'] for split, title in TESTS
        for policy, stats in summary[split]['policies'].items()])
    p('Positive = MAE > 0.1 mV, отказ по score = positive prediction. TN — правильное принятие, '
      'FP — лишний отказ, FN — крупная ошибка без предупреждения, TP — обнаруженная крупная ошибка. '
      'Accuracy без majority baseline может вводить в заблуждение. Событие system меняется вместе '
      'с реконструкцией; прямое сравнение детекторов на неизменном событии — v2 против score_only. '
      'Изменения accuracy/AUROC описательные, без ДИ. Порог не выбирался для максимизации accuracy.')
    p('Обычная accuracy полной V3 ниже V2 на обоих новых тестах; универсальное улучшение контроля '
      'ошибок не установлено. Улучшение selective MAE не отменяет лишних отказов и оставшихся крупных '
      'ошибок среди принятых. Подробные правила применения и пример — MODEL_CARD_V3.md.')
    h('5. Воспроизведение и границы')
    p(f'Локальный CPU, BLAS/OpenMP 1 поток, без GPU; runner {summary["runtime"]["total_seconds"] / 60:.2f} мин, '
      f'Python {summary["runtime"]["python"]}. Время относится только к успешному повторному запуску, '
      'без загрузки и отменённой первой попытки. '
      'Перед запуском удалены только разрешённые пользователем кэши (4.73 GB), зависимости и данные '
      'не удалялись. Для нестабильного startup использован изолированный -S запуск, описанный в QUALITY_NOTES_V3.md.')
    p('Первая попытка прервана перезапуском сервера до fit; перед повторной добавлены checkpoints '
      'каждые 100 ЭКГ без изменения протокола. При сборке отчёта обнаружено неточное повторное чтение '
      'float64 из CSV: исправлен только reader проверки/отчёта на float_precision="round_trip". '
      'Модель, пороги, все исходные CSV и summary.json сохранили SHA256; допуски проверки не ослаблены. '
      'Независимо пересчитаны SHA256 16 803 raw-файлов и все 10 bootstrap-интервалов.')
    blocks.append(('code', '.\\.venv\\Scripts\\python.exe verify_v3.py\n.\\.venv\\Scripts\\python.exe make_report_v3.py\n'
                   '.\\.venv\\Scripts\\python.exe -m pytest -q'))
    p('Для нового полного воспроизведения нужны исходные prepared-данные V1/V2, затем prepare_v3.py '
      'и run_v3.py в отдельной рабочей копии. Runner отказывается перезаписывать замороженный V3. '
      'Portable V3 ZIP содержит модели, все CSV, происхождение, лицензии, отчёт и 16 demo-ЭКГ; '
      'полные raw/prepared, .venv, .git и прежний ZIP исключены. Приложение Streamlit остаётся V1. '
      'V3 доступна через ecg_v3.predict_v3; загружать только доверенный локальный joblib.')
    p('Не проверены клиническая безопасность, диагностика, ST/QRS/QT, SOTA, реальные аппаратные '
      'пропуски, другие устройства и одновременная потеря нескольких отведений. Более низкая средняя '
      'ошибка допускает плохие отдельные случаи. Clean install и Word layout не подтверждаются этим отчётом.')
    h('6. Источники и лицензии')
    p('PTB-XL v1.0.3: Wagner et al., PhysioNet, DOI 10.13026/kfzx-aw45; Scientific Data 7, 154 (2020), '
      'DOI 10.1038/s41597-020-0495-6. CC BY 4.0. Новые файлы — официальный S3 PhysioNet; SHA256 '
      'совпадают с прежним mirror manifest и официальным manifest.')
    p('CPSC2018 и Georgia: Perez Alday et al., Classification of 12-lead ECGs, Challenge 2020 v1.0.2, '
      'PhysioNet (2022), DOI 10.13026/dvyd-kd57; Physiological Measurement (2020), '
      'DOI 10.1088/1361-6579/abc960. https://physionet.org/content/challenge-2020/1.0.2/. '
      'Файлы Challenge — CC BY 4.0. Demo V3: первые 8 PTB и 8 CPSC выбранных тестов, '
      'float32/mV, 100 Hz; CPSC обрезана до 10 с до фильтрации. Атрибуция — DATA_LICENSES.md. '
      'Прежняя LUDB в demo V2 сохраняет ODC Attribution 1.0; весь смешанный архив не имеет единой '
      'лицензии данных. Авторы источников не одобряли проект; анализ и текст подготовлены с помощью AI.')
    return blocks


def main():
    from verify_v3 import main as verify_results, read_cases
    verify_results()
    summary = json.loads((ART / 'summary.json').read_text(encoding='utf-8'))
    provenance = json.loads((DATA / 'provenance.json').read_text(encoding='utf-8'))
    frames = {split: read_cases(split) for split, _ in TESTS}
    plots(summary, frames)
    render(content(summary, provenance), stem=STEM)
    markdown = ROOT / 'reports' / f'{STEM}.md'
    text = markdown.read_text(encoding='utf-8')
    for name in ['v3_reconstruction.png', 'v3_risk_coverage.png']:
        text = text.replace(f'../artifacts/{name}', f'../artifacts/v3/{name}')
    markdown.write_text(text, encoding='utf-8')
    protect_baseline()
    print(f'Generated reports/{STEM}.pdf, .docx, .md; V1/V2 reports preserved.')


if __name__ == '__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
