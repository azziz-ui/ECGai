"""A short Russian presentation of measured findings and model evolution."""
import json

from make_report import render, number, percent
from make_report_v2 import verdict
from prepare_v2 import ROOT, protect_original
from run_v2 import ART

STEM = 'ECG_Trust_Findings_V2_RU'


def findings(summary):
    name, radius, penalty = summary['selection']['selected_reconstruction']
    choice = summary['selection']['system_risk']
    params = choice['candidates'][choice['selected_index']]
    blocks = [('title', 'ECG Trust: итоги V2'), ('subtitle', 'Что найдено и как развилась модель')]
    p = lambda text: blocks.append(('p', text))
    h = lambda text: blocks.append(('h', text))
    table = lambda title, rows: blocks.append(('table', (title, rows)))
    p('Завершённый вычислительный пилот на открытых ЭКГ. Задача — восстановить потерянный участок '
      'и предупредить о вероятной большой ошибке. Это не модель диагностики заболеваний.')
    h('1. Как изменилась система')
    table('От первой версии к V2', [['Компонент', 'V1', 'V2'],
        ['Обучение оценки ошибки', '400 ЭКГ / 7 200 сценариев',
         f'{summary["training_records"]:,} ЭКГ / {summary["training_cases"]:,} сценариев'.replace(',', ' ')],
        ['Источник обучения score', 'PTB-XL', 'PTB-XL + 600 Georgia'],
        ['Локальная реконструкция', '11 каналов только в момент t',
         f'{name}: радиус ±{radius} отсчёта, {11 * (2 * radius + 1)} входных значений'],
        ['ML-модель контроля ошибки', 'Бустинг: 100 итераций, 7 листьев',
         f'Бустинг: {params["max_iter"]} итераций, {params["max_leaf_nodes"]} листьев'],
        ['Признаки нового score', '12 наблюдаемых признаков', '15' if radius else '12'],
        ['Новые проверки', 'Прежние PTB и CSN тесты', '300 новых PTB пациентов + 200 LUDB']])
    p(f'При 100 Hz выбранный радиус соответствует ±{radius * 10} мс; ridge-множитель {penalty}. '
      'Локальные коэффициенты подгоняются по доступной части каждой записи. Бустинг реально обучен '
      'на ошибках 28 800 искусственных пропусков. Это две разные части системы, не новая нейронная сеть.')
    h('2. Что получилось на новых тестах')
    rows = [['Тест', 'MAE V1 → V2, мВ', 'Изменение MAE', 'MAE при 80% V1 → V2, мВ']]
    for split, title in [('internal', 'Новые PTB пациенты'), ('external', 'LUDB')]:
        result = summary[split]
        old, new = result['policies']['old'], result['policies']['system']
        change = (new['mean_mae'] / old['mean_mae'] - 1) * 100
        rows.append([title, f'{number(old["mean_mae"], 6)} → {number(new["mean_mae"], 6)}',
                     f'{change:+.2f}%',
                     f'{number(old["selected_80_mae"], 6)} → {number(new["selected_80_mae"], 6)}'])
    table('Меньшая MAE лучше; минус означает снижение ошибки', rows)
    for split, title in [('internal', 'PTB'), ('external', 'LUDB')]:
        result = summary[split]
        p(f'{title}: реконструкция — {verdict(result["bootstrap"]["reconstruction"])}. '
          f'Полная система при 80% принятия — {verdict(result["bootstrap"]["full_system_80"])}. '
          f'Только переобучение score при прежнем local ridge — '
          f'{verdict(result["bootstrap"]["risk_training_only_80"])}.')
    h('3. Находки, которые важно не перепутать')
    p('Все системы сравниваются на одних новых записях и масках. 80% в таблице — одинаковая '
      'ретроспективная доля принятия, а не гарантированное поведение рабочего порога. '
      'Validation выбирала параметры, calibration — пороги; новые тесты не использовались для настройки.')
    p('Расширение данных и усложнение модели не обязаны улучшать каждый компонент. Сравнение нового '
      'score со старым при неизменном local ridge отдельно показывает, стало ли лучше ранжирование '
      'ошибок. Вклад именно Georgia не изолирован: отдельный запуск «без Georgia» не проводился.')
    table('Честное сравнение score на одной и той же local-ridge ошибке',
        [['Тест', 'Accuracy старого → нового', 'Balanced старого → нового', 'AUROC старого → нового']] + [
            [title, f'{percent(old["accuracy"])} → {percent(new["accuracy"])}',
             f'{percent(old["balanced_accuracy"])} → {percent(new["balanced_accuracy"])}',
             f'{number(old["auroc"])} → {number(new["auroc"])}']
            for split, title in [('internal', 'PTB'), ('external', 'LUDB')]
            for old, new in [(summary[split]['policies']['old'], summary[split]['policies']['expanded_local'])]])
    table('Контроль ошибки V2 при фиксированном пороге',
        [['Тест', 'AUROC', 'Accuracy / balanced', 'Всегда принимать', 'Фактически принято']] + [
            [title, number(stats['auroc']), f'{percent(stats["accuracy"])} / {percent(stats["balanced_accuracy"])}',
             percent(stats['always_accept_accuracy']), percent(stats['fixed_coverage'])]
            for split, title in [('internal', 'PTB'), ('external', 'LUDB')]
            for stats in [summary[split]['policies']['system']]])
    p('Accuracy здесь относится к предупреждению о MAE > 0.1 мВ, не к диагнозам. Правило «принимать '
      'всё» часто имеет высокий процент правильных ответов из-за редкости больших ошибок, но '
      'не обнаруживает ни одной из них. При изменении реконструкции меняется и частота этого события; '
      'сравнивать детекторы напрямую корректнее на одной и той же local-ridge ошибке.')
    p('Изменения accuracy и AUROC описательные: доверительные интервалы для этих изменений не '
      f'рассчитывались. На LUDB рабочий порог V2 nominal 80% фактически принимает '
      f'{percent(summary["external"]["policies"]["system"]["fixed_coverage"])} сценариев: '
      'калибровка по PTB не гарантирует ту же долю принятия на другом источнике.')
    h('4. Что готово и где это лежит')
    p('Модель — artifacts/v2/models.joblib; полный отчёт — reports/ECG_Trust_Research_V2_RU.pdf '
      '(также Word/Markdown). Результаты, пороги и состав выборок сохранены; verify_v2.py проверяет '
      '45 000 сценариев и 16 demo-ЭКГ, включая отсутствие утечки скрытого эталона.')
    p('Исходный Streamlit-прототип остаётся V1. V2 применяется программно через ecg_v2.predict_v2; '
      'поддерживает только один пропуск V1–V6 длиной 0.2/0.5/1.0 с с 11 исправными синхронными '
      'каналами, 100 Hz, физические мВ, офлайн-обработку. Измеренные отсчёты не изменяются.')
    p('Клиническая безопасность, точность диагностики, ST/QRS/QT и сравнение с нейронными '
      'реконструкторами не проверены. Пропуски искусственные; среднее улучшение не гарантирует '
      'качества каждого участка. Лицензии: LUDB — ODC Attribution 1.0, PTB/Georgia — CC BY 4.0; '
      'DATA_LICENSES.md.')
    return blocks


def main():
    summary = json.loads((ART / 'summary.json').read_text(encoding='utf-8'))
    if summary['training_cases'] != 28800:
        raise ValueError('Unexpected experiment; findings generation stopped')
    render(findings(summary), stem=STEM)
    protect_original()
    print(f'Generated reports/{STEM}.pdf, .docx, .md.')


if __name__ == '__main__':
    main()
