"""Generate a Russian research report from executed results, never from invented numbers."""
from datetime import date
from html import escape
from pathlib import Path
import json

from docx import Document
from docx.shared import Inches, Pt
import matplotlib
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                               Image, PageBreak, KeepTogether, Preformatted)

from ecg_core import FEATURES
from run_experiment import MODELS, SCORES, LABELS

ROOT = Path(__file__).resolve().parent
ART = ROOT / 'artifacts'
REPORTS = ROOT / 'reports'


def number(value, digits=4):
    return 'н/д' if value is None else f'{value:.{digits}f}'


def comparative_verdict(result):
    low, high = result['ci95']
    if high < 0:
        return 'MAE обученного отбора ниже MAE отбора по наблюдаемому остатку'
    if low > 0:
        return 'MAE обученного отбора выше MAE отбора по наблюдаемому остатку'
    return 'убедительное отличие от отбора по наблюдаемому остатку не установлено'


def percent(value):
    return 'н/д' if value is None else f'{value * 100:.1f}%'


def content(summary, frames, provenance):
    blocks = []
    h = lambda text: blocks.append(('h', text))
    p = lambda text: blocks.append(('p', text))
    table = lambda caption, rows: blocks.append(('table', (caption, rows)))
    image = lambda filename, caption: blocks.append(('image', (ART / filename, caption)))
    internal, external = summary['internal'], summary['external']
    diff_i = internal['bootstrap']['learned_minus_residual_80']
    diff_e = external['bootstrap']['learned_minus_residual_80']
    blocks.append(('title', 'ECG Trust'))
    blocks.append(('subtitle', 'Надёжность восстановления фрагментов ЭКГ:\nселективный отбор и внешняя проверка'))
    p('Завершённое вычислительное пилотное исследование на открытых данных. '
      'Отчёт сопровождается исходным кодом, проверяемыми результатами и интерактивным прототипом.')
    p(f'Сформирован: {date.today().isoformat()}. Протокол: PROTOCOL.md, seed 20261011. '
      'Исследование не рецензировалось; клиническое применение не проверялось.')
    p('Авторы датасетов указаны в списке источников. Проект не представляет их работу и не предполагает их одобрения. '
      'Код, анализ и текст подготовлены с помощью AI; результаты получены выполнением кода на реальных ЭКГ. '
      'Человеческое авторство, учреждение и новое этическое одобрение не заявляются.')
    blocks.append(('break', None))
    h('Аннотация')
    p('Цель — проверить, позволяет ли оценка ошибки по доступному сигналу отбраковывать неудачные восстановления '
      'лучше простых эвристик, и сохраняется ли этот эффект на другом источнике ЭКГ. '
      'Использованы 2 300 записей PTB-XL и 300 записей Chapman–Shaoxing–Ningbo (CSN). '
      'Для каждой записи тестов и обучения риска созданы 18 независимых задач с пропуском одного фрагмента '
      'V1–V6 длиной 0.2, 0.5 или 1.0 с. Остальные 11 отведений доступны. '
      'Сравнивались заполнение нулём, интерполяция, популяционная и локальная ridge-регрессии. '
      'Градиентный бустинг оценивал ошибку локального восстановления без доступа к скрытой истине.')
    p(f'Средняя MAE локального ridge составила {number(internal["models"]["local_ridge"]["mae"])} мВ '
      f'на внутреннем тесте и {number(external["models"]["local_ridge"]["mae"])} мВ на внешнем. '
      f'При ретроспективном сохранении 80% сценариев разность MAE «обученная оценка минус наблюдаемый остаток» '
      f'составила {number(diff_i["estimate"])} мВ внутри PTB-XL '
      f'(95% ДИ {number(diff_i["ci95"][0])}; {number(diff_i["ci95"][1])}) и '
      f'{number(diff_e["estimate"])} мВ на CSN '
      f'(95% ДИ {number(diff_e["ci95"][0])}; {number(diff_e["ci95"][1])}).')
    p('Вывод ограничен ошибкой цифрового сигнала при искусственных пропусках. '
      'Принятие по порогу не означает, что участок клинически безопасен. '
      'Работа даёт воспроизводимый сравнительный эксперимент, а не доказательство научного приоритета.')
    p('Ключевые слова: ЭКГ, восстановление сигнала, пропуски, селективное предсказание, оценка риска ошибки, внешний тест.')
    h('1. Постановка проблемы')
    p('При оцифровке архивной ЭКГ или временной потере контакта электрода часть сигнала может отсутствовать. '
      'Восстановление делает запись формально полной, но вносит значения, которые не были измерены. '
      'Правдоподобная форма не гарантирует правильного восстановления короткого события. '
      'Средняя ошибка по всей записи также может быть низкой, если пропуск мал относительно десяти секунд.')
    p('Практический исследовательский сценарий — офлайн-обработка записи с частично повреждённым грудным отведением. '
      'Нужны одновременно сохранение оригинальных измерений, явное выделение восстановленного участка '
      'и возможность отказаться от его использования. Предполагаемый пользователь — исследователь или специалист, '
      'проверяющий восстановление. Потребность не подтверждена интервью с врачами.')
    p('Основной вопрос: снижает ли обучаемый score MAE принятых восстановлений относительно остатка локального '
      'ridge на доступных отсчётах при одинаковом объёме принятия? Вторая проверка — перенос фиксированного '
      'порога с PTB-XL на CSN. Нулевая гипотеза допускает отсутствие преимущества обучаемого отбора.')
    h('2. Связанные работы и границы новизны')
    p('ImputeECG [5] — маскируемый Transformer для дополнения 12-отведённой ЭКГ с сохранением наблюдаемых '
      'отсчётов. Авторы оценивают сигнал, морфологию и downstream-задачи; необходимость оценки неопределённости '
      'и disease-specific safety указана среди дальнейших направлений. Это препринт 2026 года. '
      'Его опубликованные числа не используются как результаты нашего эксперимента.')
    p('ECGrecover [6] исследует восстановление фрагментов и целых отведений с помощью U-Net и оценивает '
      'сигнал и характеристики волн. TolerantECG [7] изучает устойчивость представлений и анализа к шуму '
      'и произвольному набору доступных отведений. Поэтому восстановление и устойчивость к пропускам '
      'сами по себе не являются новой постановкой.')
    p('Особенно близкая работа Nakanishi, Kubota и Hirata [8] использует MC dropout для оценки '
      'неопределённости восстановления нескольких отведений из Lead I. Авторы отмечают необходимость '
      'внешней проверки и более надёжной калибровки. Следовательно, утверждение «впервые оцениваем '
      'неопределённость восстановления ЭКГ» было бы неверным.')
    p('Risk–coverage подход связан с selective prediction [9]. Наш вклад — конкретный воспроизводимый '
      'пилот: сравнение дешёвых observable-only индикаторов, обученного score и переноса фиксированных '
      'порогов в сценарии локального пропуска. Нет новой архитектуры, теоремы о безопасности, '
      'гарантированных интервалов или исчерпывающего systematic review. '
      'SOTA-сравнение не заявляется: опубликованные модели не запускались.')
    h('3. Данные, происхождение и разделение')
    p('PTB-XL v1.0.3 [1, 2] содержит 21 799 десятисекундных 12-отведённых записей от 18 869 пациентов. '
      'Использована версия records100 в физических мВ. Сначала оставлялась одна запись с минимальным '
      'ecg_id на patient_id, затем выполнялась случайная выборка без возвращения внутри официальных '
      'patient-wise folds. Такое ограничение предотвращает неодинаковый вес пациентов с несколькими записями, '
      'но исследование относится к этой подвыборке, а не ко всему PTB-XL.')
    table('Таблица 1. Состав данных и назначение выборок', [
        ['Источник / роль', 'Folds', 'Записи', 'Сценарии'],
        ['PTB: обучение общего ridge', '1–6', '1 200', 'Полные сигналы'],
        ['PTB: обучение оценки риска', '7–8', '400', '7 200'],
        ['PTB: калибровка порогов', '9', '300', '5 400'],
        ['PTB: внутренний тест', '10', '400', '7 200'],
        ['CSN: внешний тест', 'Независимый источник', '300', '5 400'],
        ['Итого', 'Непересекающиеся роли', '2 600', '25 200'],
    ])
    p('CSN v1.0.0 [3, 4] описан авторами как 45 152 записи пациентов, 500 Hz. '
      '300 записей отобраны случайно без возвращения из списка исходного SHA256 manifest. '
      'Сигнал преобразован к 100 Hz методом scipy.signal.resample_poly с антиалиасингом. '
      'Маски применяются после ресэмплинга: этот эксперимент изучает пропуски цифрового 100 Hz сигнала, '
      'а не физическую потерю отсчётов до фильтрации. Исследование не разрешает делать выводы о '
      'высокочастотных деталях и точных интервалах QRS/QT.')
    p('Проверяются порядок отведений, единицы mV, частота, размер 1000 × 12 и конечность каждого значения. '
      'Диагнозы, возраст и пол не используются как признаки модели. Равенство пациентов между PTB-ролями '
      'исключено по идентификатору; независимость внешнего источника следует из происхождения данных. '
      'Отсутствие одинаковых сигналов дополнительно проверено по хешам, но это не доказывает отсутствия '
      'межисточникового совпадения пациентов.')
    p(f'Технические исключения после валидации: {len(provenance["exclusions"])}. '
      f'Точные дубли среди выбранных сигналов: {provenance["exact_duplicate_signals"]}. '
      'Состав выборок хранится в data/*selection.csv, контрольные суммы — в data/*checksums.csv. '
      'Первая попытка прямой загрузки PhysioNet завершалась тайм-аутом, поэтому использованы '
      'публичные неофициальные зеркала Hugging Face с закреплёнными ревизиями.')
    p('ZIP внешнего зеркала содержит две частично перекрывающиеся сохранённые копии сайта. '
      'Загрузчик объединяет их индексы, но выбирает записи из исходного manifest, а не из первой неполной папки. '
      'Все 600 выбранных файлов проходят проверку SHA256. Manifest получен из закреплённого зеркала; '
      'хеш PTB-метаданных отдельно сверен с официальным PhysioNet listing. '
      'Это защищает от неполной загрузки, но не является независимым аудитом всего зеркала.')
    h('4. Методика')
    p('Протокол и размеры выборок записаны до просмотра тестовых результатов. Никакого выбора '
      'гиперпараметров на внутреннем или внешнем тесте не выполняется. Seed = 20261011; '
      'seed каждой маски выводится из SHA256(seed, split, record, lead, length). '
      'Каждый сценарий начинается с полной записи независимо от остальных масок.')
    p('В одном из V1–V6 удаляется один непрерывный интервал 20, 50 или 100 отсчётов. '
      'Начало равномерно выбирается с отступом не менее 0.5 с от границ записи. '
      'Модель получает NaN на скрытых отсчётах; эталон хранится отдельно. '
      'На каждую запись приходится 6 × 3 = 18 сценариев. '
      'Не моделируются одновременная потеря нескольких отведений, полностью отсутствующее отведение, '
      'выбор пропуска по патологии, OCR и клинические артефакты.')
    table('Таблица 2. Сравниваемые способы реконструкции', [
        ['Метод', 'Доступная информация', 'Правило'],
        ['Нулевое заполнение', 'Маска', 'Ноль внутри пропуска; контроль, не клинический «нет реконструкции»'],
        ['Интерполяция', 'Два края целевого отведения', 'Прямая между отсчётом до и после пропуска'],
        ['Популяционный ridge', '11 других отведений', 'Общие коэффициенты на 1 200 обучающих пациентах'],
        ['Локальный ridge', '11 отведений и наблюдаемая часть целевого', 'Коэффициенты по той же записи вне пропуска и буфера'],
    ])
    p('Для ridge используется линейная модель y(t) = β₀ + Σ βⱼ xⱼ(t) по другим 11 отведениям. '
      'Коэффициенты минимизируют сумму квадратов остатков плюс λΣβⱼ²; intercept не штрафуется. '
      'λ = 0.001 × среднее диагонали XᵀX для 11 slope-признаков. '
      'В локальном варианте из подгонки исключены пропуск и 0.1 с с обеих сторон. '
      'Используются доступные отсчёты до и после пропуска: это офлайн-метод, не причинный онлайн-алгоритм. '
      'Все исходные наблюдаемые значения сохраняются точно; это проверяется для каждого сценария.')
    p('Оценка риска обучается только для local ridge. Её цель — log(1 + MAE/0.01) на скрытом участке '
      'обучающих сценариев. HistGradientBoostingRegressor: 100 итераций, 7 листьев, '
      'min_samples_leaf 30, learning_rate 0.05, L2 1, early_stopping=False. '
      'Обратное преобразование 0.01 × (exp(score) − 1), ограниченное снизу нулём, даёт положительный '
      'индекс ошибки. Из-за логарифмической цели это не несмещённая оценка арифметической средней MAE '
      'и не прогноз вероятности опасного события.')
    p('Используются 12 наблюдаемых признаков: длина пропуска, индекс отведения, MAE и 95-й перцентиль '
      'остатка local ridge на доступных отсчётах, расхождения local/global и local/interpolation '
      'в пропуске, стандартное отклонение и размах прогноза, скачок на границе, стандартное '
      'отклонение наблюдаемого target, RMS других отведений внутри пропуска и RMS их разностей по времени. '
      'Ни скрытые отсчёты target, ни диагнозы не входят в эти признаки.')
    p('Сравниваются четыре score: длина пропуска, наблюдаемый остаток local ridge, расхождение '
      'global/local и обученная оценка. Меньшее значение означает приоритет принятия. '
      'При равных score для ретроспективной кривой используется фиксированный случайный tie-break, '
      'независимый от истинной ошибки. Дополнительно показан oracle, использующий истинную ошибку: '
      'это недоступная модели нижняя граница, а не работающий метод.')
    p('Есть два разных режима оценки. (1) Ранжирование с сохранением ровно 50%/80% тестовых сценариев '
      'позволяет сравнить качество score, но требует видеть весь пул теста. (2) Рабочий порог '
      'выбирается один раз как квантиль score на fold 9 и применяется без подстройки к каждому тесту. '
      'Порог не использует ошибку теста. При дискретном score равенство порогу принимается целиком; '
      'поэтому nominal 80% для длины пропуска может означать 100% принятия.')
    h('5. Метрики и статистический анализ')
    p('Основной endpoint — MAE только в исходно скрытом участке: среднее |ŷ − y| по его отсчётам. '
      'Затем значения усредняются по сценариям с одинаковым весом. Это не sample-weighted MAE: '
      'пропуск 1 с имеет тот же вес, что пропуск 0.2 с. '
      'Дополнительные показатели — средняя по сценариям RMSE, 95-й перцентиль абсолютной ошибки '
      'внутри сценария и |размах прогноза − размах эталона|. '
      'Размах служит грубым амплитудным индикатором; он не измеряет ST-сегмент или длительность QRS.')
    p('Селективный риск — средняя MAE принятых local-ridge восстановлений. '
      'Основное парное сравнение — обученный score против наблюдаемого остатка при 80% принятия. '
      '95% ДИ получены percentile cluster bootstrap, 1 000 повторов: выбираются пациенты/записи '
      'с возвращением вместе со всеми 18 масками, а оба способа отбора вычисляются на одной resample-выборке. '
      'Отрицательная разность означает преимущество обученного score.')
    p('Дополнительно оценивается AUROC обнаружения MAE > 0.1 мВ и чувствительность результата '
      'к границам 0.05/0.2 мВ. Это инженерные thresholds, не медицинские безопасные пределы. '
      'AUROC не зависит напрямую от распространённости, но не показывает положительную прогностическую '
      'ценность и не гарантирует обнаружение редких клинических событий. '
      'Вторичные сравнения описательные; поправка на множественность и p-values не применялись. '
      'ДИ условны на уже обученной модели и данном протоколе, не учитывают повторное обучение '
      'и разные seeds эксперимента.')
    h('6. Результаты')
    rows = [['Метод', 'PTB MAE [95% ДИ], мВ', 'CSN MAE [95% ДИ], мВ']]
    for model in MODELS:
        cells = [LABELS[model]]
        for split in ['internal', 'external']:
            stats = summary[split]
            interval = stats['bootstrap']['mae_ci'][model]
            cells.append(f'{number(stats["models"][model]["mae"])} [{number(interval[0])}; {number(interval[1])}]')
        rows.append(cells)
    table('Таблица 3. Ошибка реконструкции без селективного отказа', rows)
    image('reconstruction.png', 'Рисунок 1. Средняя MAE реконструкций и 95% кластерные bootstrap-интервалы. Ноль — технический контроль.')
    for split, name in [('internal', 'PTB-XL'), ('external', 'CSN')]:
        stats = summary[split]
        best = min(MODELS, key=lambda m: stats['models'][m]['mae'])
        reduction = 1 - stats['models']['local_ridge']['mae'] / stats['models']['linear']['mae']
        p(f'{name}: минимальная средняя MAE среди проверенных реконструкций у метода «{LABELS[best]}». '
          f'Относительное изменение MAE local ridge к интерполяции — {reduction * 100:.1f}% снижения '
          '(если число отрицательно, это ухудшение). Эти результаты зависят от доступности '
          '11 синхронных отведений и наблюдаемого target той же записи.')
    rows = [['Метод / метрика', 'PTB-XL, мВ', 'CSN, мВ']]
    for model in MODELS:
        for metric, label in [('rmse', 'RMSE'), ('p95_abs', 'P95 |ошибки|'), ('ptp_error', 'Ошибка размаха')]:
            rows.append([f'{LABELS[model]} / {label}', number(internal['models'][model][metric]),
                         number(external['models'][model][metric])])
    table('Таблица 4. Дополнительные показатели (средние по сценариям)', rows)
    h('6.1. Отбор при одинаковой доле принятия')
    rows = [['Score', 'PTB 50%', 'PTB 80%', 'CSN 50%', 'CSN 80%']]
    for score in SCORES:
        rows.append([LABELS[score], number(internal['ranking'][score]['0.5']),
                     number(internal['ranking'][score]['0.8']), number(external['ranking'][score]['0.5']),
                     number(external['ranking'][score]['0.8'])])
    rows.append(['Без отказа (100%)', number(internal['models']['local_ridge']['mae']),
                 number(internal['models']['local_ridge']['mae']), number(external['models']['local_ridge']['mae']),
                 number(external['models']['local_ridge']['mae'])])
    table('Таблица 5. MAE принятых local-ridge восстановлений при заданном retained fraction, мВ', rows)
    image('risk_coverage.png', 'Рисунок 2. Ретроспективные кривые risk–coverage. Oracle знает скрытую истину и не является deployable методом.')
    for result, name in [(diff_i, 'PTB-XL'), (diff_e, 'CSN')]:
        p(f'Основное парное сравнение на {name}, 80%: {comparative_verdict(result)}. '
          f'Разность {number(result["estimate"])} мВ, 95% ДИ '
          f'[{number(result["ci95"][0])}; {number(result["ci95"][1])}]. '
          'Этот вывод относится к сравнению двух способов отбора, а не двух методов восстановления.')
    h('6.2. Пороги, зафиксированные до тестирования')
    rows = [['Score / цель', 'PTB: принято', 'PTB: MAE', 'CSN: принято', 'CSN: MAE']]
    for score in SCORES:
        for nominal in ['0.5', '0.8']:
            left, right = internal['fixed_thresholds'][score][nominal], external['fixed_thresholds'][score][nominal]
            rows.append([f'{LABELS[score]} / {float(nominal):.0%}', percent(left['coverage']), number(left['mae']),
                         percent(right['coverage']), number(right['mae'])])
    table('Таблица 6. Фактическое принятие и MAE, мВ, при неизменных fold-9 порогах', rows)
    ti, te = internal['fixed_thresholds']['learned_risk']['0.8'], external['fixed_thresholds']['learned_risk']['0.8']
    p(f'Обученный score, nominal 80%: порог {number(ti["threshold"])} мВ; '
      f'фактическое принятие {percent(ti["coverage"])} на PTB и {percent(te["coverage"])} на CSN. '
      f'Среди принятых доля MAE > 0.1 мВ составляет {percent(ti["large_error_rate"])} и '
      f'{percent(te["large_error_rate"])} соответственно. '
      f'Доля крупных ошибок, попавших в отказ, — {percent(ti["rejected_large_error_fraction"])} '
      f'и {percent(te["rejected_large_error_fraction"])}. '
      'Сохранение nominal coverage на новом источнике не гарантируется.')
    h('6.3. Обнаружение больших ошибок и согласование оценки с ошибкой')
    rows = [['Score', 'PTB AUROC', 'CSN AUROC']]
    for score in SCORES:
        rows.append([LABELS[score], number(internal['error_detection'][score]['0.1']['auroc'], 3),
                     number(external['error_detection'][score]['0.1']['auroc'], 3)])
    table('Таблица 7. AUROC для MAE > 0.1 мВ', rows)
    p(f'Крупных ошибок при этой инженерной границе: '
      f'{internal["error_detection"]["learned_risk"]["0.1"]["positives"]} из {internal["cases"]} '
      f'на PTB и {external["error_detection"]["learned_risk"]["0.1"]["positives"]} '
      f'из {external["cases"]} на CSN. Spearman correlation score с MAE: '
      f'{number(internal["learned_spearman"], 3)} и {number(external["learned_spearman"], 3)}. '
      'Хорошее ранжирование не тождественно калибровке абсолютной ошибки.')
    image('error_bins.png', 'Рисунок 3. Средние score и MAE в десяти квантильных группах score на каждом тесте. Пунктир — совпадение; это описательная проверка, не гарантированное покрытие.')
    for split, name in [('internal', 'PTB-XL'), ('external', 'CSN')]:
        frame = frames[split]
        groups = frame.groupby(pd.qcut(frame.learned_risk, 10, duplicates='drop'), observed=True)[
            ['learned_risk', 'local_ridge_mae']].mean()
        highest = groups.iloc[-1]
        p(f'В группе наибольших score (верхний квантиль) на {name} средняя оценка ошибки '
          f'{number(highest.learned_risk)} мВ при фактической MAE {number(highest.local_ridge_mae)} мВ. '
          'Следовательно, абсолютный score нельзя принимать за гарантированную верхнюю границу '
          'ошибки. Это описательное наблюдение по тем же тестовым данным, не отдельная гипотеза.')
    rows = [['Граница MAE', 'PTB: доля > границы', 'PTB AUROC', 'CSN: доля > границы', 'CSN AUROC']]
    for cutoff in ['0.05', '0.1', '0.2']:
        a, b = internal['error_detection']['learned_risk'][cutoff], external['error_detection']['learned_risk'][cutoff]
        rows.append([cutoff + ' мВ', percent(a['prevalence']), number(a['auroc'], 3),
                     percent(b['prevalence']), number(b['auroc'], 3)])
    table('Таблица 8. Описательная чувствительность AUROC обученного score к инженерной границе', rows)
    h('6.4. Различия между отведениями и длинами пропуска')
    rows = [['Отведение', 'Пропуск, с', 'PTB local MAE', 'CSN local MAE']]
    group_i = frames['internal'].groupby(['lead', 'gap_seconds']).local_ridge_mae.mean()
    group_e = frames['external'].groupby(['lead', 'gap_seconds']).local_ridge_mae.mean()
    for (lead, gap), value in group_i.items():
        rows.append([lead, str(gap), number(value), number(group_e.loc[(lead, gap)])])
    table('Таблица 9. Средняя MAE local ridge по 18 условиям, мВ', rows)
    p('Все страты содержат одинаковое число записей в пределах соответствующего теста. '
      'Это описательная детализация, не 18 независимых подтверждений гипотезы. '
      'Для оценивания каждой отдельной патологии или редкого события такой выборки недостаточно.')
    h('7. Обсуждение')
    p('Эксперимент разделяет две задачи: восстановить сигнал и определить, когда результат стоит отвергнуть. '
      'Локальная линейная модель получает сильное преимущество от синхронных остальных отведений и '
      'доступного target этой же записи. Поэтому численно небольшую ошибку нельзя переносить на '
      'восстановление 12 отведений из одного wearable lead или из короткой печатной раскладки.')
    p(f'На внутреннем тесте {comparative_verdict(diff_i)}; на внешнем {comparative_verdict(diff_e)}. '
      'Внешний результат важен для ограничения вывода: внутреннее улучшение само по себе не доказывает '
      'универсальность score. Длина пропуска может быть слабым индикатором, если во время пропуска '
      'другие отведения сохраняют информацию; наоборот, расхождение моделей может расти из-за '
      'смены распределения, а не из-за крупной ошибки именно local ridge.')
    p('Отказ уменьшает объём автоматически пригодных восстановлений. Оценивать только принятую долю '
      'без стоимости отказа было бы неполно. Здесь не определены допустимая нагрузка на специалиста, '
      'ценность повторной записи и последствия пропуска клинической находки. '
      'Нельзя выбирать рабочий медицинский порог только по красивой risk–coverage кривой.')
    p('Наблюдаемый остаток подгоняется по той же записи и может быть оптимистичным. '
      'Обученный score учитывает это статистически, но не исправляет полную неидентифицируемость '
      'скрытого события. Если важное событие не проявляется в доступных отведениях и контексте, '
      'ни малый score, ни гладкий прогноз не подтверждают его отсутствие. '
      'Отклонение и сохранение отметки «восстановлено» остаются частью корректного интерфейса.')
    h('8. Ограничения')
    for text in [
        'Пропуски искусственные и независимы от патологии. Реальная потеря электрода, сканирование и OCR имеют другой механизм ошибок.',
        'Только один локальный пропуск V1–V6; остальные 11 отведений доступны и синхронны. Полная потеря target не проверена.',
        'Частота 100 Hz ограничивает морфологическую интерпретацию. Нет оценки QRS/QT/ST, R-пиков или заключений кардиолога.',
        'MAE > 0.1 мВ и соседние границы — инженерные, не валидированные клинические thresholds.',
        'Проверены две подвыборки и один seed. Bootstrap условен на обученной модели; вариативность обучения и повторных splits не оценена.',
        'Нет direct comparison с ImputeECG, ECGrecover, MC dropout или conformal-методами. Новый SOTA и научный приоритет не заявляются.',
        'Нет анализа ошибок по диагнозу, полу, возрасту и прибору, а также диагностического классификатора и проверки fairness.',
        'Использованы закреплённые неофициальные зеркала. Совпадение SHA256 manifest не заменяет независимый аудит происхождения всех файлов.',
        'Нет prospectively collected данных, работы в клинике, регуляторного допуска, оценки пользы врачами и доказательства безопасности.',
    ]:
        p('• ' + text)
    h('9. Прототип и воспроизводимость')
    p('Streamlit-просмотрщик отображает измеренный target сплошной линией, реконструкцию штриховой и '
      'область пропуска фоном. Показываются score, фиксированный порог и статус принятия/отказа. '
      'Скрытый эталон можно включить только для ретроспективной проверки; он не поступает в модель. '
      'Демонстрация включает первые 12 выбранных записей каждого теста, без отбора по красоте результата.')
    p('Полное повторение: установить Python 3.12 и requirements.txt; выполнить prepare_data.py, '
      'run_experiment.py, make_report.py и python -m pytest -q. '
      'Просмотрщик: python -m streamlit run app.py --server.address 127.0.0.1 '
      '--browser.gatherUsageStats false. Браузер: http://127.0.0.1:8501. '
      'В ZIP включены готовые модели, per-case CSV и 24 демонстрационных сигнала; первичные waveform '
      'downloads и локальное виртуальное окружение не включены.')
    runtime = summary['runtime']
    p(f'Среда выполненного эксперимента: Python {runtime["python"]}; CPU, без GPU; '
      '4 логических ядра и примерно 4 GB RAM; BLAS/OpenMP ограничены одним потоком. '
      f'Основной pipeline после подготовки данных занял {runtime["total_seconds"]:.1f} с, '
      f'из них обучение risk model — {runtime["risk_fit_seconds"]:.2f} с. '
      'Это наблюдаемое время на данной машине, не универсальный benchmark. '
      'requirements.txt фиксирует прямые зависимости; список среды сохранён отдельно.')
    p('Источники доступны под CC BY 4.0; атрибуция и преобразования описаны в DATA_LICENSES.md. '
      'В анализе использованы открытые деидентифицированные записи; попыток реидентификации и обращения '
      'к пациентам не было. Новое IRB-одобрение не получалось и не заявляется. '
      'Для будущего исследования с пациентами или использования в клинике требования должны оцениваться отдельно.')
    h('10. Заключение')
    p(f'На 2 600 открытых ЭКГ выполнен воспроизводимый пилот восстановления локальных пропусков '
      'с observable-only оценкой ошибки и отказом. Подтверждены программные инварианты: '
      'разделение PTB-пациентов между ролями, отсутствие скрытой истины в признаках, '
      'точное сохранение наблюдаемых отсчётов и неизменность калибровочных порогов при внешней проверке. '
      f'Основное сравнение при 80% принятия: PTB-XL — {comparative_verdict(diff_i)}; '
      f'CSN — {comparative_verdict(diff_e)}.')
    p('Практический результат — код, проверяемые таблицы и исследовательский просмотрщик, '
      'которые позволяют изучать ошибки без выдачи реконструкции за измерение. '
      'Следующий необходимый шаг для более сильной научной работы — реальный механизм пропусков, '
      'сопоставимые нейросетевые baselines и клинически обоснованная разметка последствий ошибок. '
      'Данный отчёт завершает вычислительный пилот, но не клиническую валидацию.')
    h('Источники')
    references = [
        '[1] Wagner P. et al. PTB-XL v1.0.3. PhysioNet (2022). https://doi.org/10.13026/kfzx-aw45',
        '[2] Wagner P. et al. PTB-XL, a large publicly available electrocardiography dataset. Scientific Data 7, 154 (2020). https://doi.org/10.1038/s41597-020-0495-6',
        '[3] Zheng J., Guo H., Chu H. A large scale 12-lead electrocardiogram database for arrhythmia study v1.0.0. PhysioNet (2022). https://doi.org/10.13026/wgex-er52',
        '[4] Zheng J. et al. Optimal Multi-Stage Arrhythmia Classification Approach. Scientific Reports 10, 2898 (2020). https://doi.org/10.1038/s41598-020-59821-7',
        '[5] Fang X. et al. ImputeECG: Deep Learning Reconstruction of Complete 12-Lead Electrocardiograms from Incomplete Recordings for Cardiac Assessment. arXiv:2607.05009 (2026), препринт. https://arxiv.org/abs/2607.05009',
        '[6] ECGrecover: A Deep Learning Approach for Electrocardiogram Signal Completion. arXiv:2406.16901, v3 (2025). https://arxiv.org/abs/2406.16901',
        '[7] Nguyen H. D. et al. TolerantECG: A Foundation Model for Imperfect Electrocardiogram. ACM MM (2025). https://arxiv.org/abs/2507.09887',
        '[8] Nakanishi R., Kubota Y., Hirata A. Deep Learning-Based Multi-Lead ECG Reconstruction from Lead I with Metadata Integration and Uncertainty Estimation. Sensors 26(1), 212 (2026; опубликовано 28.12.2025). https://www.mdpi.com/1424-8220/26/1/212',
        '[9] Geifman Y., El-Yaniv R. Selective Classification for Deep Neural Networks (2017). https://arxiv.org/abs/1705.08500',
        '[10] Pollard T. et al. PhysioNet as a global platform for biomedical research. Nature Health (2026). https://doi.org/10.1038/s44360-026-00096-z',
    ]
    for reference in references:
        p(reference)
    p('Источники проверялись по страницам PhysioNet, arXiv и издателя. Это направленный обзор '
      'близких работ, не систематический поиск всей литературы.')
    h('Приложение. Проверяемые артефакты')
    table('Связь утверждений с файлами', [
        ['Что проверить', 'Файл'],
        ['Состав и отсутствие перекрытия PTB пациентов', 'data/ptb_selection.csv'],
        ['Внешняя выборка и аудит ZIP', 'data/external_selection.csv; external_archive_audit.json'],
        ['Происхождение и хеши первичных файлов', 'data/provenance.json; *checksums.csv'],
        ['Каждый сценарий, прогноз риска и ошибка', 'artifacts/*_cases.csv'],
        ['Итоги и bootstrap-интервалы', 'artifacts/summary.json'],
        ['Порог, который не переобучается на тесте', 'artifacts/thresholds.json'],
        ['Модель, порядок признаков и демонстрационные сигналы', 'artifacts/models.joblib; demo.npz'],
        ['Инварианты и проверки расчётов', 'test_core.py; test_analysis.py; test_download.py; test_report.py'],
        ['Версии исходного кода при выполнении', 'source_sha256 в artifacts/summary.json'],
    ])
    return blocks


def render(blocks, stem='ECG_Trust_Research_RU'):
    REPORTS.mkdir(exist_ok=True)
    font_dir = Path(matplotlib.get_data_path()) / 'fonts' / 'ttf'
    pdfmetrics.registerFont(TTFont('DejaVu', str(font_dir / 'DejaVuSans.ttf')))
    pdfmetrics.registerFont(TTFont('DejaVu-Bold', str(font_dir / 'DejaVuSans-Bold.ttf')))
    body = ParagraphStyle('Body', fontName='DejaVu', fontSize=9.5, leading=14.5,
                          spaceAfter=8, alignment=TA_LEFT)
    small = ParagraphStyle('Small', parent=body, fontSize=8, leading=11, spaceAfter=6)
    caption_style = ParagraphStyle('Caption', parent=small, keepWithNext=True)
    code_style = ParagraphStyle('Code', parent=body, fontName='Courier', fontSize=8,
                                leading=11, spaceBefore=5, spaceAfter=10)
    heading = ParagraphStyle('Heading', parent=body, fontName='DejaVu-Bold', fontSize=13,
                             leading=18, spaceBefore=14, spaceAfter=9, keepWithNext=True)
    title = ParagraphStyle('Title', parent=heading, fontSize=32, leading=38, spaceBefore=60)
    subtitle = ParagraphStyle('Subtitle', parent=heading, fontSize=19, leading=27, spaceAfter=24)
    pdf = []
    md = []
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(.8)
    section.bottom_margin = Inches(.8)
    style = doc.styles['Normal']
    style.font.name, style.font.size = 'Calibri', Pt(11)
    style.paragraph_format.space_after = Pt(7)
    style.paragraph_format.line_spacing = 1.15
    width = A4[0] - 4 * cm
    for kind, payload in blocks:
        if kind in ['title', 'subtitle', 'h', 'p']:
            sty = {'title': title, 'subtitle': subtitle, 'h': heading, 'p': body}[kind]
            pdf.append(Paragraph(escape(payload).replace('\n', '<br/>'), sty))
            if kind == 'title':
                doc.add_heading(payload, 0)
                md.append('# ' + payload)
            elif kind == 'subtitle':
                doc.add_paragraph(payload, 'Subtitle')
                md.append(payload.replace('\n', ' '))
            elif kind == 'h':
                doc.add_heading(payload, 1)
                md.append('## ' + payload)
            else:
                doc.add_paragraph(payload)
                md.append(payload)
        elif kind == 'table':
            caption, rows = payload
            pdf.append(Paragraph(escape(caption), caption_style))
            cell_rows = [[Paragraph(escape(str(cell)), small) for cell in row] for row in rows]
            t = Table(cell_rows, colWidths=[width / len(rows[0])] * len(rows[0]), repeatRows=1, hAlign='LEFT')
            t.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e2ece8')),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                ('LINEBELOW', (0, 0), (-1, 0), .7, colors.HexColor('#699c8d')),
                ('LINEBELOW', (0, 1), (-1, -1), .25, colors.HexColor('#d5dcda')),
                ('LEFTPADDING', (0, 0), (-1, -1), 6), ('RIGHTPADDING', (0, 0), (-1, -1), 6),
                ('TOPPADDING', (0, 0), (-1, -1), 5), ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
            ]))
            pdf.extend([t, Spacer(1, 10)])
            doc.add_paragraph(caption, 'Caption').paragraph_format.keep_with_next = True
            wt = doc.add_table(rows=0, cols=len(rows[0]))
            wt.style = 'Light Shading Accent 1'
            for row in rows:
                cells = wt.add_row().cells
                for cell, value in zip(cells, row):
                    cell.text = str(value)
                    for para in cell.paragraphs:
                        for run in para.runs:
                            run.font.size = Pt(9)
            md.append(caption + '\n\n' + '\n'.join(
                ['| ' + ' | '.join(str(c).replace('|', '/') for c in rows[0]) + ' |',
                 '| ' + ' | '.join(['---'] * len(rows[0])) + ' |'] +
                ['| ' + ' | '.join(str(c).replace('|', '/') for c in row) + ' |' for row in rows[1:]]))
        elif kind == 'image':
            path, caption = payload
            picture = Image(str(path))
            picture.drawHeight *= width / picture.drawWidth
            picture.drawWidth = width
            pdf.append(KeepTogether([picture, Paragraph(escape(caption), small)]))
            doc.add_picture(str(path), width=Inches(6.2))
            doc.add_paragraph(caption, 'Caption')
            md.append(f'![{caption}](../artifacts/{path.name})\n\n{caption}')
        elif kind == 'break':
            pdf.append(PageBreak())
            doc.add_page_break()
        elif kind == 'code':
            pdf.append(Preformatted(payload, code_style))
            paragraph = doc.add_paragraph(payload)
            paragraph.paragraph_format.line_spacing = 1
            for run in paragraph.runs:
                run.font.name, run.font.size = 'Consolas', Pt(9)
            md.append('```powershell\n' + payload + '\n```')
    def footer(canvas, document):
        canvas.setFont('DejaVu', 8)
        canvas.setFillColor(colors.HexColor('#52635c'))
        canvas.drawString(2 * cm, 1.2 * cm, 'ECG Trust · вычислительное исследование, не клиническое заключение')
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, str(document.page))
    SimpleDocTemplate(str(REPORTS / f'{stem}.pdf'), pagesize=A4,
                      leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.7 * cm, bottomMargin=2 * cm,
                      title=blocks[0][1], author='AI-assisted research project').build(
                          pdf, onFirstPage=footer, onLaterPages=footer)
    doc.save(REPORTS / f'{stem}.docx')
    (REPORTS / f'{stem}.md').write_text('\n\n'.join(md) + '\n', encoding='utf-8')


def main():
    summary = json.loads((ART / 'summary.json').read_text(encoding='utf-8'))
    provenance = json.loads((ROOT / 'data' / 'provenance.json').read_text(encoding='utf-8'))
    frames = {split: pd.read_csv(ART / f'{split}_cases.csv') for split in ['internal', 'external']}
    if len(frames['internal']) != 7200 or len(frames['external']) != 5400:
        raise ValueError('Unexpected test counts: report generation stopped.')
    for frame in frames.values():
        if not np.isfinite(frame[[f'{m}_mae' for m in MODELS] + FEATURES].to_numpy()).all():
            raise ValueError('Nonfinite results: report generation stopped.')
    render(content(summary, frames, provenance))
    for file in REPORTS.iterdir():
        print(f'{file.name}: {file.stat().st_size:,} bytes')


if __name__ == '__main__':
    main()
