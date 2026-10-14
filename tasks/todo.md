# ECG Trust V2

- [x] 1. Проверяемые новые источники (prepare_v2.py, test_v2.py, протокол).
  - Приёмка: 1 300 новых PTB пациентов без пересечений, 600 Georgia, 200 LUDB; manifest, отбор, хеши, исключения и аудит дублей сохранены.
  - Проверка: focused pytest; успешная загрузка; сверка размеров и SHA256.
- [x] 2. Временная реконструкция (ecg_v2.py, test_v2.py); проверена на синтетических данных и новых тестовых ЭКГ.
  - Приёмка: восстанавливает известную временную связь; скрытая истина не меняет прогноз; измеренные значения неизменны.
  - Проверка: focused pytest и полный pytest.
- [x] Checkpoint: данные и методы валидны, прежние артефакты неизменны.
- [x] 3. Обучение и новые тесты (run_v2.py, verify_v2.py, test_v2.py), после 1–2.
  - Приёмка: validation выбирает параметры, модель и пороги записаны до теста; 45 000 сценариев; сравнение со старой системой, bootstrap и accuracy baseline.
  - Проверка: pytest; verify_v2.py; независимая сверка CSV, моделей и интервалов.
- [x] Checkpoint: реальные результаты получены; тест не использован для настройки.
- [x] 4. Русский отчёт и упаковка (make_report_v2.py, make_findings_v2.py, package_project.py, README.md, DATA_LICENSES.md, test_v2.py), после 3.
  - Приёмка: PDF/DOCX/Markdown отражают реальные числа и ограничения; переносимый ZIP содержит V2 и не содержит raw/.venv; старый отчёт не изменён.
  - Проверка: полный pytest, verify_results.py, check_app.py, verify_v2.py; визуальная проверка PDF и CRC/SHA256 ZIP.

Результат: выбран temporal_r2_p01 (±2 отсчёта, ridge 0.01), бустинг 300/15. На новых PTB/LUDB MAE снизилась на 12.32%/11.22%; при одинаковом принятии 80% — на 13.87%/11.70%. Эффект только нового score мал: выигрыш по selective-MAE установлен на LUDB, но не на PTB. Обычная accuracy полной V2 на LUDB ниже V1; универсальное повышение accuracy не заявляется.

Финальная проверка: 36 pytest; verify_v2.py, verify_results.py, check_app.py; независимый bootstrap-пересчёт; SHA256 всех 9 401 raw-файлов; PDF просмотрены, содержание DOCX сверено; ZIP CRC/SHA256 и запуск из распакованной копии без raw/prepared. Исходный прототип остаётся V1; V2 bundle и функция inference доступны отдельно. Все пункты завершены; клиническая проверка и Word layout не заявляются.

## ECG Trust V3 — согласовано пользователем

- [x] 0. Проверяемая среда выполнения.
  - Приёмка: Python импорт и реальный estimator fit/predict проходят; все прежние tests/verifiers проходят; глобальные пакеты и чужие проекты не меняются.
  - Проверка: диагностический stack trace, минимальный ML smoke test, pytest, verify_results.py, verify_v2.py.
  - Файлы: QUALITY_NOTES_V3.md; только необходимая локальная настройка запуска.
  - Выполнено: изолированный -S runtime, ML fit/predict, прежние 36 tests и оба verifiers; источник IO-задержек окончательно не установлен, способ запуска документирован.
- [ ] 1. Проверяемые новые роли.
  - Приёмка: 3 500 новых PTB пациентов без пересечений, 200 CPSC окон, training 4 000; все хеши/исключения и аудит 8 400 уникальных прежних/новых записей сохранены; V1/V2/архив не изменились.
  - Проверка: focused test_v3.py, prepare_v3.py, snapshot/raw SHA256, проверка состава и размеров.
  - Файлы: prepare_v3.py, test_v3.py, data/v3/*.csv/json.
- [x] 2. Более широкий контекст и обе цели score.
  - Приёмка: радиусы ±4/±8 и penalty 0.01/0.1; скрытая истина не влияет на inference; наблюдаемая часть неизменна; log/raw score интерпретируются верно.
  - Проверка: synthetic tests, полный pytest.
  - Файлы: ecg_v3.py, test_v3.py.
  - Выполнено: 56 pytest проходят; synthetic lag ±4/±8, byte-identical V2 baseline, log/raw цели, неизменность измерений/скрытая истина, реальный fit без validation targets, domain guard, bootstrap и защита упаковки от перезаписи V2.
- [ ] Checkpoint: среда/данные/методы проверены, прежние артефакты защищены.
- [ ] 3. Обучение и новые тесты.
  - Приёмка: 72 000 training и 95 400 всего сценариев; validation выбирает параметры; модель и thresholds заморожены до новых PTB/CPSC тестов; V2, score-only и полная V3 сравниваются на одинаковых масках.
  - Проверка: run_v3.py, verify_v3.py, independent bootstrap, параметры joblib и CSV/JSON/inference; SHA256 V1/V2.
  - Файлы: run_v3.py, verify_v3.py, test_v3.py, artifacts/v3/*.
- [ ] Checkpoint: реальные результаты сохранены; никаких настроек по тестам.
- [ ] 4. Русский отчёт с реальными находками.
  - Приёмка: PDF/DOCX/Markdown показывают преимущества/ухудшения, accuracy baseline и ограничения CPSC; V2 report не изменён.
  - Проверка: сверка чисел, визуальный PDF, содержимое DOCX, старые SHA256.
  - Файлы: make_report_v3.py, README.md, DATA_LICENSES.md, QUALITY_NOTES_V3.md.
- [ ] 5. Отдельный переносимый архив V3.
  - Приёмка: ECG_Trust_Research_V3.zip с V3, без raw/full prepared/.venv; прежний ZIP V2 не изменён.
  - Проверка: полный pytest, verifiers, CRC/SHA256, запуск из распакованной копии; review и локальный commit без push.
  - Файлы: package_project.py, test_v3.py, QUALITY_NOTES_V3.md, tasks/todo.md.
