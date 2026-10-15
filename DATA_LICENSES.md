# Происхождение данных и лицензии

1. Wagner P., Strodthoff N., Bousseljot R., Samek W., Schaeffter T. PTB-XL, a large publicly available electrocardiography dataset, v1.0.3. PhysioNet, 2022. DOI: https://doi.org/10.13026/kfzx-aw45. Оригинальная статья: Wagner et al., Scientific Data 7, 154 (2020), https://doi.org/10.1038/s41597-020-0495-6.
2. Zheng J., Guo H., Chu H. A large scale 12-lead electrocardiogram database for arrhythmia study, v1.0.0. PhysioNet, 2022. DOI: https://doi.org/10.13026/wgex-er52. Оригинальная статья: Zheng et al., Optimal Multi-Stage Arrhythmia Classification Approach, Scientific Reports 10, 2898 (2020), https://doi.org/10.1038/s41598-020-59821-7.
3. PhysioNet: Pollard et al. PhysioNet as a global platform for biomedical research. Nature Health (2026), https://doi.org/10.1038/s44360-026-00096-z.

Оба набора опубликованы под Creative Commons Attribution 4.0 International: https://creativecommons.org/licenses/by/4.0/ . Оригинальные тексты лицензий загружаются вместе с источниками и проверяются по manifest. Авторы датасетов не одобряли данный проект и не отвечают за его выводы.

Преобразования: отбор 2 300 PTB-XL и 300 CSN записей; хранение физических значений в mV и float32; CSN понижен с 500 до 100 Hz антиалиасинговым полифазным фильтром. Демонстрационный набор — первые 12 записей каждого тестового набора в фиксированном порядке случайной выборки. Для экспериментов созданы искусственные маски; оригинальные наблюдаемые отсчёты сохраняются. Графики и таблицы — производные результаты этого проекта.

Точные ревизии зеркал и SHA256: `data/provenance.json`, `data/ptb_checksums.csv`, `data/external_checksums.csv`. Оригинальные идентификаторы выбранных записей сохранены. Первичные данные в переносимый ZIP не включены; `artifacts/demo.npz` содержит 24 производные демонстрационные записи под той же CC BY 4.0.

## Дополнение V2

- Georgia / G12EC: Perez Alday E. A. et al., Classification of 12-lead ECGs: The PhysioNet/Computing in Cardiology Challenge 2020, v1.0.2 (2022). DOI: https://doi.org/10.13026/dvyd-kd57 . Статья: Physiological Measurement (2020), DOI https://doi.org/10.1088/1361-6579/abc960 . Файлы Challenge — CC BY 4.0. Используются 600 десятисекундных записей только для обучения риска; преобразование 500 → 100 Hz и float32/mV.
- LUDB: Kalyakulina A. et al., Lobachevsky University Electrocardiography Database, v1.0.1 (2021). DOI: https://doi.org/10.13026/eegm-h675 . Статья: IEEE Access 8, 186181–186190 (2020), DOI https://doi.org/10.1109/ACCESS.2020.3029211 . **Open Data Commons Attribution License v1.0, не CC BY**: https://opendatacommons.org/licenses/by/1-0/ . 200 записей используются только для нового внешнего теста; преобразование 500 → 100 Hz и float32/mV, исходные ADC gain/baseline читаются из WFDB заголовка. Врачебная разметка волн не использовалась.
- PTB-XL: дополнительно 1 300 новых пациентов в согласованных ролях. Сигналы той же v1.0.3 читаются из официального S3 PhysioNet после ограничений старого зеркала; хеши сверяются с обоими manifest. Лицензия CC BY 4.0 не меняется.

`artifacts/v2/demo.npz` содержит первые 8 PTB и 8 LUDB записей новых тестов в фиксированном порядке; идентификаторы и источник сохранены. К PTB применяются условия CC BY 4.0, к LUDB — ODC Attribution 1.0. Нельзя называть весь смешанный demo-набор исключительно CC BY. В переносимый архив включаются исходные тексты лицензий `data/v2/*_LICENSE.txt`, проверенные по manifest, и эта атрибуция. Полные waveform-данные не включаются. Авторы источников не одобряли проект; ограничения и происхождение — `data/v2/provenance.json` и дополнительный отчёт.

## Дополнение V3

- PTB-XL v1.0.3: ещё 3 500 новых пациентов, исключающих все прежние выбранные patient ID. 2 400 — дополнительное обучение, 300 validation, 300 calibration, 500 новый тест. Источник и CC BY 4.0 прежние; raw SHA256 сверяются с двумя manifest.
- CPSC2018 из Challenge 2020 v1.0.2: та же рекомендованная атрибуция Perez Alday et al., DOI 10.13026/dvyd-kd57, и лицензия файлов Challenge CC BY 4.0. Только новый внешний тест. Полный каталог 6 877 записей; CPSC-Extra не включается. После согласованной pre-training поправки отобраны первые 200 подходящих уникальных сигналов в фиксированной перестановке. Первоначально найден один полный дубль A3955/A4991; первая A4991 сохранена, повтор исключён, исходный состав и журнал сохранены. Неиспользованный raw-дубль не выдаётся за самостоятельное наблюдение.
- CPSC: первые 5 000 исходных отсчётов 500 Hz обрезаются до resample_poly(1,5); результат 10 с, 100 Hz, float32/mV. ADC gain/baseline читаются из WFDB заголовка. Целиком исходные MAT, включая исключённый дубль, проверяются по SHA256. Диагнозы и разметка не используются. Record ID не доказывают независимость пациентов.

`artifacts/v3/demo.npz` после завершения runner содержит первые 8 новых PTB и 8 CPSC тестовых записей, с идентификаторами и источником. Эти производные сигналы — CC BY 4.0; прежний demo V2 по-прежнему содержит LUDB под ODC Attribution 1.0. Тексты исходных лицензий V3 — `data/v3/*_LICENSE.txt`, состав, журналы и происхождение — `data/v3/`. Авторы источников не одобряли проект. Это исследовательское преобразование, не клиническое заключение.
