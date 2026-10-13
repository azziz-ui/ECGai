# Происхождение данных и лицензии

1. Wagner P., Strodthoff N., Bousseljot R., Samek W., Schaeffter T. PTB-XL, a large publicly available electrocardiography dataset, v1.0.3. PhysioNet, 2022. DOI: https://doi.org/10.13026/kfzx-aw45. Оригинальная статья: Wagner et al., Scientific Data 7, 154 (2020), https://doi.org/10.1038/s41597-020-0495-6.
2. Zheng J., Guo H., Chu H. A large scale 12-lead electrocardiogram database for arrhythmia study, v1.0.0. PhysioNet, 2022. DOI: https://doi.org/10.13026/wgex-er52. Оригинальная статья: Zheng et al., Optimal Multi-Stage Arrhythmia Classification Approach, Scientific Reports 10, 2898 (2020), https://doi.org/10.1038/s41598-020-59821-7.
3. PhysioNet: Pollard et al. PhysioNet as a global platform for biomedical research. Nature Health (2026), https://doi.org/10.1038/s44360-026-00096-z.

Оба набора опубликованы под Creative Commons Attribution 4.0 International: https://creativecommons.org/licenses/by/4.0/ . Оригинальные тексты лицензий загружаются вместе с источниками и проверяются по manifest. Авторы датасетов не одобряли данный проект и не отвечают за его выводы.

Преобразования: отбор 2 300 PTB-XL и 300 CSN записей; хранение физических значений в mV и float32; CSN понижен с 500 до 100 Hz антиалиасинговым полифазным фильтром. Демонстрационный набор — первые 12 записей каждого тестового набора в фиксированном порядке случайной выборки. Для экспериментов созданы искусственные маски; оригинальные наблюдаемые отсчёты сохраняются. Графики и таблицы — производные результаты этого проекта.

Точные ревизии зеркал и SHA256: `data/provenance.json`, `data/ptb_checksums.csv`, `data/external_checksums.csv`. Оригинальные идентификаторы выбранных записей сохранены. Первичные данные в переносимый ZIP не включены; `artifacts/demo.npz` содержит 24 производные демонстрационные записи под той же CC BY 4.0.
