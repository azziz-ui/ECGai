# ECG Trust: frozen exploratory protocol

Protocol written before loading signals or inspecting test outcomes, 2026-10-11.
This implements the user-approved direction: reconstruction with an observable error-risk estimate.

## Question and scope
Can a learned risk score rank large reconstruction errors better than gap duration and observed-context residuals, and does this transfer from PTB-XL to Chapman/Shaoxing/Ningbo?
This is a signal-reconstruction study, not a diagnostic-accuracy or clinical-safety trial. No clinical labels or missing-region truth may enter reconstruction/risk features.

## Samples
PTB-XL 1.0.3, 100 Hz, physical mV. One earliest ecg_id per patient; official patient folds retained. Random samples without replacement, seed 20261011: 1200 reconstruction-train (folds 1–6), 400 risk-train (7–8), 300 calibration (9), 400 internal-test (10). External: 300 random distinct ECG records from the original 45152-record arrhythmia database, resampled from 500 to 100 Hz with polyphase antialiasing. Missing/nonfinite/incorrect-shape data fail validation and are logged, never silently replaced. Raw checksums and selected IDs saved.

## Corruption and models
Independently remove one contiguous gap of 0.2, 0.5 or 1.0 seconds from each of V1–V6 (18 cases per record). Start positions uniform within the record with 0.5-second margins, deterministically derived from record ID, lead and gap length. Other 11 leads remain available. Masking occurs after resampling; no filtering or normalization of the target can leak its hidden samples.
Compare zero fill (absence reference), linear interpolation, population ridge regression, and per-record ridge regression using the 11 available leads. Ridge penalty equals 0.001 times mean diagonal X'X, slopes only; intercept unpenalized. Observed target samples outside a 0.1-second buffer fit the local ridge. Exactly preserve every observed sample.

## Risk model
HistGradientBoostingRegressor (100 iterations, 7 leaves, min_samples_leaf=30, learning_rate=0.05, l2=1, random_state=20261011) predicts log(1+MAE/0.01) for local-ridge reconstruction, using only available signal and reconstruction properties. Fit on risk-train patients; score and acceptance thresholds calibrated on fold 9. Compare to gap duration, local observed residual and global/local disagreement. No hyperparameter selection on either test set.

## Endpoints
Primary: MAE in mV on originally hidden samples, risk–coverage curves, paired patient-cluster bootstrap (1000 repeats) for learned vs residual ranking at 80% retained cases. Ranking at fixed retained fractions is retrospective, not a deployment threshold. Separately report acceptance/error under thresholds frozen on calibration (50%/80% target coverage). Secondary: RMSE, 95th-percentile absolute error, absolute peak-to-peak amplitude distortion, AUROC for MAE > 0.1 mV and sensitivity at 0.05/0.2 mV. These are engineering thresholds, not validated clinical limits. Bootstrap uncertainty is conditional on this fitted model and sampled cohorts; masks of one patient are dependent.

## Deliverables and verification
Python source, pinned environment list, raw-source provenance, tests for mask leakage/preservation/splits/calibration, per-case CSV, serialized small models, figures, Russian research report in PDF/DOCX/Markdown, local Streamlit demonstrator, portable ZIP excluding environment/raw downloads. Commands: `python prepare_data.py`, `python run_experiment.py`, `python make_report.py`, `python -m pytest -q`, `python -m streamlit run app.py`.

## Resource and access decisions
Local machine: 4 logical CPUs, ~4 GB RAM, no CUDA. Use compact ridge/gradient-boosting models. ImputeECG/TolerantECG are related work, not evaluated baselines; no SOTA claims. PhysioNet direct downloads timed out; pinned public Hugging Face mirrors used, validated against their original SHA256 manifests and spot-checked against official published hashes. Original dataset licenses remain authoritative.

## Limits and stop criteria
No OCR, diagnosis, prescriptions, paid cloud jobs, clinician annotations or claims of novel invention. A null/negative result is reported in full. Do not replace failed real-data experiments with synthetic results. Save technical failures and actual exclusions. Clinical utility and real missing-data performance remain untested.
