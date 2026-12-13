# ECGai

ECGai fills one gap in a 12-lead ECG. It uses the other leads and the measured signal on both sides of the gap, then marks the reconstructed samples in a new CSV file. It runs locally on a CPU.

[Download the standalone model](https://github.com/azziz-ui/ECGai/raw/main/models/ptbxl-98.33/ECGai-98.33-inference.zip) · [Evaluation and limitations](models/ptbxl-98.33/README.md) · [Metrics](models/ptbxl-98.33/verified.json)

## Quick start

Use Python 3.12. Clone this repository or extract the standalone download. Open a terminal in the folder containing `run.py`. In an activated virtual environment, run the following commands.

```sh
python -m pip install -r requirements.txt
python run.py --check
python run.py --example restored.csv
```

The check compares three synthetic reconstructions with saved predictions. The example fills 50 missing samples in lead V4 and preserves the other 11,950 measurements. You can run both commands without downloading patient records.

## Use your own CSV

```sh
python run.py masked.csv restored-new.csv
```

Supply a UTF-8 CSV with this header and 1,000 data rows.

```csv
time_s,I_mV,II_mV,III_mV,aVR_mV,aVL_mV,aVF_mV,V1_mV,V2_mV,V3_mV,V4_mV,V5_mV,V6_mV
```

* Record time in seconds from 0 to 9.99 in steps of 0.01 (100 Hz). Use millivolts for all leads.
* Leave one continuous block of 20, 50 or 100 cells empty in one chest lead, V1 through V6. Keep at least 50 measured samples on either side.
* Fill every other cell with a finite number. The standalone archive includes `example.csv` as a template.

Choose a new output filename. The `reconstructed_lead` column identifies the lead on each filled row and stays empty on all other rows.

## What the result means

**3,540 of 3,600 gaps (98.33%)** passed both error thresholds on a repeatedly used PTB-XL development set of 200 patients. Each gap had a mean absolute error and an absolute peak-to-peak amplitude error of at most 0.10 mV to count as a pass.

The development evaluation used out-of-fold predictions from earlier stages of the pipeline. The packaged model uses those stages refitted on the full training data. Its performance on independent patients remains unknown. The result measures signal reconstruction and does not establish diagnostic accuracy.

For research use only. The archive contains a serialized model. Use a trusted download and [verify its checksum](models/ptbxl-98.33/README.md#package-integrity) before running it.
