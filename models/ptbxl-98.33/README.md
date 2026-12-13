# ECGai evaluation

[Run ECGai](../../README.md#quick-start) · [Download the model](https://github.com/azziz-ui/ECGai/raw/main/models/ptbxl-98.33/ECGai-98.33-inference.zip) · [Read the metrics](verified.json)

## Development result

The evaluation covered 200 patients from [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/). For each patient, the experiment masked one segment at each of three lengths in each of six chest leads. All 18 gaps per patient counted.

| Gap at 100 Hz | Passed both thresholds | Pass rate |
| --- | ---: | ---: |
| 20 samples (0.2 s) | 1,191 of 1,200 | 99.25% |
| 50 samples (0.5 s) | 1,177 of 1,200 | 98.08% |
| 100 samples (1.0 s) | 1,172 of 1,200 | 97.67% |
| **All gaps** | **3,540 of 3,600** | **98.33%** |

Each gap had to meet both criteria.

* **Mean absolute error** across the missing samples was at most 0.10 mV.
* **Absolute peak-to-peak error** was at most 0.10 mV. This is the absolute difference between the reconstructed and original ranges, where each range is the maximum minus the minimum inside the gap.

Mean absolute error averaged 0.01494 mV and absolute peak-to-peak error averaged 0.01960 mV. Of the 60 failed gaps, 43 exceeded only the range threshold, three exceeded only the mean absolute error threshold and 14 exceeded both.

## Training and limitations

The correction model trained on 21,216 gaps from 3,536 patients. A separate tuning group of 96 patients was used to select epoch 25 of 33. On the development set the correction turned six failures into passes and four passes into failures. The paired 95% confidence interval for the change in pass rate ranged from −0.14 to +0.25 percentage points. It includes zero.

The 200 development patients were used repeatedly. Upstream predictions for each patient came from a fold that excluded that patient during training. The distributed pipeline uses refitted upstream models and has no independent evaluation. Synthetic checks verify reproducibility of the packaged code. They cannot establish how well it works on new patients.

In [verified.json](verified.json), `candidate` records the selected correction and `reference` records its input before correction. The perfect chooser uses the known answer and provides a theoretical bound. The report retains hashes of the original experiment inputs for provenance. Individual records and predictions are excluded from this package.

## Package integrity

The [standalone ZIP](https://github.com/azziz-ui/ECGai/raw/main/models/ptbxl-98.33/ECGai-98.33-inference.zip) includes the Python source, model weights, dependency list, synthetic signals and a file manifest. The repository launcher verifies the ZIP before extracting it to a temporary folder. The packaged runner verifies the internal manifest before loading model weights.

To check a standalone download in PowerShell, run the command below in the download folder and compare the result with the [published SHA-256](ECGai-98.33-inference.zip.sha256).

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath .\ECGai-98.33-inference.zip
```

## Data credits

Wagner P., Strodthoff N., Bousseljot R., Samek W. and Schaeffter T. [PTB-XL, a large publicly available electrocardiography dataset](https://doi.org/10.13026/kfzx-aw45), version 1.0.3, PhysioNet. The experiments used 100 Hz signals in millivolts with artificial gaps.

Earlier training stages also used data from Perez Alday E. A. et al., [Classification of 12-lead ECGs, the PhysioNet/Computing in Cardiology Challenge 2020](https://doi.org/10.13026/dvyd-kd57). Both sources are credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The example CSV and self-check signals are synthetic.
