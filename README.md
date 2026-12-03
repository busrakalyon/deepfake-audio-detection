# Deepfake Audio Detection

This graduation project compares four classifiers for detecting synthetic speech:
a baseline fusion model, OC-Softmax, a Transformer and a Conformer. The
classifiers use features from layers 6 and 10 of WavLM Large and XLS-R 300M.
The ASVspoof experiments train on 2019 LA and evaluate on both 2019 LA and
2021 LA. Fake-or-Real (FoR) has its own training and evaluation runs.

## Results

These equal error rates (EER) come from the saved experiment reports.

| Evaluation set | Configuration | EER |
| --- | --- | ---: |
| [ASVspoof 2019 LA](results/asvspoof2019_results.txt) | Baseline | 0.1222% |
| [ASVspoof 2021 LA](results/asvspoof2021_results.txt) | Baseline and Transformer | 6.9205% |
| [FoR normalized](results/for_normalized_results.txt) | OC-Softmax | 0.5485% |

The 2021 LA experiment tests how well models trained on 2019 LA transfer to a
different evaluation set. In the separate FoR two-second runs, one training
series used the evaluation split to select checkpoints. Treat those figures as
exploratory. See the [two-second report](results/for_original_2s_results.txt).

## Running the ASVspoof 2019 baseline

Install the dependencies in a Python environment with PyTorch and run the
following from the repository root on a machine with CUDA. The extraction
script processes both backbones for the train, development and evaluation
splits. The training command fits a new baseline model.

```sh
python -m pip install -r requirements.txt
python experiments/asvspoof2019_la/launch_extraction.py
python experiments/asvspoof2019_la/baseline/train_la.py --seed 27 --output_dir outputs/checkpoints/asvspoof2019_baseline
```

See the [setup guide](docs/setup.md) for dataset paths, checkpoints and
the ASVspoof evaluation files.

## Code and reports

- `experiments/asvspoof2019_la/` contains feature extraction, training and evaluation grouped by classifier.
- `experiments/asvspoof2021_la/` contains cross-dataset evaluation and score analysis.
- `experiments/fake_or_real/` contains the normalized and two-second FoR runs.

The [results index](results/README.md) lists the saved reports. The project
report is available in [English](docs/project_report_en.md) and
[Turkish](docs/project_report_tr.md).
