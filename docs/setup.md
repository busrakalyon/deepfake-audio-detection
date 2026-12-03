# Experiment setup

Run commands from the repository root. Create `data/`, `models/` and
`vendor/` locally as needed.

## Datasets and features

For the ASVspoof 2019 baseline, extract the LA distribution to
`data/raw/asvspoof2019/LA/`. Keep these directories under `LA/`:

- `ASVspoof2019_LA_cm_protocols/`
- `ASVspoof2019_LA_train/flac/`
- `ASVspoof2019_LA_dev/flac/`
- `ASVspoof2019_LA_eval/flac/`

The extraction scripts write features to `data/features/asvspoof2019_la/`
by default. For ASVspoof 2021, put the evaluation audio in
`data/raw/asvspoof2021/audio/flac/` and the keys under
`data/raw/asvspoof2021/keys/`.

FoR data paths depend on the variant. The normalized scripts use
`data/raw/for_normalized/`, and the two-second launcher uses
`data/raw/for_original_2s/`. The original-audio extractor defaults to
`data/raw/for_original/` when invoked directly. Before running a FoR
experiment, prepare `for_train.txt`, `for_dev.txt` and `for_eval.txt`
from the dataset splits and place them in the variant's local
`protocols/` directory.

## Checkpoints and evaluation files

- Historical ASVspoof checkpoints go under `models/asvspoof2019/`, inside `baseline/`, `ocsoftmax/`, `transformer/` or `conformer/`. Use the filenames expected by the evaluation script.
- ASVspoof 2021 scoring loads the official evaluation package from `vendor/asvspoof2021_metrics/eval-package/`. It reads trial metadata from `data/raw/asvspoof2021/keys/LA/CM/trial_metadata.txt` and cost coefficients from `data/raw/asvspoof2021/keys/LA/LA-C012-eval.npy`.
- Some ASVspoof 2019 scripts read the official `ASVspoof2019.LA.asv.eval.gi.trl.scores.txt` file from `experiments/asvspoof2019_la/eval_metrics/` to calculate min t-DCF.
