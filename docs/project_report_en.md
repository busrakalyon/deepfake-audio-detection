# Deepfake Audio Detection Methods and Results

This graduation project compares four classifiers for distinguishing natural
speech from synthetic speech. Models trained on ASVspoof 2019 LA were tested on
the 2019 LA and 2021 LA evaluation sets. Separate models were trained on the
Fake-or-Real dataset.

## Audio features

Audio was resampled to 16 kHz where needed. Layers 6 and 10 of the pretrained
WavLM Large and XLS-R 300M models produced four feature sequences. Each frame
has 1,024 dimensions. The ASVspoof classifiers take sequences of 200 frames.
Shorter sequences are zero-padded and longer sequences are cropped.

## Classifiers

All four models first summarize each feature sequence over time. This step,
called T-ASP, computes an attention-weighted mean and standard deviation across
frames. L-ASP applies the same operation across the four channel summaries and
produces a 4,096-dimensional representation for the classifier.

- The baseline produces two class scores from this representation and uses cross-entropy for training. [Model code](../experiments/asvspoof2019_la/baseline/fusion_model.py)
- The OC-Softmax model projects the representation to 256 dimensions. It distinguishes genuine from spoofed speech based on similarity to a learned center. [Model code](../experiments/asvspoof2019_la/ocsoftmax/fusion_model.py)
- The Transformer adds a single attention layer with eight heads between T-ASP and L-ASP. Its output head uses OC-Softmax. [Model code](../experiments/asvspoof2019_la/transformer/fusion_model.py)
- The Conformer puts a single block that combines attention and convolution in the same position. The convolution kernel has a size of 3 and the output head uses OC-Softmax. [Model code](../experiments/asvspoof2019_la/conformer/fusion_model.py)

The Transformer and Conformer blocks operate on the four channel summaries
produced by T-ASP.

## Training and evaluation

The ASVspoof 2019 LA models use the Adam optimizer with a default learning
rate of `5e-5` and a limit of 20 epochs. A cosine schedule updates the learning
rate. Validation loss and EER are tracked separately. Training stops if neither
improves for seven epochs. The experiments used multiple random seeds.

The equal error rate, or EER, is calculated at the threshold where the false
acceptance and false rejection rates are closest. The ASVspoof results also
report minimum t-DCF, which measures the combined performance of speaker
verification and spoof detection.

## Single-model results

The tables show the single model with the lowest recorded EER for each
architecture. EER, accuracy, F1, precision and recall are given as percentages.

### ASVspoof 2019 LA

| Model | EER | min t-DCF | Accuracy | F1 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Orig_012` | 0.1222 | 0.0033 | 99.88 | 99.93 | 99.99 | 99.88 |
| `OC_27_Loss` | 0.3505 | 0.0104 | 99.65 | 99.81 | 99.96 | 99.65 |
| `Trans_13_Loss` | 0.1768 | 0.0049 | 99.82 | 99.90 | 99.98 | 99.82 |
| `Conf_7777_EER` | 0.1792 | 0.0051 | 99.82 | 99.90 | 99.98 | 99.82 |

[ASVspoof 2019 LA experiment results](../results/asvspoof2019_results.txt)

### ASVspoof 2021 LA

| Model | EER | min t-DCF | Accuracy | F1 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Orig_012` | 7.7064 | 0.3811 | 92.29 | 95.56 | 99.06 | 92.29 |
| `OC_27_EER` | 9.0992 | 0.4259 | 90.90 | 94.72 | 98.88 | 90.90 |
| `Trans_13_Loss` | 8.1292 | 0.4042 | 91.87 | 95.31 | 99.01 | 91.87 |
| `Conf_7777_EER` | 13.3115 | 0.5130 | 86.69 | 92.13 | 98.29 | 86.69 |

[ASVspoof 2021 LA experiment results](../results/asvspoof2021_results.txt)

### Fake-or-Real, normalized version

| Model | Selection criterion | EER | Accuracy | F1 | Precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `orijinal_seed_666` | EER | 1.1392 | 97.95 | 98.01 | 97.18 | 98.86 |
| `orijinal_ocsoftmax_seed_13` | Loss | 0.5485 | 99.42 | 99.43 | 99.41 | 99.45 |
| `transformer_seed_666` | EER | 1.3924 | 98.60 | 98.63 | 98.65 | 98.61 |
| `conformer_seed_7777` | EER | 2.0675 | 97.93 | 97.97 | 98.02 | 97.93 |

[Normalized Fake-or-Real experiment results](../results/for_normalized_results.txt)

## Findings

The baseline had the lowest single-model EER on both ASVspoof evaluation sets.
Its EER increased from 0.1222% on 2019 LA to 7.7064% on 2021 LA. OC-Softmax
had the lowest EER in the normalized Fake-or-Real experiment.

One series of two-second Fake-or-Real runs used the evaluation split for model
selection. [Two-second Fake-or-Real experiment results](../results/for_original_2s_results.txt)
