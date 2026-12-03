"""
Skor dosyalarından EER ve min t-DCF hesaplayan bağımsız script.
Resmi ASVspoof 2021 eval-package fonksiyonlarını (eval_wrapper) kullanır.

Kullanım:
  python compute_eer_from_scores.py --score scores_2021_final/scores_Orig_012.txt
  python compute_eer_from_scores.py --score scores_2021_final/scores_OC_27_EER.txt scores_2021_final/scores_OC_666_EER.txt --ensemble
"""
import os, sys, argparse
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

PROTOCOL_PATH = r"data/raw/asvspoof2021/keys/LA/CM/trial_metadata.txt"
C012_EVAL_FILE = r"data/raw/asvspoof2021/keys/LA/LA-C012-eval.npy"
METRICS_PKG = r"vendor/asvspoof2021_metrics/eval-package"

sys.path.append(METRICS_PKG)
import eval_metrics as em
import eval_wrapper as ew

def load_scores(score_path):
    df = pd.read_csv(score_path, sep=r'\s+', header=None, names=['fname', 'score'])
    return dict(zip(df['fname'].values, df['score'].values))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", nargs='+', required=True, help="Score file path(s)")
    parser.add_argument("--ensemble", action="store_true", help="Average scores from multiple files")
    args = parser.parse_args()

    # Load protocol
    df_p = pd.read_csv(PROTOCOL_PATH, sep=r'\s+', header=None)
    fnames = df_p[1].values
    keys = df_p[5].values
    labels = df_p[5].apply(lambda x: 1 if x == 'spoof' else 0).values

    # Load and align scores
    if args.ensemble and len(args.score) > 1:
        all_maps = [load_scores(sp) for sp in args.score]
        aligned = np.array([np.mean([sm.get(fn, 0.0) for sm in all_maps]) for fn in fnames])
        name = " + ".join([os.path.basename(s).replace("scores_","").replace(".txt","") for s in args.score])
    else:
        sm = load_scores(args.score[0])
        aligned = np.array([sm.get(fn, 0.0) for fn in fnames])
        name = os.path.basename(args.score[0])

    bonafide_scores = aligned[keys == 'bonafide']
    spoof_scores = aligned[keys == 'spoof']

    # Load C012 using OFFICIAL wrapper
    C012_buf = ew.load_C012_dict(C012_EVAL_FILE)
    C0, C1, C2 = ew.load_C012_value(C012_buf, ['Pooled', 'Pooled'])

    # Compute EER and min t-DCF using OFFICIAL wrapper
    mintDCF, eer = ew.get_mintDCF_eer(bonafide_scores, spoof_scores, C0, C1, C2)

    # Accuracy at EER threshold
    _, thresh = ew.get_eer(bonafide_scores, spoof_scores)
    preds = (aligned <= thresh).astype(int)

    print(f"Model: {name}")
    print(f"  EER: {eer*100:.4f}%")
    print(f"  min t-DCF: {mintDCF:.4f}")
    print(f"  Accuracy: {accuracy_score(labels, preds)*100:.2f}%")

if __name__ == "__main__":
    main()
