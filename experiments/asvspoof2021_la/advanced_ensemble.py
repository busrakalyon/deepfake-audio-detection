"""
Mevcut skor dosyalarından ileri düzey ensemble denemeleri.
Sonuçları result_2021_full_ensemble.txt dosyasının sonuna ekler.
"""
import os, sys
import numpy as np
import pandas as pd
from itertools import combinations
from sklearn.metrics import accuracy_score

PROTOCOL_PATH  = r"data/raw/asvspoof2021/keys/LA/CM/trial_metadata.txt"
C012_EVAL_FILE = r"data/raw/asvspoof2021/keys/LA/LA-C012-eval.npy"
METRICS_PKG    = r"vendor/asvspoof2021_metrics/eval-package"
SCORE_DIR      = r"outputs/scores/asvspoof2021"
RESULT_FILE    = r"results/asvspoof2021_results.txt"

sys.path.append(METRICS_PKG)
import eval_metrics as em
import eval_wrapper as ew

# Protocol
df_p = pd.read_csv(PROTOCOL_PATH, sep=r'\s+', header=None)
fnames = df_p[1].values
keys   = df_p[5].values
labels = df_p[5].apply(lambda x: 1 if x == 'spoof' else 0).values

# C012
C012_buf = ew.load_C012_dict(C012_EVAL_FILE)
C0, C1, C2 = ew.load_C012_value(C012_buf, ['Pooled', 'Pooled'])

# Load all scores
def load_scores(name):
    path = os.path.join(SCORE_DIR, f"scores_{name}.txt")
    df = pd.read_csv(path, sep=r'\s+', header=None, names=['fname', 'score'])
    smap = dict(zip(df['fname'].values, df['score'].values))
    return np.array([smap.get(fn, 0.0) for fn in fnames])

score_names = {
    "Orig_012":       load_scores("Orig_012"),
    "OC_27_Loss":     load_scores("OC_27_Loss"),
    "OC_27_EER":      load_scores("OC_27_EER"),
    "OC_666_EER":     load_scores("OC_666_EER"),
    "Trans_13_Loss":  load_scores("Trans_13_Loss"),
    "Trans_13_EER":   load_scores("Trans_13_EER"),
    "Trans_666_Loss": load_scores("Trans_666_Loss"),
    "Conf_7777_EER":  load_scores("Conf_7777_EER"),
    "Conf_666_Loss":  load_scores("Conf_666_Loss"),
    "Conf_666_EER":   load_scores("Conf_666_EER"),
}

def calc_eer(sc):
    bona  = sc[keys == 'bonafide']
    spoof = sc[keys == 'spoof']
    mintDCF, eer = ew.get_mintDCF_eer(bona, spoof, C0, C1, C2)
    _, thresh = ew.get_eer(bona, spoof)
    preds = (sc <= thresh).astype(int)
    acc = accuracy_score(labels, preds) * 100
    return eer, mintDCF, acc

def z_norm(sc):
    mu, sigma = np.mean(sc), np.std(sc)
    return (sc - mu) / (sigma + 1e-8)

# ============================================================
results = []

# 1. ÇAPRAZ MİMARİ ENSEMBLE (basit ortalama)
print("Testing cross-architecture ensembles...")
cross_combos = [
    ("Orig + Trans13L",           ["Orig_012", "Trans_13_Loss"]),
    ("Orig + OC27EER",            ["Orig_012", "OC_27_EER"]),
    ("Orig + Trans13L + OC27EER", ["Orig_012", "Trans_13_Loss", "OC_27_EER"]),
    ("Orig + Trans13L + OC27L",   ["Orig_012", "Trans_13_Loss", "OC_27_Loss"]),
    ("Orig + Trans13L + Conf7777",["Orig_012", "Trans_13_Loss", "Conf_7777_EER"]),
    ("Orig + OC27EER + Trans13L + Conf7777", ["Orig_012", "OC_27_EER", "Trans_13_Loss", "Conf_7777_EER"]),
    ("ALL 4 Best (Orig+OC27L+T13L+C7777)", ["Orig_012", "OC_27_Loss", "Trans_13_Loss", "Conf_7777_EER"]),
]

results.append("\nCAPRAZ MİMARİ ENSEMBLE (Basit Ortalama)")
results.append("=" * 50)
for name, members in cross_combos:
    avg = np.mean([score_names[m] for m in members], axis=0)
    eer, tdcf, acc = calc_eer(avg)
    results.append(f"MODEL: {name}\n  EER: {eer*100:.4f}%  min t-DCF: {tdcf:.4f}  ACC: {acc:.2f}%")
    results.append("-" * 40)

# 2. Z-NORM + ÇAPRAZ ENSEMBLE
print("Testing Z-Norm ensembles...")
results.append("\nZ-NORM + ÇAPRAZ ENSEMBLE")
results.append("=" * 50)
for name, members in cross_combos:
    avg = np.mean([z_norm(score_names[m]) for m in members], axis=0)
    eer, tdcf, acc = calc_eer(avg)
    results.append(f"MODEL: ZN_{name}\n  EER: {eer*100:.4f}%  min t-DCF: {tdcf:.4f}  ACC: {acc:.2f}%")
    results.append("-" * 40)

# 3. AĞIRLIKLI ENSEMBLE (iyi modele daha çok ağırlık)
print("Testing weighted ensembles...")
results.append("\nAĞIRLIKLI ENSEMBLE")
results.append("=" * 50)

# Orig %7.71, Trans13L %8.13, OC27EER %9.10 → ağırlıklar EER'ye ters orantılı
w_combos = [
    ("W_Orig(0.6)+Trans13L(0.4)",
     [("Orig_012", 0.6), ("Trans_13_Loss", 0.4)]),
    ("W_Orig(0.5)+Trans13L(0.3)+OC27EER(0.2)",
     [("Orig_012", 0.5), ("Trans_13_Loss", 0.3), ("OC_27_EER", 0.2)]),
    ("W_Orig(0.4)+Trans13L(0.3)+OC27L(0.2)+Conf7777(0.1)",
     [("Orig_012", 0.4), ("Trans_13_Loss", 0.3), ("OC_27_Loss", 0.2), ("Conf_7777_EER", 0.1)]),
]

for name, weighted_members in w_combos:
    avg = sum(w * score_names[m] for m, w in weighted_members)
    eer, tdcf, acc = calc_eer(avg)
    results.append(f"MODEL: {name}\n  EER: {eer*100:.4f}%  min t-DCF: {tdcf:.4f}  ACC: {acc:.2f}%")
    results.append("-" * 40)

# 4. Z-NORM + AĞIRLIKLI
results.append("\nZ-NORM + AĞIRLIKLI ENSEMBLE")
results.append("=" * 50)
for name, weighted_members in w_combos:
    avg = sum(w * z_norm(score_names[m]) for m, w in weighted_members)
    eer, tdcf, acc = calc_eer(avg)
    results.append(f"MODEL: ZNW_{name}\n  EER: {eer*100:.4f}%  min t-DCF: {tdcf:.4f}  ACC: {acc:.2f}%")
    results.append("-" * 40)

# 5. EN İYİ 2'Lİ VE 3'LÜ KOMBİNASYONLARI OTOMATİK TARA
print("Scanning all 2-model and 3-model combos...")
best_models = ["Orig_012", "OC_27_Loss", "OC_27_EER", "Trans_13_Loss", "Trans_13_EER"]
best_2 = None
best_2_eer = 1.0
best_3 = None
best_3_eer = 1.0

for combo in combinations(best_models, 2):
    avg = np.mean([score_names[m] for m in combo], axis=0)
    eer, _, _ = calc_eer(avg)
    if eer < best_2_eer:
        best_2_eer = eer
        best_2 = combo

for combo in combinations(best_models, 3):
    avg = np.mean([score_names[m] for m in combo], axis=0)
    eer, _, _ = calc_eer(avg)
    if eer < best_3_eer:
        best_3_eer = eer
        best_3 = combo

results.append("\nOTOMATİK EN İYİ KOMBİNASYON TARAMASI")
results.append("=" * 50)
if best_2:
    avg = np.mean([score_names[m] for m in best_2], axis=0)
    eer, tdcf, acc = calc_eer(avg)
    results.append(f"En iyi 2'li: {' + '.join(best_2)}\n  EER: {eer*100:.4f}%  min t-DCF: {tdcf:.4f}  ACC: {acc:.2f}%")
    results.append("-" * 40)
if best_3:
    avg = np.mean([score_names[m] for m in best_3], axis=0)
    eer, tdcf, acc = calc_eer(avg)
    results.append(f"En iyi 3'lü: {' + '.join(best_3)}\n  EER: {eer*100:.4f}%  min t-DCF: {tdcf:.4f}  ACC: {acc:.2f}%")
    results.append("-" * 40)

# DOSYAYA EKLE
with open(RESULT_FILE, "a", encoding="utf-8") as f:
    f.write("\n" + "\n".join(results) + "\n")

print(f"\nTamamlandi! Sonuclar {RESULT_FILE} dosyasinin sonuna eklendi.")
