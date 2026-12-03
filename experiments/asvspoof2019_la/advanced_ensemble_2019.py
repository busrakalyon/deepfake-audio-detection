"""
2019 LA skor dosyalarından ileri düzey ensemble denemeleri.
Sonuçları result.txt dosyasının sonuna ekler.
"""
import os, sys
import numpy as np
import pandas as pd
from itertools import combinations
from sklearn.metrics import accuracy_score

DATA_ROOT        = r"data/raw/asvspoof2019/LA"
EVAL_METRICS_DIR = r"experiments/asvspoof2019_la/eval_metrics"
SCORE_DIR        = r"outputs/scores/asvspoof2019"
RESULT_FILE      = r"results/asvspoof2019_results.txt"

sys.path.append(EVAL_METRICS_DIR)
import eval_metrics as em
import evaluate_tDCF_asvspoof19 as tdcf_em

PROTO_PATH = os.path.join(DATA_ROOT, "ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.eval.trl.txt")
if not os.path.exists(PROTO_PATH):
    PROTO_PATH = os.path.join(DATA_ROOT, "ASVspoof2019.LA.cm.eval.trl.txt")

df_p = pd.read_csv(PROTO_PATH, sep=r'\s+', header=None,
                    names=['speaker_id', 'audio_file_name', 'system_id', '-', 'key'])
fnames = df_p['audio_file_name'].values
keys   = df_p['key'].values
labels = df_p['key'].apply(lambda x: 1 if x == 'spoof' else 0).values
asv_score_file = os.path.join(EVAL_METRICS_DIR, "ASVspoof2019.LA.asv.eval.gi.trl.scores.txt")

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
    bona, spoof = sc[keys=='bonafide'], sc[keys=='spoof']
    eer, thresh = em.compute_eer(bona, spoof)
    _, min_tdcf = tdcf_em.calculate_tDCF_EER(bona, spoof, asv_score_file)
    preds = (sc <= thresh).astype(int)
    acc = accuracy_score(labels, preds) * 100
    return eer, min_tdcf, acc

def z_norm(sc):
    mu, sigma = np.mean(sc), np.std(sc)
    return (sc - mu) / (sigma + 1e-8)

results = []

# 1. ÇAPRAZ MİMARİ ENSEMBLE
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

# 3. AĞIRLIKLI ENSEMBLE
print("Testing weighted ensembles...")
results.append("\nAĞIRLIKLI ENSEMBLE")
results.append("=" * 50)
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

# 5. OTOMATİK EN İYİ KOMBİNASYON TARAMASI
print("Scanning all 2-model and 3-model combos...")
best_models = ["Orig_012", "OC_27_Loss", "OC_27_EER", "Trans_13_Loss", "Trans_13_EER"]
best_2, best_2_eer = None, 1.0
best_3, best_3_eer = None, 1.0

for combo in combinations(best_models, 2):
    avg = np.mean([score_names[m] for m in combo], axis=0)
    eer, _, _ = calc_eer(avg)
    if eer < best_2_eer: best_2_eer, best_2 = eer, combo

for combo in combinations(best_models, 3):
    avg = np.mean([score_names[m] for m in combo], axis=0)
    eer, _, _ = calc_eer(avg)
    if eer < best_3_eer: best_3_eer, best_3 = eer, combo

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

with open(RESULT_FILE, "a", encoding="utf-8") as f:
    f.write("\n" + "\n".join(results) + "\n")

print(f"Tamamlandi! Sonuclar {RESULT_FILE} dosyasinin sonuna eklendi.")
