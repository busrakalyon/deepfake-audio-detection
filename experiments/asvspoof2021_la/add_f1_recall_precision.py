"""
Mevcut skor dosyalarından F1, Recall, Precision hesaplayıp
result_2021_full_ensemble.txt dosyasının ilk bölümünü yeniden yazar.
"""
import os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score

PROTOCOL_PATH  = r"data/raw/asvspoof2021/keys/LA/CM/trial_metadata.txt"
C012_EVAL_FILE = r"data/raw/asvspoof2021/keys/LA/LA-C012-eval.npy"
METRICS_PKG    = r"vendor/asvspoof2021_metrics/eval-package"
SCORE_DIR      = r"outputs/scores/asvspoof2021"
RESULT_FILE    = r"results/asvspoof2021_results.txt"

sys.path.append(METRICS_PKG)
import eval_wrapper as ew

# Protocol
df_p = pd.read_csv(PROTOCOL_PATH, sep=r'\s+', header=None)
fnames = df_p[1].values
keys   = df_p[5].values
labels = df_p[5].apply(lambda x: 1 if x == 'spoof' else 0).values

# C012
C012_buf = ew.load_C012_dict(C012_EVAL_FILE)
C0, C1, C2 = ew.load_C012_value(C012_buf, ['Pooled', 'Pooled'])

def load_scores(name):
    path = os.path.join(SCORE_DIR, f"scores_{name}.txt")
    df = pd.read_csv(path, sep=r'\s+', header=None, names=['fname', 'score'])
    smap = dict(zip(df['fname'].values, df['score'].values))
    return np.array([smap.get(fn, 0.0) for fn in fnames])

def full_metrics(sc):
    bona  = sc[keys == 'bonafide']
    spoof = sc[keys == 'spoof']
    mintDCF, eer = ew.get_mintDCF_eer(bona, spoof, C0, C1, C2)
    _, thresh = ew.get_eer(bona, spoof)
    preds = (sc <= thresh).astype(int)
    acc  = accuracy_score(labels, preds) * 100
    f1   = f1_score(labels, preds) * 100
    rec  = recall_score(labels, preds) * 100
    prec = precision_score(labels, preds) * 100
    return eer, mintDCF, acc, f1, rec, prec

# Tüm modeller
singles = [
    ("Orig_012",      "Orig_012"),
    ("OC_27_Loss",    "OC_27_Loss"),
    ("OC_27_EER",     "OC_27_EER"),
    ("OC_666_EER",    "OC_666_EER"),
    ("Trans_13_Loss", "Trans_13_Loss"),
    ("Trans_13_EER",  "Trans_13_EER"),
    ("Trans_666_Loss","Trans_666_Loss"),
    ("Conf_7777_EER", "Conf_7777_EER"),
    ("Conf_666_Loss", "Conf_666_Loss"),
    ("Conf_666_EER",  "Conf_666_EER"),
]

ensembles = [
    ("OC_Ensemble (666_EER + 27_EER)",      ["OC_666_EER", "OC_27_EER"]),
    ("Trans_Ensemble (666_Loss + 13_Loss)",  ["Trans_666_Loss", "Trans_13_Loss"]),
    ("Conf_Ensemble (666_EER + 7777_EER)",   ["Conf_666_EER", "Conf_7777_EER"]),
]

# Skorları yükle
all_scores = {}
for name, sfile in singles:
    all_scores[name] = load_scores(sfile)

# Mevcut dosyanın "ileri düzey ensemble" bölümünü koru (76. satırdan sonrası)
with open(RESULT_FILE, "r", encoding="utf-8") as f:
    lines = f.readlines()

# 75. satırdan sonrasını (advanced ensemble sonuçları) bul ve koru
advanced_start = None
for i, line in enumerate(lines):
    if "CAPRAZ" in line or "ÇAPRAZ" in line:
        advanced_start = i - 1  # boş satır dahil
        break

advanced_section = ""
if advanced_start:
    advanced_section = "".join(lines[advanced_start:])

# Yeni dosyayı yaz
with open(RESULT_FILE, "w", encoding="utf-8") as f:
    f.write("ASVSPOOF 2021 LA - COMPREHENSIVE TEST RESULTS (FIXED v2)\n")
    f.write("=" * 60 + "\n\n")

    f.write("TEKIL MODEL SONUCLARI\n")
    f.write("-" * 40 + "\n")
    for name, _ in singles:
        eer, tdcf, acc, f1, rec, prec = full_metrics(all_scores[name])
        f.write(f"MODEL: {name}\n")
        f.write(f"  EER:       {eer*100:.4f}%\n")
        f.write(f"  min t-DCF: {tdcf:.4f}\n")
        f.write(f"  Accuracy:  {acc:.2f}%\n")
        f.write(f"  F1-Score:  {f1:.2f}%\n")
        f.write(f"  Precision: {prec:.2f}%\n")
        f.write(f"  Recall:    {rec:.2f}%\n")
        f.write("-" * 40 + "\n")

    f.write("\nENSEMBLE SONUCLARI\n")
    f.write("=" * 40 + "\n")
    for ens_name, members in ensembles:
        avg = np.mean([all_scores[m] for m in members], axis=0)
        eer, tdcf, acc, f1, rec, prec = full_metrics(avg)
        f.write(f"MODEL: {ens_name}\n")
        f.write(f"  EER:       {eer*100:.4f}%\n")
        f.write(f"  min t-DCF: {tdcf:.4f}\n")
        f.write(f"  Accuracy:  {acc:.2f}%\n")
        f.write(f"  F1-Score:  {f1:.2f}%\n")
        f.write(f"  Precision: {prec:.2f}%\n")
        f.write(f"  Recall:    {rec:.2f}%\n")
        f.write("-" * 40 + "\n")

    # İleri düzey ensemble bölümünü geri ekle
    if advanced_section:
        f.write(advanced_section)

print("Tamamlandi! F1, Recall ve Precision eklendi.")
