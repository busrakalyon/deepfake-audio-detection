"""
ASVspoof 2019 LA ve 2021 LA - TÜM MODELLER İÇİN Saldırı Türüne Göre EER Analizi
"""
import os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score

EVAL_METRICS_2019 = r"experiments/asvspoof2019_la/eval_metrics"
sys.path.append(EVAL_METRICS_2019)
import eval_metrics as em

SINGLES = ["Orig_012", "OC_27_Loss", "OC_27_EER", "OC_666_EER",
           "Trans_13_Loss", "Trans_13_EER", "Trans_666_Loss",
           "Conf_7777_EER", "Conf_666_Loss", "Conf_666_EER"]

ENSEMBLES = {
    "OC_Ensemble_666_EER___27_EER": ("OC_666_EER", "OC_27_EER"),
    "Trans_Ensemble_666_Loss___13_Loss": ("Trans_666_Loss", "Trans_13_Loss"),
    "Conf_Ensemble_666_EER___7777_EER": ("Conf_666_EER", "Conf_7777_EER"),
}

def load_scores(score_dir, name, fnames):
    path = os.path.join(score_dir, f"scores_{name}.txt")
    df = pd.read_csv(path, sep=r'\s+', header=None, names=['fname', 'score'])
    smap = dict(zip(df['fname'].values, df['score'].values))
    return np.array([smap.get(fn, 0.0) for fn in fnames])

def attack_table(model_name, scores, bonafide_scores, df_spoof, df_all, attacks, keys, labels):
    lines = []
    lines.append(f"\nMODEL: {model_name}")
    lines.append("=" * 90)
    lines.append(f"{'Attack':<10} {'EER(%)':<10} {'ACC(%)':<10} {'Prec(%)':<10} {'Rec(%)':<10} {'F1(%)':<10} {'Trials':<10}")
    lines.append("-" * 90)

    for atk in attacks:
        spoof_idx = df_spoof[df_spoof['attack_id'] == atk].index
        spoof_sc = scores[spoof_idx]
        bona_idx = df_all[df_all['key'] == 'bonafide'].index

        if len(spoof_sc) == 0:
            continue

        eer, thresh = em.compute_eer(bonafide_scores, spoof_sc)

        # Subset for acc/f1 etc
        subset_idx = np.concatenate([bona_idx.values, spoof_idx.values])
        subset_sc = scores[subset_idx]
        subset_gt = labels[subset_idx]
        preds = (subset_sc <= thresh).astype(int)

        acc = accuracy_score(subset_gt, preds) * 100
        prec = precision_score(subset_gt, preds, zero_division=0) * 100
        rec = recall_score(subset_gt, preds, zero_division=0) * 100
        f1 = f1_score(subset_gt, preds, zero_division=0) * 100
        trials = len(subset_idx)

        lines.append(f"{atk:<10} {eer*100:<10.4f} {acc:<10.2f} {prec:<10.2f} {rec:<10.2f} {f1:<10.2f} {trials:<10}")

    # ALL
    all_spoof_sc = scores[df_spoof.index]
    eer_all, thresh_all = em.compute_eer(bonafide_scores, all_spoof_sc)
    preds_all = (scores <= thresh_all).astype(int)
    lines.append("-" * 90)
    lines.append(f"{'ALL':<10} {eer_all*100:<10.4f} {accuracy_score(labels, preds_all)*100:<10.2f} "
                 f"{precision_score(labels, preds_all, zero_division=0)*100:<10.2f} "
                 f"{recall_score(labels, preds_all, zero_division=0)*100:<10.2f} "
                 f"{f1_score(labels, preds_all, zero_division=0)*100:<10.2f} {len(labels):<10}")
    lines.append("=" * 90)
    return lines

# ========================== 2019 LA ==========================
def run_2019():
    DATA_ROOT = r"data/raw/asvspoof2019/LA"
    SCORE_DIR = r"outputs/scores/asvspoof2019"
    RESULT_FILE = r"results/asvspoof2019_attack_breakdown.txt"

    proto = os.path.join(DATA_ROOT, "ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.eval.trl.txt")
    if not os.path.exists(proto):
        proto = os.path.join(DATA_ROOT, "ASVspoof2019.LA.cm.eval.trl.txt")

    df = pd.read_csv(proto, sep=r'\s+', header=None,
                     names=['speaker_id', 'audio_file_name', 'dash', 'attack_id', 'key'])
    df = df.reset_index(drop=True)
    fnames = df['audio_file_name'].values
    keys = df['key'].values
    labels = df['key'].apply(lambda x: 1 if x == 'spoof' else 0).values
    df_spoof = df[df['key'] == 'spoof']
    attacks = sorted(df_spoof['attack_id'].unique())

    # Load all scores
    all_scores = {}
    for name in SINGLES:
        all_scores[name] = load_scores(SCORE_DIR, name, fnames)
    for ens_name, (m1, m2) in ENSEMBLES.items():
        all_scores[ens_name] = (all_scores[m1] + all_scores[m2]) / 2.0

    output = []
    output.append("ASVSPOOF 2019 LA - TÜM MODELLER SALDIRI TÜRÜNE GÖRE SONUÇLAR")
    output.append("=" * 90)

    for name in SINGLES:
        bonafide_sc = all_scores[name][df['key'] == 'bonafide']
        lines = attack_table(name, all_scores[name], bonafide_sc, df_spoof, df, attacks, keys, labels)
        output.extend(lines)

    output.append("\n\nENSEMBLE MODELLER")
    ens_display = {
        "OC_Ensemble_666_EER___27_EER": "OC_Ensemble (666_EER + 27_EER)",
        "Trans_Ensemble_666_Loss___13_Loss": "Trans_Ensemble (666_Loss + 13_Loss)",
        "Conf_Ensemble_666_EER___7777_EER": "Conf_Ensemble (666_EER + 7777_EER)",
    }
    for ens_name in ENSEMBLES:
        bonafide_sc = all_scores[ens_name][df['key'] == 'bonafide']
        lines = attack_table(ens_display[ens_name], all_scores[ens_name], bonafide_sc, df_spoof, df, attacks, keys, labels)
        output.extend(lines)

    with open(RESULT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(output) + "\n")
    print(f"2019 LA: {RESULT_FILE}")

# ========================== 2021 LA ==========================
def run_2021():
    METRICS_PKG = r"vendor/asvspoof2021_metrics/eval-package"
    if METRICS_PKG not in sys.path: sys.path.append(METRICS_PKG)

    SCORE_DIR = r"outputs/scores/asvspoof2021"
    PROTO_PATH = r"data/raw/asvspoof2021/keys/LA/CM/trial_metadata.txt"
    RESULT_FILE = r"results/asvspoof2021_attack_breakdown.txt"

    df = pd.read_csv(PROTO_PATH, sep=r'\s+', header=None)
    df.columns = ['speaker', 'fname', 'codec', 'channel', 'attack_id', 'key', 'trim', 'subset']
    df = df.reset_index(drop=True)
    fnames = df['fname'].values
    keys = df['key'].values
    labels = df['key'].apply(lambda x: 1 if x == 'spoof' else 0).values
    df_spoof = df[df['key'] == 'spoof']
    attacks = sorted(df_spoof['attack_id'].unique())

    all_scores = {}
    for name in SINGLES:
        all_scores[name] = load_scores(SCORE_DIR, name, fnames)
    for ens_name, (m1, m2) in ENSEMBLES.items():
        all_scores[ens_name] = (all_scores[m1] + all_scores[m2]) / 2.0

    output = []
    output.append("ASVSPOOF 2021 LA - TÜM MODELLER SALDIRI TÜRÜNE GÖRE SONUÇLAR")
    output.append("=" * 90)

    for name in SINGLES:
        bonafide_sc = all_scores[name][df['key'] == 'bonafide']
        lines = attack_table(name, all_scores[name], bonafide_sc, df_spoof, df, attacks, keys, labels)
        output.extend(lines)

    output.append("\n\nENSEMBLE MODELLER")
    ens_display = {
        "OC_Ensemble_666_EER___27_EER": "OC_Ensemble (666_EER + 27_EER)",
        "Trans_Ensemble_666_Loss___13_Loss": "Trans_Ensemble (666_Loss + 13_Loss)",
        "Conf_Ensemble_666_EER___7777_EER": "Conf_Ensemble (666_EER + 7777_EER)",
    }
    for ens_name in ENSEMBLES:
        bonafide_sc = all_scores[ens_name][df['key'] == 'bonafide']
        lines = attack_table(ens_display[ens_name], all_scores[ens_name], bonafide_sc, df_spoof, df, attacks, keys, labels)
        output.extend(lines)

    with open(RESULT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(output) + "\n")
    print(f"2021 LA: {RESULT_FILE}")

if __name__ == "__main__":
    print("2019 LA analiz ediliyor...")
    run_2019()
    print("\n2021 LA analiz ediliyor...")
    run_2021()
    print("\nTamamlandi!")
