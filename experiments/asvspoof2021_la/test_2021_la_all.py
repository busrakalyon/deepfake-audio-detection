"""
ASVspoof 2021 LA - Tüm Modellerin On-The-Fly Testi (FIXED v2)
==============================================================
Referans proje (2021LA/deepfake-audio-detection-main) ile birebir uyumlu.
Düzeltmeler:
  1. Skor = logits[:, 0] - logits[:, 1] (LLR, softmax DEĞİL)
  2. Backbone FP16 (half precision)
  3. Attention mask KULLANILMIYOR (referans projeyle aynı)

Kullanım:
  python test_2021_la_all.py              # Tam test (181k dosya)
  python test_2021_la_all.py --dry-run    # Hızlı doğrulama (160 dosya)
"""
import os, sys, argparse, importlib.util
import torch
import numpy as np
import pandas as pd
import torchaudio
import soundfile as sf
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import WavLMModel, Wav2Vec2Model
from sklearn.metrics import accuracy_score

# ========================== PATHS ==========================
DATA_ROOT       = r"data/raw/asvspoof2021/audio"
PROTOCOL_PATH   = r"data/raw/asvspoof2021/keys/LA/CM/trial_metadata.txt"
C012_EVAL_FILE  = r"data/raw/asvspoof2021/keys/LA/LA-C012-eval.npy"
METRICS_PKG     = r"vendor/asvspoof2021_metrics/eval-package"
BASE_DIR        = r"asvspoof2021"
RESULT_FILE     = r"results/asvspoof2021_results.txt"
SCORE_DIR       = r"outputs/scores/asvspoof2021"
os.makedirs(SCORE_DIR, exist_ok=True)

# ========================== PARAMS ==========================
BATCH_SIZE     = 16
MAX_LEN_AUDIO  = 64000

# ========================== OFFICIAL METRICS ==========================
sys.path.append(METRICS_PKG)
import eval_metrics as em
import eval_wrapper as ew

C012_buf = ew.load_C012_dict(C012_EVAL_FILE)
C0, C1, C2 = ew.load_C012_value(C012_buf, ['Pooled', 'Pooled'])

# ========================== MODEL CONFIGS ==========================
PROJECT = r"."
MODELS = [
    # (İsim, fusion_model.py yolu, checkpoint yolu, tip)
    # --- Orijinal ---
    ("Orig_012",
     r"experiments/asvspoof2019_la/baseline/fusion_model.py",
     r"models/asvspoof2019/baseline/best_fusion_model_0.12.pth",
     "standard"),
    # --- OC-Softmax ---
    ("OC_27_Loss",
     r"experiments/asvspoof2019_la/ocsoftmax/fusion_model.py",
     r"models/asvspoof2019/ocsoftmax/checkpoints_orijinal_OC_LA_seed_27_B16/best_model_loss_epoch13.pth",
     "oc"),
    ("OC_27_EER",
     r"experiments/asvspoof2019_la/ocsoftmax/fusion_model.py",
     r"models/asvspoof2019/ocsoftmax/checkpoints_orijinal_OC_LA_seed_27_B16/best_model_eer_epoch12.pth",
     "oc"),
    ("OC_666_EER",
     r"experiments/asvspoof2019_la/ocsoftmax/fusion_model.py",
     r"models/asvspoof2019/ocsoftmax/checkpoints_orijinal_OC_LA_seed_666_B16/best_model_eer_epoch14.pth",
     "oc"),
    # --- Transformer ---
    ("Trans_13_Loss",
     r"experiments/asvspoof2019_la/transformer/fusion_model.py",
     r"models/asvspoof2019/transformer/checkpoints_trans_OC_LA_seed_13_B16/best_model_loss_epoch14.pth",
     "oc"),
    ("Trans_13_EER",
     r"experiments/asvspoof2019_la/transformer/fusion_model.py",
     r"models/asvspoof2019/transformer/checkpoints_trans_OC_LA_seed_13_B16/best_model_eer_epoch5.pth",
     "oc"),
    ("Trans_666_Loss",
     r"experiments/asvspoof2019_la/transformer/fusion_model.py",
     r"models/asvspoof2019/transformer/checkpoints_trans_OC_LA_seed_666_B16/best_model_loss_epoch8.pth",
     "oc"),
    # --- Conformer ---
    ("Conf_7777_EER",
     r"experiments/asvspoof2019_la/conformer/fusion_model.py",
     r"models/asvspoof2019/conformer/checkpoints_conformer_OC_LA_seed_7777_B16/best_model_eer_epoch5.pth",
     "oc"),
    ("Conf_666_Loss",
     r"experiments/asvspoof2019_la/conformer/fusion_model.py",
     r"models/asvspoof2019/conformer/checkpoints_conformer_OC_LA_seed_666_B16/best_model_loss_epoch13.pth",
     "oc"),
    ("Conf_666_EER",
     r"experiments/asvspoof2019_la/conformer/fusion_model.py",
     r"models/asvspoof2019/conformer/checkpoints_conformer_OC_LA_seed_666_B16/best_model_eer_epoch13.pth",
     "oc"),
]

ENSEMBLES = [
    ("OC_Ensemble (666_EER + 27_EER)",      ["OC_666_EER",    "OC_27_EER"]),
    ("Trans_Ensemble (666_Loss + 13_Loss)",  ["Trans_666_Loss", "Trans_13_Loss"]),
    ("Conf_Ensemble (666_EER + 7777_EER)",   ["Conf_666_EER",  "Conf_7777_EER"]),
]

# ========================== DATASET ==========================
class ASV2021Dataset(Dataset):
    """Referans proje (dataset_fusion_on_the_fly.py) ile birebir aynı mantık."""
    def __init__(self, protocol_path, audio_dir, max_len=64000):
        self.audio_dir = audio_dir
        self.max_len = max_len
        df = pd.read_csv(protocol_path, sep=r'\s+', header=None)
        self.files  = df[1].values
        self.labels = df[5].apply(lambda x: 1 if x == 'spoof' else 0).values
        self.keys   = df[5].values

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        fpath = os.path.join(self.audio_dir, fname + '.flac')

        waveform = self._load_audio(fpath)

        # Pad veya Truncate (referans ile aynı, attention mask YOK)
        if waveform.shape[1] < self.max_len:
            padding = self.max_len - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, padding))
        else:
            waveform = waveform[:, :self.max_len]

        return waveform.squeeze(0), torch.tensor(self.labels[idx]), fname, self.keys[idx]

    def _load_audio(self, file_path):
        # Yöntem 1: soundfile
        try:
            data, sr = sf.read(file_path)
            if data.ndim > 1: data = data.mean(axis=1)
            waveform = torch.from_numpy(data).float().unsqueeze(0)
            if sr != 16000: waveform = torchaudio.functional.resample(waveform, sr, 16000)
            return waveform
        except: pass

        # Yöntem 2: torchaudio (soundfile backend)
        try:
            waveform, sr = torchaudio.load(file_path, backend="soundfile")
            waveform = waveform.to(torch.float32)
            if sr != 16000: waveform = torchaudio.functional.resample(waveform, sr, 16000)
            return waveform
        except: pass

        # Yöntem 3: torchaudio (default backend)
        try:
            waveform, sr = torchaudio.load(file_path)
            waveform = waveform.to(torch.float32)
            if sr != 16000: waveform = torchaudio.functional.resample(waveform, sr, 16000)
            return waveform
        except: pass

        # Yöntem 4: pydub
        try:
            import static_ffmpeg
            static_ffmpeg.add_paths()
            from pydub import AudioSegment
            audio = AudioSegment.from_file(file_path)
            data = np.array(audio.get_array_of_samples()).astype(np.float32) / 32768.0
            if audio.channels > 1: data = data.reshape((-1, audio.channels)).mean(axis=1)
            waveform = torch.from_numpy(data).float().unsqueeze(0)
            if audio.frame_rate != 16000:
                waveform = torchaudio.functional.resample(waveform, audio.frame_rate, 16000)
            return waveform
        except: pass

        # Hiçbiri olmazsa scripti durdur
        raise RuntimeError(f"HATA: {file_path} hiçbir yöntemle okunamadı! Script durduruluyor.")

def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None
    return (torch.stack([b[0] for b in batch]),
            torch.stack([b[1] for b in batch]),
            [b[2] for b in batch],
            [b[3] for b in batch])

# ========================== HELPERS ==========================
def load_fusion_model(module_path, cp_path, device, mtype):
    spec = importlib.util.spec_from_file_location("fusion_model", module_path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if mtype == "standard":
        m = mod.FusionDeepfakeDetector(input_dim=1024, num_classes=2, drop_prob=0.1)
    else:
        m = mod.FusionDeepfakeDetector(input_dim=1024, embedding_dim=256, drop_prob=0.1)
    ckpt = torch.load(cp_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        m.load_state_dict(ckpt['model_state_dict'])
    else:
        m.load_state_dict(ckpt)
    return m.to(device).eval()

def extract_features_on_the_fly(model, waveform, layer_indices=[6, 10]):
    """Referans projedeki extract_features_on_the_fly ile birebir aynı."""
    outputs = model(waveform.half(), output_hidden_states=True)
    features = []
    for l_idx in layer_indices:
        feat = outputs.hidden_states[l_idx].float()  # Fusion model float32 bekler
        features.append(feat)
    return features

def save_scores(fnames, scores, path):
    with open(path, "w") as f:
        for fn, s in zip(fnames, scores):
            f.write(f"{fn} {s:.6f}\n")

# ========================== MAIN ==========================
def main(dry_run=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Dataset & Loader
    ds = ASV2021Dataset(PROTOCOL_PATH, os.path.join(DATA_ROOT, "flac"))
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                    num_workers=0 if dry_run else 4, collate_fn=collate_fn)

    # Backbone modelleri yükle (FP16, referans ile aynı)
    print("Loading WavLM-Large (FP16)...")
    wavlm = WavLMModel.from_pretrained("microsoft/wavlm-large").to(device)
    wavlm.half()  # FP16
    wavlm.eval()

    print("Loading XLS-R-300M (FP16)...")
    xlsr = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-xls-r-300m").to(device)
    xlsr.half()  # FP16
    xlsr.eval()

    # Fusion modelleri yükle
    print(f"Loading {len(MODELS)} fusion models...")
    loaded = [(cfg[0], load_fusion_model(cfg[1], cfg[2], device, cfg[3]), cfg[3])
              for cfg in MODELS]

    # Skor toplama
    scores = {cfg[0]: [] for cfg in MODELS}
    fnames_all = []

    # ===================== INFERENCE =====================
    limit = 10 if dry_run else len(dl)
    with torch.no_grad():
        for i, batch_data in enumerate(tqdm(dl, total=limit, desc="Inference")):
            if dry_run and i >= 10:
                break
            if batch_data is None:
                continue

            wav, lbl, fnames, bkeys = batch_data
            wav = wav.to(device)

            # Referans ile birebir aynı: attention_mask YOK, FP16, output_hidden_states=True
            wavlm_feats = extract_features_on_the_fly(wavlm, wav, [6, 10])
            xlsr_feats  = extract_features_on_the_fly(xlsr, wav, [6, 10])

            f1 = wavlm_feats[0]  # WavLM Layer 6
            f2 = wavlm_feats[1]  # WavLM Layer 10
            f3 = xlsr_feats[0]   # XLS-R Layer 6
            f4 = xlsr_feats[1]   # XLS-R Layer 10

            for name, model, mtype in loaded:
                out = model(f1, f2, f3, f4)
                if mtype == "standard":
                    # CRITICAL FIX: LLR skoru (referans ile aynı)
                    sc = out[:, 0] - out[:, 1]
                else:
                    # OC-Softmax modelleri zaten tek skor üretir
                    sc = out.flatten()
                scores[name].extend(sc.cpu().numpy().tolist())

            fnames_all.extend(fnames)

    # ===================== REPORTING =====================
    print("Computing metrics...")
    keys_all = np.array(ds.keys[:len(fnames_all)], dtype=str)
    gt_all   = np.array(ds.labels[:len(fnames_all)])

    with open(RESULT_FILE, "w", encoding="utf-8") as f:
        f.write("ASVSPOOF 2021 LA - COMPREHENSIVE TEST RESULTS (FIXED v2)\n")
        f.write("=" * 60 + "\n\n")

        def report(name, sc_list):
            sc = np.array(sc_list)
            bona  = sc[keys_all == 'bonafide']
            spoof = sc[keys_all == 'spoof']

            # Resmi EER ve min t-DCF
            mintDCF, eer = ew.get_mintDCF_eer(bona, spoof, C0, C1, C2)
            _, thresh = ew.get_eer(bona, spoof)

            # Accuracy
            preds = (sc <= thresh).astype(int)
            acc = accuracy_score(gt_all, preds) * 100

            f.write(f"MODEL: {name}\n")
            f.write(f"  EER:       {eer*100:.4f}%\n")
            f.write(f"  min t-DCF: {mintDCF:.4f}\n")
            f.write(f"  Accuracy:  {acc:.2f}%\n")
            f.write("-" * 40 + "\n")

            # Skor dosyası kaydet
            if not dry_run:
                safe = name.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "_")
                save_scores(fnames_all, sc, os.path.join(SCORE_DIR, f"scores_{safe}.txt"))

        # --- Tekil Modeller ---
        f.write("TEKIL MODEL SONUCLARI\n" + "-" * 40 + "\n")
        for name, _, _ in loaded:
            report(name, scores[name])

        # --- Ensemble Modeller ---
        f.write("\nENSEMBLE SONUCLARI\n" + "=" * 40 + "\n")
        for ens_name, members in ENSEMBLES:
            avg = np.mean([np.array(scores[m]) for m in members], axis=0)
            report(ens_name, avg)

    print(f"\nTamamlandi! Sonuclar: {RESULT_FILE}")
    print(f"Skor dosyalari: {SCORE_DIR}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="Sadece 10 batch ile hizli dogrulama")
    main(dry_run=parser.parse_args().dry_run)
