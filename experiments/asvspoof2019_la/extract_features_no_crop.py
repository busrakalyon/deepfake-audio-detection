import os
import torch
import torchaudio
import argparse
import pandas as pd
import numpy as np
import random
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import WavLMModel, Wav2Vec2Model

# Suppress torchaudio warnings safely
import warnings
warnings.filterwarnings("ignore")

try:
    import static_ffmpeg
    static_ffmpeg.add_paths()
except ImportError:
    pass

class LAExtractionDatasetNoCrop(Dataset):
    def __init__(self, protocol_path, audio_dir):
        self.audio_dir = audio_dir
        df = pd.read_csv(protocol_path, sep=r'\s+', header=None,
                         names=['speaker_id', 'audio_file_name', 'system_id', '-', 'key'])

        self.files = df['audio_file_name'].values

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_name = self.files[idx]
        file_path = os.path.join(self.audio_dir, file_name + '.flac')

        try:
            waveform, sample_rate = torchaudio.load(file_path, backend="soundfile")
            waveform = waveform.to(torch.float32)
        except Exception as e:
            print(f"Failed to load {file_path}: {e}")
            return None

        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)
            waveform = resampler(waveform)

        # SIFIR KIRPMA - Doğrudan dalga boyunu gönder
        waveform = waveform.squeeze(0)
        return waveform, file_name

def collate_fn_dynamic(batch):
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None

    waveforms = [item[0] for item in batch]
    filenames = [item[1] for item in batch]

    # Dinamik padding: En uzun sese göre diğerlerini sıfırla doldurur
    # Bu şekilde batch içinde sadece gerektiği kadar padding yapılır -> Çok hizli!
    lengths = torch.tensor([w.size(0) for w in waveforms])
    padded_waveforms = torch.nn.utils.rnn.pad_sequence(waveforms, batch_first=True, padding_value=0.0)

    # Attention mask oluşturma (Dolu kısımlar 1, boşluklar 0)
    batch_size, max_len = padded_waveforms.size()
    masks = torch.arange(max_len).expand(batch_size, max_len) < lengths.unsqueeze(1)

    return padded_waveforms, masks.long(), filenames

def extract_features(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dr = args.data_root
    if os.path.exists(os.path.join(dr, "LA", "ASVspoof2019_LA_cm_protocols")):
        dr = os.path.join(dr, "LA")

    # Protokol Yollari (LA)
    if args.partition == "train":
        protocol_path = os.path.join(dr, "ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.train.trn.txt")
        audio_dir = os.path.join(dr, "ASVspoof2019_LA_train", "flac")
    elif args.partition == "dev":
        protocol_path = os.path.join(dr, "ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.dev.trl.txt")
        audio_dir = os.path.join(dr, "ASVspoof2019_LA_dev", "flac")
    elif args.partition == "eval":
        protocol_path = os.path.join(dr, "ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.eval.trl.txt")
        audio_dir = os.path.join(dr, "ASVspoof2019_LA_eval", "flac")
    else:
        raise ValueError("Invalid partition")

    if not os.path.exists(protocol_path):
        print(f"Error: Protocol not found: {protocol_path}")
        return

    save_dirs = {}
    for l_idx in args.layer_indices:
        sd = os.path.join(args.output_dir, f"Layer{l_idx}", args.model_type, args.partition)
        os.makedirs(sd, exist_ok=True)
        save_dirs[l_idx] = sd

    print(f"\nModel: {args.model_type.upper()} | Layers: {args.layer_indices} | Partition: {args.partition.upper()}")
    if args.model_type == "wavlm":
        backbone = WavLMModel.from_pretrained("microsoft/wavlm-large", output_hidden_states=True)
    else:
        backbone = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-xls-r-300m", output_hidden_states=True)

    backbone = backbone.to(device)
    if args.fp16:
        backbone = backbone.half()
    backbone.eval()
    for p in backbone.parameters(): p.requires_grad = False

    dataset = LAExtractionDatasetNoCrop(protocol_path, audio_dir)

    # Kalan dosyalari hesapla (Resume/Skip logic)
    missing_files = []
    for fname in dataset.files:
        all_layers_exist = all([os.path.exists(os.path.join(save_dirs[idx], f"{fname}.pt")) for idx in args.layer_indices])
        if not all_layers_exist:
            missing_files.append(fname)

    total = len(dataset.files)
    dataset.files = np.array(missing_files)

    if len(dataset.files) == 0:
        print(f"All {total} files were already extracted. Skipping.")
        return

    print(f"Missing files: {len(dataset.files)} / {total}. Job starting...")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=collate_fn_dynamic)

    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=args.fp16):
            for batch in tqdm(loader, desc=f"Extracting {args.partition}"):
                if batch is None: continue
                waveforms, masks, filenames = batch

                waveforms = waveforms.to(device)
                masks = masks.to(device)

                outputs = backbone(waveforms, attention_mask=masks)

                for l_idx in args.layer_indices:
                    selected_features = outputs.hidden_states[l_idx]

                    # Dinamik boyutlari kaydetme (Kac frame gercek sestense onu al maskeye gore)
                    for j, fname in enumerate(filenames):
                        # Maskede gercek sesin bittigi yeri bul
                        actual_frames = int(masks[j].sum().item())

                        # Convolution stride matematigi (WavLM 320 downsampling yapar)
                        feature_frames = actual_frames // 320
                        if feature_frames <= 0: feature_frames = 1

                        # Sadece GERCEK SESIN denk geldigi frame'leri kes al (Fazla sifirlari cope at)
                        valid_feature = selected_features[j][:feature_frames].clone().cpu().float()

                        save_path = os.path.join(save_dirs[l_idx], f"{fname}.pt")
                        torch.save({'feature': valid_feature}, save_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default=r"data/raw/asvspoof2019")
    parser.add_argument("--output_dir", type=str, default=r"data/features/asvspoof2019_la")
    parser.add_argument("--model_type", type=str, required=True, choices=["wavlm", "xls-r"])
    parser.add_argument("--partition", type=str, required=True, choices=["train", "dev", "eval"])
    parser.add_argument("--batch_size", type=int, default=16) # Yüksek hız
    parser.add_argument("--layer_indices", type=int, nargs='+', required=True)
    parser.add_argument("--fp16", action="store_true")

    args = parser.parse_args()
    extract_features(args)
