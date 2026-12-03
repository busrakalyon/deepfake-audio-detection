import os
import torch
import torchaudio
import argparse
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import WavLMModel, Wav2Vec2Model

# Suppress torchaudio warnings
import warnings
warnings.filterwarnings("ignore")

class FoRExtractionDataset(Dataset):
    def __init__(self, protocol_path, audio_root, partition):
        self.audio_dir = os.path.join(audio_root, partition)
        df = pd.read_csv(protocol_path, sep=r'\s+', header=None,
                         names=['speaker_id', 'audio_file_name', 'system_id', '-', 'key'])

        self.files = df['audio_file_name'].values
        self.keys = df['key'].values # bonafide or spoof

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_name = self.files[idx]
        key = self.keys[idx]

        # Determine path and clean file name (protocol has real_ or fake_ prefix)
        if file_name.startswith('real_'):
            orig_name = file_name[5:]
            folder = 'real'
        elif file_name.startswith('fake_'):
            orig_name = file_name[5:]
            folder = 'fake'
        else:
            # Fallback for old protocols
            orig_name = file_name
            folder = 'real' if key == 'bonafide' else 'fake'

        file_path = os.path.join(self.audio_dir, folder, orig_name + '.wav')

        try:
            waveform, sample_rate = torchaudio.load(file_path, backend="soundfile")
            waveform = waveform.to(torch.float32)
        except Exception as e:
            print(f"Failed to load {file_path}: {e}")
            return None

        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)
            waveform = resampler(waveform)

        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        waveform = waveform.squeeze(0)

        # TRUNCATE TO 2 SECONDS (32000 samples @ 16kHz) to prevent OOM
        max_samples = 16000 * 2
        if waveform.shape[0] > max_samples:
            waveform = waveform[:max_samples]

        return waveform, file_name

def collate_fn_dynamic(batch):
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None

    waveforms = [item[0] for item in batch]
    filenames = [item[1] for item in batch]

    lengths = torch.tensor([w.size(0) for w in waveforms])
    padded_waveforms = torch.nn.utils.rnn.pad_sequence(waveforms, batch_first=True, padding_value=0.0)

    batch_size, max_len = padded_waveforms.size()
    masks = torch.arange(max_len).expand(batch_size, max_len) < lengths.unsqueeze(1)

    return padded_waveforms, masks.long(), filenames

def extract_features(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Map partition names: FoR has training, validation, testing.
    # Protocol names: For_train.txt corresponds to training, etc.
    if args.partition == "train":
        partition_name = "training"
    elif args.partition == "dev":
        partition_name = "validation"
    elif args.partition == "eval":
        partition_name = "testing"
    else:
        raise ValueError("Invalid partition")

    protocol_path = os.path.join(args.protocol_root, f"for_{args.partition}.txt")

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

    dataset = FoRExtractionDataset(protocol_path, args.data_root, partition_name)

    # Resume Skip Logic
    missing_indices = []
    for idx, fname in enumerate(dataset.files):
        all_layers_exist = all([os.path.exists(os.path.join(save_dirs[l_idx], f"{fname}.pt")) or
                                os.path.exists(os.path.join(save_dirs[l_idx], f"{fname}.npz"))
                                for l_idx in args.layer_indices])
        if not all_layers_exist:
            missing_indices.append(idx)

    total = len(dataset.files)
    if len(missing_indices) == 0:
        print(f"All {total} files were already extracted. Skipping.")
        return

    # Temporary dataset narrowing
    orig_files = dataset.files
    orig_keys = dataset.keys
    dataset.files = dataset.files[missing_indices]
    dataset.keys = dataset.keys[missing_indices]

    print(f"Missing files: {len(dataset.files)} / {total}. Job starting...")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=collate_fn_dynamic, pin_memory=True)

    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=args.fp16):
            for batch in tqdm(loader, desc=f"Extracting {args.partition}"):
                if batch is None: continue
                waveforms, masks, filenames = batch

                waveforms = waveforms.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)

                outputs = backbone(waveforms, attention_mask=masks)

                for l_idx in args.layer_indices:
                    selected_features = outputs.hidden_states[l_idx]

                    for j, fname in enumerate(filenames):
                        actual_frames = int(masks[j].sum().item())

                        # Downsampling factor (320)
                        feature_frames = actual_frames // 320
                        if feature_frames <= 0: feature_frames = 1

                        valid_feature = selected_features[j][:feature_frames].clone().cpu()
                        if args.fp16:
                            valid_feature = valid_feature.half()
                        else:
                            valid_feature = valid_feature.float()

                        # CROP TO MAX_LEN BEFORE SAVING: 100 frames is exactly 2 seconds (16000 * 2 / 320)
                        max_feature_len = 100
                        if valid_feature.shape[0] > max_feature_len:
                            valid_feature = valid_feature[:max_feature_len]

                        if args.compress_quantize8:
                            # Row-wise min-max uint8 quantization with npz: ~75% size reduction vs fp32
                            min_val = valid_feature.min(dim=1, keepdim=True)[0]
                            max_val = valid_feature.max(dim=1, keepdim=True)[0]
                            scale = (max_val - min_val) / 255.0
                            scale = torch.clamp(scale, min=1e-8)
                            quantized = ((valid_feature - min_val) / scale).round().to(torch.uint8)

                            save_path = os.path.join(save_dirs[l_idx], f"{fname}.npz")
                            np.savez_compressed(save_path, feat=quantized.numpy(),
                                                scale=scale.float().numpy(),
                                                min_val=min_val.float().numpy())
                        else:
                            save_path = os.path.join(save_dirs[l_idx], f"{fname}.pt")
                            torch.save({'feature': valid_feature}, save_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default=r"data/raw/for_normalized")
    parser.add_argument("--protocol_root", type=str, default=os.path.join(os.path.dirname(__file__), "protocols"))
    parser.add_argument("--output_dir", type=str, default=r"data/features/for_normalized")
    parser.add_argument("--model_type", type=str, required=True, choices=["wavlm", "xls-r"])
    parser.add_argument("--partition", type=str, required=True, choices=["train", "dev", "eval"])
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--layer_indices", type=int, nargs='+', required=True)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--compress_quantize8", action="store_true", help="Use uint8 quantization and npz compression to save disk space.")


    args = parser.parse_args()
    extract_features(args)
