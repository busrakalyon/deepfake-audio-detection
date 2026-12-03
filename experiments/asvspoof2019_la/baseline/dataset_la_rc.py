import os
import torch
import random
from torch.utils.data import Dataset
import pandas as pd

class LADatasetFusionRC(Dataset):
    def __init__(self, protocol_path, feature_root, partition="train", max_len=200, return_filename=False):
        self.feature_root = feature_root
        self.partition = partition
        self.max_len = max_len
        self.return_filename = return_filename
        self.is_train = True if partition == "train" else False

        df = pd.read_csv(protocol_path, sep=r'\s+', header=None,
                         names=['speaker_id', 'audio_file_name', 'system_id', '-', 'key'])

        self.files = df['audio_file_name'].values
        self.labels = df['key'].apply(lambda x: 1 if x == 'spoof' else 0).values

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_name = self.files[idx]
        label = self.labels[idx]

        # Path construction matches Feature_LA structure
        v_w6_path = os.path.join(self.feature_root, "Layer6", "wavlm", self.partition, file_name + '.pt')
        v_w10_path = os.path.join(self.feature_root, "Layer10", "wavlm", self.partition, file_name + '.pt')
        v_x6_path = os.path.join(self.feature_root, "Layer6", "xls-r", self.partition, file_name + '.pt')
        v_x10_path = os.path.join(self.feature_root, "Layer10", "xls-r", self.partition, file_name + '.pt')

        try:
            def load_feature(p):
                if not os.path.exists(p):
                    alt_p = p.replace('.pt', '.flac.pt')
                    if os.path.exists(alt_p): p = alt_p
                return torch.load(p, weights_only=False)['feature']
            f1, f2, f3, f4 = load_feature(v_w6_path), load_feature(v_w10_path), load_feature(v_x6_path), load_feature(v_x10_path)

            # HIZALANMIS RASTGELE KIRPMA (Aligned Random Crop)
            start_idx = None
            if self.is_train and f1.shape[0] > self.max_len:
                max_start = f1.shape[0] - self.max_len
                start_idx = random.randint(0, max_start)

            f1 = self._pad_or_truncate(f1, start_idx)
            f2 = self._pad_or_truncate(f2, start_idx)
            f3 = self._pad_or_truncate(f3, start_idx)
            f4 = self._pad_or_truncate(f4, start_idx)

        except Exception:
            f1, f2, f3, f4 = [torch.zeros((self.max_len, 1024))] * 4

        if self.return_filename:
            return f1, f2, f3, f4, torch.tensor(label, dtype=torch.long), file_name
        return f1, f2, f3, f4, torch.tensor(label, dtype=torch.long)

    def _pad_or_truncate(self, feature, predefined_start=None):
        if feature.dim() == 3: feature = feature.squeeze(0)
        seq_len, dim = feature.shape
        if seq_len > self.max_len:
            if predefined_start is not None:
                start = predefined_start
            else:
                # Sadece merkezi kirpma (Center Crop)
                start = (seq_len - self.max_len) // 2
            feature = feature[start:start + self.max_len]
        elif seq_len < self.max_len:
            pad_len = self.max_len - seq_len
            padding = torch.zeros(pad_len, dim)
            feature = torch.cat([feature, padding], dim=0)
        return feature
