import os
import torch
import random
import numpy as np
from torch.utils.data import Dataset
import pandas as pd

class FoRDatasetFusion(Dataset):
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

        # Path construction matches Feature_FoR structure
        v_w6_path = os.path.join(self.feature_root, "Layer6", "wavlm", self.partition, file_name + '.pt')
        v_w10_path = os.path.join(self.feature_root, "Layer10", "wavlm", self.partition, file_name + '.pt')
        v_x6_path = os.path.join(self.feature_root, "Layer6", "xls-r", self.partition, file_name + '.pt')
        v_x10_path = os.path.join(self.feature_root, "Layer10", "xls-r", self.partition, file_name + '.pt')

        def load_feature(p):
            p_npz = p.replace('.pt', '.npz')
            if os.path.exists(p_npz):
                with np.load(p_npz) as d:
                    feat = torch.from_numpy(d['feat']).float()
                    scale = torch.from_numpy(d['scale']).float()
                    min_val = torch.from_numpy(d['min_val']).float()
                    return (feat * scale) + min_val
            return torch.load(p, weights_only=False)['feature'].float()

        f1, f2, f3, f4 = load_feature(v_w6_path), load_feature(v_w10_path), load_feature(v_x6_path), load_feature(v_x10_path)

        f1 = self._pad_or_truncate(f1)
        f2 = self._pad_or_truncate(f2)
        f3 = self._pad_or_truncate(f3)
        f4 = self._pad_or_truncate(f4)

        if self.return_filename:
            return f1, f2, f3, f4, torch.tensor(label, dtype=torch.long), file_name
        return f1, f2, f3, f4, torch.tensor(label, dtype=torch.long)

    def _pad_or_truncate(self, feature):
        if feature.dim() == 3: feature = feature.squeeze(0)
        seq_len, dim = feature.shape
        if seq_len > self.max_len:
            # Fixed / Start Crop (İlk kısımdan kesme)
            start = 0
            feature = feature[:self.max_len]
        elif seq_len < self.max_len:
            # Tekrar ederek (loop/wrap) uzat - Sıfır padding sızıntısını (data leak) önler
            repeats = (self.max_len // seq_len) + 1
            feature = feature.repeat(repeats, 1)[:self.max_len]
        return feature
