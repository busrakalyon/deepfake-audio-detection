import torch
import torch.nn as nn
import torch.nn.functional as F

class ASPLayer(nn.Module):
    """
    Attentive Statistical Pooling (ASP) Layer
    T-ASP (Temporal) and L-ASP (Layer/Model) pooling
    Dikkat score'larına göre ağırlıklı ortalama ve standart sapmayı hesaplar.
    """
    def __init__(self, input_dim, bottle_neck_dim=128):
        super(ASPLayer, self).__init__()
        # Attention network: e = V^T * tanh(W * x + b) + b'
        self.attention = nn.Sequential(
            nn.Linear(input_dim, bottle_neck_dim),
            nn.Tanh(),
            nn.Linear(bottle_neck_dim, input_dim),
            nn.Softmax(dim=1)
        )

    def forward(self, x, return_attention=False):
        # x: (Batch, SequenceLength, Dim)
        if x.dim() == 2:
            x = x.unsqueeze(1)

        attn_logits = self.attention[:-1](x)  # Softmax hariç
        weights = F.softmax(attn_logits, dim=1)  # (Batch, SeqLen, Dim)

        # Weighted Pooling
        mu = torch.sum(weights * x, dim=1)
        var = torch.sum(weights * (x**2), dim=1) - mu**2
        std = torch.sqrt(var.clamp(min=1e-9))

        output = torch.cat([mu, std], dim=-1)

        if return_attention:
            return output, weights
        else:
            return output

class FusionDeepfakeDetector(nn.Module):
    def __init__(self, input_dim=1024, projection_dim=512, num_classes=2, drop_prob=0.5):
        super(FusionDeepfakeDetector, self).__init__()

        self.num_models = 4  # 2 model * 2 layer
        self.t_asp_layers = nn.ModuleList([ASPLayer(input_dim) for _ in range(self.num_models)])
        self.l_asp = ASPLayer(input_dim * 2)

        self.classifier = nn.Sequential(
            nn.Linear(input_dim * 4, 256),
            nn.ReLU(),
            nn.Dropout(drop_prob),
            nn.Linear(256, num_classes)
        )

    def forward(self, f1, f2, f3, f4, return_attention=False):
        inputs = [f1, f2, f3, f4]

        model_features = []
        for i in range(self.num_models):
            if inputs[i].dim() == 2:
                inputs[i] = inputs[i].unsqueeze(1)

            r_i = self.t_asp_layers[i](inputs[i])
            model_features.append(r_i.unsqueeze(1))

        all_r = torch.cat(model_features, dim=1)

        if return_attention:
            embedding, asp_weights = self.l_asp(all_r, return_attention=True)
            logits = self.classifier(embedding)
            return logits, asp_weights
        else:
            embedding = self.l_asp(all_r)
            logits = self.classifier(embedding)
            return logits
