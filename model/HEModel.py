import torch
import torch.nn as nn
import torchvision.models as models

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=50):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.pe = pe.unsqueeze(1)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :].to(x.device)
        return x

class SResFormer(nn.Module):
    def __init__(self, image_size=256, struct_feat_dim=20,in_channels=2, hidden_dim=512, dropout=0.2):
        super(SResFormer, self).__init__()

        self.resnet = models.resnet50()
        self.resnet.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.resnet.fc = nn.Identity()
        self.feature_dim = 2048

        self.pos_encoder = PositionalEncoding(d_model=self.feature_dim)

        encoder_layer = nn.TransformerEncoderLayer(d_model=self.feature_dim, nhead=8, dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

        self.att_fc = nn.Sequential(
            nn.Linear(self.feature_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

        self.image_proj = nn.Sequential(
            nn.Linear(self.feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.struct_mlp = nn.Sequential(
            nn.Linear(struct_feat_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, hidden_dim),
            nn.ReLU()
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, ct_seq, mask_seq, struct_data):
        B, T, _, H, W = ct_seq.shape

        x = torch.cat([ct_seq, mask_seq], dim=2)
        x = x.view(B * T, 2, H, W)

        feat = self.resnet(x)
        feat = feat.view(B, T, self.feature_dim)

        feat = self.pos_encoder(feat.transpose(0, 1)).transpose(0, 1)

        feat_trans = self.transformer(feat)

        attn_weights = torch.softmax(self.att_fc(feat_trans), dim=1)
        attn_feat = (attn_weights * feat_trans).sum(dim=1)

        image_feat = self.image_proj(attn_feat)

        struct_feat = self.struct_mlp(struct_data)

        combined = torch.cat([image_feat, struct_feat], dim=1)
        out = self.classifier(combined)

        return out
