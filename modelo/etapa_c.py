"""Etapa C: FG-LSTM y cabeza. Cada tecla es una secuencia independiente y las 88 comparten la misma BiLSTM.

Entrada: features [B, C, 88, T]. Salida: logits [B, T, 88] (sin sigmoide).
"""
import torch.nn as nn


class Cabeza(nn.Module):
    def __init__(self, cin, unidades=64, dropout=0.5):
        super().__init__()
        self.lstm = nn.LSTM(cin, unidades, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.lineal = nn.Linear(2 * unidades, 1)

    def forward(self, f):
        B, C, K, T = f.shape
        x = f.permute(0, 2, 3, 1).reshape(B * K, T, C)          # C0: [B*88, T, C]
        x, _ = self.lstm(x)                                     # C1: [B*88, T, 128]
        z = self.lineal(self.drop(x))                           # C2: [B*88, T, 1]
        return z.view(B, K, T).transpose(1, 2)                  # [B, T, 88]
