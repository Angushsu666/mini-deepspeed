import torch, torch.nn as nn
class TinyTransformer(nn.Module):
    def __init__(self, vocab=30522, d=256, nhead=4, nlayers=4, maxlen=128):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(maxlen, d)
        enc = nn.TransformerEncoderLayer(d_model=d, nhead=nhead, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, num_layers=nlayers)
        self.lm = nn.Linear(d, vocab)
    def forward(self, x):
        B, T = x.shape
        pos = torch.arange(T, device=x.device)
        x = self.emb(x) + self.pos(pos)[None, :, :]
        h = self.enc(x)
        return self.lm(h)
