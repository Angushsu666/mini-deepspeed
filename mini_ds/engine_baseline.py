import torch, torch.nn as nn
from torch.optim import AdamW

def train_one_gpu(model, loader, steps=100, lr=3e-4):
    model = model.cuda()
    opt = AdamW(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for i, (x, y) in enumerate(loader):
        x, y = x.cuda(), y.cuda()
        logits = model(x)
        loss = loss_fn(logits.view(-1, logits.size(-1)), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i % 20 == 0: print(f"Step {i}: loss={loss.item():.3f}")
