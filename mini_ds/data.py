import torch
def toy_loader(batch_size=16, seq_len=128, vocab=30522, steps=100):
    for _ in range(steps):
        yield torch.randint(0, vocab, (batch_size, seq_len)), torch.randint(0, vocab, (batch_size, seq_len))
