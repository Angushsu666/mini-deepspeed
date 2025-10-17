from mini_ds.models import TinyTransformer
from mini_ds.data import toy_loader
from mini_ds.engine_baseline import train_one_gpu

if __name__ == "__main__":
    model = TinyTransformer()
    loader = toy_loader(batch_size=16, steps=200)
    train_one_gpu(model, loader, steps=200)
