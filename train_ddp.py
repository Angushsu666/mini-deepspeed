import os, torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from mini_ds.models import TinyTransformer
from mini_ds.data import toy_loader

def setup():
    dist.init_process_group("nccl")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))

def cleanup():
    dist.destroy_process_group()

def main():
    setup()
    rank = dist.get_rank()
    world = dist.get_world_size()
    model = TinyTransformer().cuda()
    model = DDP(model, device_ids=[int(os.environ["LOCAL_RANK"])])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    loss_fn = torch.nn.CrossEntropyLoss()
    loader = toy_loader(batch_size=16, steps=100)
    for x, y in loader:
        x, y = x.cuda(), y.cuda()
        out = model(x)
        loss = loss_fn(out.view(-1, out.size(-1)), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    if rank == 0:
        print(f"[RESULT] world={world} done.")
    cleanup()

if __name__ == "__main__":
    main()
