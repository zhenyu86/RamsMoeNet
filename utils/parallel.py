"""Data parallel forwards with a single optimizer, global loss and checkpoint."""
import torch
from torch import nn


def gpu_count(device):
    return torch.cuda.device_count() if torch.device(device).type == "cuda" else 0


def configure_batches(args, device):
    args.gpu_count = gpu_count(device)
    replicas = max(1, args.gpu_count)
    args.global_batch_size = args.batch_size * replicas
    args.global_rank_batch = args.rank_batch * replicas
    print(f"Visible GPUs={args.gpu_count}  replicas={replicas}  "
          f"image batch={args.batch_size} x {replicas} = {args.global_batch_size}  "
          f"graph/expert batch={args.rank_batch} x {replicas} = {args.global_rank_batch}",
          flush=True)


def parallel(module, device, wrapper=nn.DataParallel):
    """Keep the original module for state_dict, EMA and optimizer updates."""
    count = gpu_count(device)
    if count > 1:
        # DataParallel scatters CPU inputs directly to their destination GPUs.
        return wrapper(module, device_ids=list(range(count)))

    def forward(*inputs):
        return module(*(x.to(device, non_blocking=True) for x in inputs))

    return forward
