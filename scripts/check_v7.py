"""CPU checks with generated tensors and two tiny fake videos. No benchmark run."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from nets.rams_v7 import crowding, expand_views, load_v7, motion_paths
from nets.tube_loss import augment, tube_loss
from utils.proposals import ProposalBank
from utils.tubes import TubeBank, predict_tubes, trailing_mean
from run_v7 import Selection, baseline


def geometry():
    paths = ["a/1.bmp", "b/0.bmp", "a/0.bmp", "a/3.bmp", "a/4.bmp"]
    values = torch.tensor([.6, .7, .2, .0, .2])
    torch.testing.assert_close(trailing_mean(paths, values), torch.tensor([.4, .7, .2, .0, .1]))
    raw = [torch.zeros(1, 6, 8, 8), torch.zeros(1, 6, 4, 4)]
    for o in raw:
        o[:, 4:] = -20
    raw[0][0, 4:, 2, 2] = 3.
    flip = (torch.tensor([[[8.,8.,4.,4.],[24.,24.,4.,4.]]]), torch.tensor([[.9,.8]]))
    p = expand_views(raw, flip, (32,32), 2)
    assert p[0, 0, 4] > 0 and p[..., 8].sum() == 1
    assert p[0,2,0] == 24 and p[0,2,8] == 1
    assert crowding(p, p[..., 4])[1].item() > 0
    p[0,2,:2] = p[0,0,:2]
    assert crowding(p, p[..., 4])[1].item() < 1e-6
    past = p[:,None].repeat(1,5,1,1)
    past[..., 0] -= 2 * torch.tensor([1.,2.,4.,8.,16.])[None,:,None]
    args = [p, past, torch.zeros(1,5,2), torch.ones(1,5,dtype=torch.bool), torch.ones(1,10,5,10,2)]
    track = motion_paths(*args)
    assert track[0,0,:,0].mean() > track[0,0,:,1].mean()
    args[3].zero_()
    assert motion_paths(*args).abs().sum() == 0


def selection():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for d in ["logs","weights","a","b"]:
            (root/d).mkdir()
        imgs = [root/"a/0.png", root/"a/1.png", root/"b/0.png"]
        for path in imgs:
            Image.new("RGB", (64,64)).save(path)
        ds = SimpleNamespace(input_h=64,input_w=64,img_idx=imgs,
                             anno_idx=[np.array([[8,8,12,12,0]])]*3)
        selector = Selection(ds, root)
        model = torch.nn.Module()
        model.register_buffer("trained_epoch", torch.tensor(0))
        p = torch.tensor([[[10.,10.,4.,4.,.8]]]*3)
        selector.record(model, 0, (p, p[...,4]))
        assert not (root/"weights/best.pth").exists()
        selector.record(model, 1, (p, torch.tensor([[.7],[.8],[0.]])))
        selector.record(model, 2, (p, torch.zeros(3,1)))
        info = json.loads((root/"summary.json").read_text())
        assert info["best_epoch"] == 1 and info["best_macro_ap50"] == .5
        for name, epoch in (("best",1),("last",2)):
            assert torch.load(root/f"weights/{name}.pth",weights_only=True)["trained_epoch"] == epoch


def check(path):
    model = load_v7(path, init=True).train()
    assert not model.base.training
    x = torch.randn(4, 3, 4, 96, 128)
    p, crops, shifts = model.extract(x, torch.rand_like(x))
    p[:, :4, :4] = torch.tensor([[20.,14.,6.,6.],[15.,66.,8.,8.],[75.,72.,7.,4.],[90.,72.,4.,4.]])
    p[:, :4, 4] = torch.tensor([.9,.7,.1,.2])
    p[-1] = 0.
    paths = ["a/0.bmp","a/1.bmp","a/2.bmp","b/0.bmp"]
    q = torch.zeros_like(p[...,4])
    q[:2,:2] = .85
    raw = ProposalBank(paths,p,crops,shifts,q)
    raw.matched = torch.zeros_like(p[..., :4])
    raw.matched[:2,:2] = p[:2,:2,:4] + .2
    init = baseline(model.base,raw,3,"cpu")
    assert init[0].shape[-1] == 8 and raw.p.shape[-1] == 9
    bank = TubeBank(model.base,raw,paths,3,"cpu")
    rows = torch.arange(len(p))
    f = bank.batch(rows,"cpu")
    train, gt = augment(f,q,raw.matched)
    loss = tube_loss(model(*train),train,q,gt,bank.groups)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(t.grad is None for t in model.base.parameters())
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in model.tubes.parameters())
    assert model.tubes.volume[0].weight.grad.abs().sum() > 0
    assert model.tubes.refine[-1].weight.grad.abs().sum() > 0
    empty = bank.batch(rows[-1:], "cpu")
    assert model(*empty)[1].max() < -20
    assert torch.isfinite(tube_loss(model(*empty),empty,q[-1:],gt[-1:],bank.groups[-1:]))
    model.eval()
    with torch.no_grad(), TemporaryDirectory() as tmp:
        results = predict_tubes(model,bank,3,"cpu")
        assert results[1][-1].sum() == 0
        assert torch.isfinite(results[1]).all()
        model.trained_epoch.fill_(1)
        saved = Path(tmp)/"trained.pth"
        torch.save(model.state_dict(),saved)
        other = load_v7(saved).eval()
        torch.testing.assert_close(other(*f),model(*f))
        print(path,sum(x.numel() for x in model.tubes.parameters()),"tube parameters")


if __name__ == "__main__":
    torch.manual_seed(42)
    geometry()
    selection()
    check("runs/IRDST-H/v7-01/weights/best.pth")
    check("runs/IRSTD-UAV/v7-01/weights/best.pth")
    print("v7 checks passed")
