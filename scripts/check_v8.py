"""Synthetic v8 checks. No benchmark images, optimisation or project output writes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from nets.rams_v8 import load_v8, motion_input, peaks
from nets.search_loss import search_loss
from run_v8 import Selection, STRENGTHS, predict
from utils.proposals import ProposalBank
from utils.recovery import combine, frozen_predictions, reference_features
from utils.tubes import TubeBank, predict_tubes


def recovery():
    # Simulate a new peak where the first stage did not produce any box.
    raw = torch.zeros(2, 5, 16, 24)
    raw[:, 0] = -20.
    raw[:, 0, 7, 9] = 4.
    raw[:, 1, 7, 9] = .125
    proposals, _ = peaks(raw)
    torch.testing.assert_close(proposals[0, 0], torch.tensor([38.5, 30., 8., 8.]))
    ref = torch.zeros(2, 3, 11)
    signal = torch.zeros(2, 8, 64, 96)
    def refine(_, boxes):
        return boxes + boxes.new_tensor([.5, -.25, 0., 0.]), torch.full((*boxes.shape[:2], 3), 2.)
    head = SimpleNamespace(refine=refine)
    weak, strong = combine(ref, raw, head, signal, STRENGTHS)
    assert (weak[1] > 0).sum() == 2
    assert strong[0][0, 3, 0] > weak[0][0, 3, 0] > 38.5
    ref[:, 0, :7] = torch.tensor([38.5, 30., 8., 8., .1, -3., .1])
    ref[1, :, 8] = 2.
    # Same predictions, different scene clutter. Test scores away from the new peak.
    ref[:, 0, 0] = 15.
    p, s = combine(ref, raw, head, signal, [.5])[0]
    assert s[0, 0] > s[1, 0] > 0
    assert (s[:, 1:3] == 0).all()
    assert torch.isfinite(p).all()


def selection():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for folder in ("logs", "weights", "a", "b"):
            (root / folder).mkdir()
        imgs = [root / "a/0.png", root / "b/0.png"]
        for f in imgs:
            Image.new("RGB", (64,64)).save(f)
        ds = SimpleNamespace(input_h=64, input_w=64, img_idx=imgs,
                             anno_idx=[np.array([[8,8,12,12,0]])]*2)
        selector = Selection(ds, root)
        stub = torch.nn.Module()
        stub.register_buffer("trained_epoch", torch.tensor(0))
        stub.register_buffer("refine_weight", torch.tensor(0.))
        p = torch.tensor([[[10.,10.,4.,4.,.8]]]*2)
        good, bad = (p, p[...,4]), (p, torch.zeros(2,1))
        selector.record(stub, 0, [good])
        assert not (root / "weights/best.pth").exists()
        selector.record(stub, 1, [bad, good])
        selector.record(stub, 2, [bad, bad])
        summary = json.loads((root / "summary.json").read_text())
        assert summary["best_epoch"] == 1 and summary["refine_weight"] == STRENGTHS[1]
        assert len(list((root / "weights").iterdir())) == 2
        saved = torch.load(root / "weights/best.pth", weights_only=True)
        assert saved["trained_epoch"] == 1 and saved["refine_weight"] == STRENGTHS[1]


def check(tag, width):
    path = f"runs/{tag}/v7-01/weights/best.pth"
    model = load_v8(path, init=True).train()
    assert model.search.training and not model.reference.training
    x = torch.randn(3, 3, 4, 96, 128)
    motion = torch.rand_like(x)
    labels = [torch.tensor([[32., 16., 6., 7., 0.]]), torch.empty(0,5),
              torch.tensor([[35., 70., 5., 8., 0.], [122., 20., 9., 6., 0.]])]
    loss = search_loss(model, x, motion, labels)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None for p in model.reference.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.search.parameters())
    for layer in (model.search.loc[-1], model.search.decoder[-1], model.search.quality[-1]):
        assert layer.weight.grad.abs().sum() > 0
    model.eval()
    with torch.no_grad(), TemporaryDirectory() as tmp:
        assert torch.isfinite(search_loss(model, x, motion, [labels[1]] * 3))
        flat = torch.zeros_like(x)
        assert motion_input(flat, flat).abs().sum() == 0
        # Ensure epoch zero and v7 inference agree exactly, including post-NMS scores.
        paths = ["a/0.png","a/1.png","b/0.png"]
        p, c, d = model.reference.extract(x, motion)
        p[:, 0, :5] = torch.tensor([48., 32., 8., 8., .8])
        bank = ProposalBank(paths,p,c,d,None)
        bank.matched = None
        ref = reference_features(model.reference, bank, paths, 2, "cpu")
        t = TubeBank(model.reference.base, bank, paths, 2, "cpu")
        original = predict_tubes(model.reference, t, 2, "cpu")
        initial = frozen_predictions(ref)
        torch.testing.assert_close(initial[1], original[1])
        torch.testing.assert_close(initial[0][..., :4], original[0][..., :4])
        batches = [(x[:2],None,None,None,None,motion[:2]),(x[2:],None,None,None,None,motion[2:])]
        all_preds = predict(model.search, ref, batches, "cpu", STRENGTHS)
        saved = Path(tmp)/"v8.pth"
        torch.save(model.state_dict(), saved)
        try:
            load_v8(saved)
        except ValueError as exc:
            assert "Untrained" in str(exc)
        else:
            raise AssertionError("Untrained checkpoint accepted")
        model.trained_epoch.fill_(1)
        model.refine_weight.fill_(STRENGTHS[1])
        torch.save(model.state_dict(), saved)
        copy = load_v8(saved).eval()
        actual = predict(copy.search, ref, batches, "cpu", [float(copy.refine_weight)])[0]
        torch.testing.assert_close(actual, all_preds[1])
        full = torch.rand(1, 3, 4, 512, width)
        raw, signal = model(full, full)
        assert raw.shape == (1,5,128,width//4)
        assert torch.isfinite(signal).all() and torch.isfinite(raw).all()
    print(tag, "512 x", width, "passed")


if __name__ == "__main__":
    torch.manual_seed(2023)
    recovery()
    selection()
    check("IRSTD-UAV", 640)
    check("IRDST-H", 512)
    print("v8 checks passed")
