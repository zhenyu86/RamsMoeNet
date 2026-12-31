"""Synthetic regression tests for the paired model. Never opens benchmark imagery."""
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from nets.mixture import CandidateMoE, MixtureRAMS
from utils.parallel import parallel
from nets.mixture_loss import mixture_loss, perturb
from utils.mixture import CandidateBank, candidate_features
from utils.proposals import ProposalBank
from utils.recovery import reference_features
from utils.data import suppress
from run_moe import multiscale_loss, initial_weights


def verifier_checks(model):
    detector = model.reference.base.detector
    detector.verifier.requires_grad_(True)
    x = torch.randn(2, 3, 4, 96, 128)
    raw = detector(x, torch.rand_like(x))
    loss = multiscale_loss(raw, x.shape[-2:], [torch.empty(0, 5)] * len(x))
    assert torch.isfinite(loss)
    loss.backward()
    for layer in detector.verifier.score:
        grad = layer[-1].weight.grad
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    detector.verifier.requires_grad_(False)
    model.zero_grad(set_to_none=True)


def head_checks(model):
    paths = ["a/0.png", "a/1.png", "a/3.png", "b/0.png"]
    raw = torch.zeros(4, 5, 16, 24)
    raw[:, 0] = -30
    raw[:, 0, 6, 9] = 4.
    ref = torch.zeros(4, 2, 11)
    signal = torch.randn(4, 8, 64, 96)
    signal[1] = signal[0]
    boxes, features, crops, detail = candidate_features(ref, raw, model.search, signal)
    # No native boxes. The independent peaks must survive and form a trajectory.
    assert features[:, :2, 0].count_nonzero() == 0 and (features[:, 2, 0] > 0).all()
    empty = torch.empty(0, 4)
    truth = [boxes[0, 2:3], empty, torch.cat((boxes[2, 2:3], boxes[2, 2:3]+10)), empty]
    bank = CandidateBank(paths, boxes, features, crops, detail, torch.zeros(4, 2), "cpu", truth)
    assert bank.paths[1, 2, 0, 0] > 0
    assert bank.paths[[0, 2, 3]].count_nonzero() == 0
    inputs = bank.batch(torch.arange(4), "cpu")
    result = model(*inputs)
    refined, logits, gate, _, confidence = result
    torch.testing.assert_close(refined, boxes)
    assert detail.shape == (*boxes.shape[:2], 2, 11, 11)
    assert confidence.shape == logits.shape
    torch.testing.assert_close(gate.sum(-1), torch.ones_like(logits))
    assert (logits[:, :2] == -30).all() and gate.std(1).mean() > 0
    loss = mixture_loss(result, inputs, bank.quality, bank.target, bank.groups)
    assert torch.isfinite(loss)
    loss.backward()
    for name, param in model.mixture.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
    for layer in (model.mixture.appearance, model.mixture.motion, model.mixture.track, model.mixture.router):
        assert layer[-1].weight.grad.abs().sum() > 0
    model.mixture.train()
    model.zero_grad(set_to_none=True)
    shifted = bank.target.clone()
    shifted[..., 0] += .4
    augmented = perturb(inputs, bank.quality)
    loss = mixture_loss(model(*augmented), augmented, bank.quality, shifted, bank.groups)
    loss.backward()
    gradient = model.mixture.alignment.predict[-1].weight.grad
    assert torch.isfinite(gradient).all() and gradient[0].abs().sum() > 0
    assert gradient[-1].abs().sum() > 0
    model.eval()
    blank = tuple(torch.zeros_like(x) for x in inputs)
    out = model(*blank)
    assert torch.isfinite(mixture_loss(out, blank, bank.quality*0, bank.target*0, bank.groups))
    assert not suppress(out[0].detach(), out[1].detach().sigmoid())[1].any()
    with TemporaryDirectory() as tmp:
        path = Path(tmp, "test.pth")
        torch.save(model.state_dict(), path)
        clone = MixtureRAMS().eval()
        clone.load_state_dict(torch.load(path, weights_only=True), strict=True)
        torch.testing.assert_close(clone(*inputs), result)


@torch.no_grad()
def check_transfer(model, path, width):
    source = torch.load(path, map_location="cpu", weights_only=True)
    for name, tensor in model.state_dict().items():
        if name in source:
            torch.testing.assert_close(tensor, source[name], rtol=0, atol=0)
    x = torch.randn(2, 3, 4, 96, width)
    motion = torch.rand_like(x)
    paths = ["a/0.bmp", "a/1.bmp"]
    trace = []
    hooks = [module.register_forward_hook(lambda m, x, y, name=name: trace.append(name))
             for name, module in model.named_modules() if not list(module.children())]

    def extract(net):
        p, crops, drift = net.reference.extract(x, motion)
        p[:, 0, :5] = torch.tensor([25., 30., 8., 8., .6])
        bank = ProposalBank(paths, p, crops, drift, None)
        ref = reference_features(net.reference, bank, paths, 2, "cpu")
        return ref, *net.search(x, motion)

    ref, raw, signal = extract(model)
    boxes, features, crops, detail = candidate_features(ref, raw, model.search, signal)
    result = model(boxes, features, crops, torch.zeros(*boxes.shape[:2], 5, 5), detail)
    assert all(torch.isfinite(x).all() for x in result)
    for hook in hooks:
        hook.remove()
    return trace


def check_cuda_replicas():
    """Check actual device placement and global loss gradients on synthetic candidates."""
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if count < 2:
        print("Multi-GPU check skipped (requires two visible CUDA devices)")
        return
    batch = 128 * count
    slots = 4
    net = CandidateMoE().cuda().eval()
    inputs = (torch.rand(batch, slots, 4) + 1, torch.rand(batch, slots, 14),
              torch.rand(batch, slots, 5, 5, 5), torch.rand(batch, slots, 5, 5),
              torch.rand(batch, slots, 2, 11, 11))
    shards = {}

    def record(module, args):
        shards[args[0].device.index] = len(args[0])

    handle = net.register_forward_pre_hook(record)
    try:
        output = parallel(net, "cuda")(*inputs)
    finally:
        handle.remove()
    assert shards == {i: 128 for i in range(count)}, shards
    features = tuple(x.cuda() for x in inputs)
    quality = torch.rand(batch, slots, device="cuda")
    groups = torch.arange(batch, device="cuda") // 128
    loss = mixture_loss(output, features, quality, features[0] + .1, groups)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    print("CUDA batch sizes by device", shards)


if __name__ == "__main__":
    torch.set_num_threads(2)
    previous = None
    for tag, width in (("IRDST-H", 96), ("IRSTD-UAV", 128)):
        torch.manual_seed(2023)
        model = MixtureRAMS().eval()
        path = initial_weights(tag)
        model.warm_start(path)
        identity = model.identity()
        trace = check_transfer(model, path, width)
        current = (identity["architecture"], identity["expert_init"], trace)
        assert previous is None or current == previous
        previous = current
        verifier_checks(model)
        head_checks(model)
        print(tag, identity["parameters"], len(trace), "layer calls passed")
    check_cuda_replicas()
    print("Mixture checks passed")
