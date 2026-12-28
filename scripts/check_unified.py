"""CPU regression checks with synthetic clips only. Run with python -m scripts.check_unified."""
from io import BytesIO
import sys

import torch

from nets.rams import UnifiedRAMS
from nets.search_loss import unified_loss
from utils.data import suppress


def check():
    torch.set_num_threads(2)
    previous = None
    for w in (512, 640):
        torch.manual_seed(2023)
        model = UnifiedRAMS()
        model.initialise()
        identity = model.identity()
        assert all(p.requires_grad for p in model.parameters())
        model.eval()
        trace = []
        hooks = [m.register_forward_hook(lambda m, x, y, n=n: trace.append(n))
                 for n, m in model.named_modules() if not list(m.children())]
        with torch.no_grad():
            x = torch.randn(1, 3, 4, 512, w)
            boxes, scores = model.predict(x, torch.rand_like(x))
            assert boxes.shape == (1, 24, 4) and scores.shape == (1, 24)
            suppress(boxes, scores)
        for hook in hooks:
            hook.remove()
        if previous:
            assert previous == (identity, trace), "Architecture, initialisation or layer trace differs"
        previous = identity, trace
        print(w, len(trace), identity)
        model.train()
        x = torch.randn(2, 3, 4, 96, 128)
        empty = torch.empty(0, 5)
        multi = torch.tensor([[12., 15., 4., 6., 0.], [100., 37., 12., 8., 0.]])
        for labels in ([multi, empty], [empty, empty]):
            model.zero_grad(set_to_none=True)
            loss = unified_loss(model, x, torch.rand_like(x), labels)
            assert torch.isfinite(loss)
            loss.backward()
            for name, p in model.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(), name
        memory = BytesIO()
        torch.save(model.state_dict(), memory)
        memory.seek(0)
        restored = UnifiedRAMS()
        restored.load_state_dict(torch.load(memory, weights_only=True), strict=True)
        with torch.no_grad():
            torch.testing.assert_close(restored.eval().predict(x, x), model.eval().predict(x, x))
    assert not {"nets.rams_v7", "nets.rams_v8", "nets.archive_reference"} & sys.modules.keys()
    print("Unified RAMS checks passed")


if __name__ == "__main__":
    check()
