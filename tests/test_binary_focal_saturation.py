"""The focal loss must match the original value when unsaturated and keep a gradient when saturated."""
import torch
import torch.nn.functional as F


def focal_from_probs(logits, target, alpha=0.25, gamma=2.0):
    p = torch.sigmoid(logits)
    bce = F.binary_cross_entropy(p, target, reduction="none")
    p_t = p * target + (1 - p) * (1 - target)
    a = alpha * target + (1 - alpha) * (1 - target)
    return (a * (1 - p_t) ** gamma * bce).sum()


def focal_from_logits(logits, target, alpha=0.25, gamma=2.0):
    p = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p_t = p * target + (1 - p) * (1 - target)
    a = alpha * target + (1 - alpha) * (1 - target)
    return (a * (1 - p_t) ** gamma * bce).sum()


def test_same_value_unsaturated():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(512, 1, generator=g) * 2
    target = (torch.rand(512, 1, generator=g) < 0.12).float()
    assert torch.allclose(focal_from_probs(logits, target), focal_from_logits(logits, target), rtol=1e-4)


def test_gradient_survives_saturation():
    logits = torch.full((8, 1), -150.0, requires_grad=True)
    target = torch.tensor([[1.0]] * 2 + [[0.0]] * 6)
    focal_from_probs(logits, target).backward()
    assert logits.grad.abs().sum() == 0  # the stall seen in the released run's log
    logits.grad = None
    focal_from_logits(logits, target).backward()
    assert logits.grad[:2].abs().min() > 0.1  # positives are pushed back up


def test_criterion_uses_logit_bce():
    import inspect
    from fairseq_signals.criterions import binary_focal
    assert "binary_cross_entropy_with_logits(logits" in inspect.getsource(binary_focal.BinaryFocalCriterion.forward)
