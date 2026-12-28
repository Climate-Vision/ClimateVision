"""Tests for ClimateVision ML models."""

import pytest
import torch

from climatevision.models.unet import AttentionUNet, UNet, get_model
from climatevision.models.siamese import (
    EarlyFusion,
    SiameseNetwork,
    SiameseUNet,
    get_change_model,
)


@pytest.mark.parametrize(
    "n_channels,n_classes",
    [
        (4, 2),  # deforestation
        (4, 3),  # ice_melting
        (3, 3),  # flooding
    ],
)
def test_unet_init(n_channels: int, n_classes: int) -> None:
    """U-Net should initialize with variable input/output shapes."""
    model = UNet(n_channels=n_channels, n_classes=n_classes)
    assert model.n_channels == n_channels
    assert model.n_classes == n_classes


def test_unet_forward_shape() -> None:
    """U-Net forward should preserve spatial dimensions."""
    model = UNet(n_channels=4, n_classes=2)
    x = torch.randn(1, 4, 256, 256)
    logits = model(x)
    assert logits.shape == (1, 2, 256, 256)


@pytest.mark.parametrize(
    "n_channels,n_classes,bilinear,hw",
    [
        (4, 2, False, (64, 64)),
        (4, 3, True, (64, 64)),
        (3, 3, False, (70, 86)),  # non-power-of-2 tile shape
    ],
)
def test_attention_unet_forward_and_predict(
    n_channels: int,
    n_classes: int,
    bilinear: bool,
    hw: tuple[int, int],
) -> None:
    """AttentionUNet should handle gating alignment, shapes, and probabilities."""
    model = AttentionUNet(
        n_channels=n_channels, n_classes=n_classes, bilinear=bilinear
    ).eval()
    x = torch.randn(1, n_channels, hw[0], hw[1])
    with torch.no_grad():
        logits = model(x)
        probs = model.predict(x)
        classes = model.predict_classes(x)

    assert logits.shape == (1, n_classes, hw[0], hw[1])
    assert probs.shape == (1, n_classes, hw[0], hw[1])
    assert classes.shape == (1, hw[0], hw[1])
    assert torch.allclose(probs.sum(dim=1), torch.ones(1, hw[0], hw[1]), atol=1e-5)


def test_attention_unet_backward_gradients() -> None:
    """Gradients should flow through all AttentionUNet attention gates."""
    model = AttentionUNet(n_channels=4, n_classes=2, bilinear=True)
    x = torch.randn(2, 4, 32, 32)
    target = torch.randint(0, 2, (2, 32, 32))
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(logits, target)
    loss.backward()

    for gate in (model.att1, model.att2, model.att3, model.att4):
        has_grad = any(
            p.grad is not None and p.grad.abs().sum().item() > 0
            for p in gate.parameters()
        )
        assert has_grad


def test_get_model_factory() -> None:
    """get_model should return UNet and AttentionUNet and reject unknown names."""
    assert isinstance(get_model("unet", n_channels=4, n_classes=2), UNet)
    assert isinstance(
        get_model("attention_unet", n_channels=4, n_classes=3), AttentionUNet
    )
    with pytest.raises(ValueError, match="not found"):
        get_model("unknown_arch")


def test_siamese_forward_shape() -> None:
    """Siamese network should output a change map."""
    model = SiameseNetwork(in_channels=4)
    before = torch.randn(1, 4, 256, 256)
    after = torch.randn(1, 4, 256, 256)
    logits = model(before, after)
    assert logits.shape == (1, 2, 256, 256)


@pytest.mark.parametrize("fusion", ["diff", "conc"])
@pytest.mark.parametrize("bilinear", [True, False])
@pytest.mark.parametrize("hw", [(64, 64), (70, 86)])
def test_siamese_unet_forward_and_predict(
    fusion: str, bilinear: bool, hw: tuple[int, int]
) -> None:
    """SiameseUNet should preserve spatial dimensions in both fusion modes."""
    model = SiameseUNet(
        in_channels=4,
        n_classes=2,
        fusion=fusion,
        base_channels=16,
        bilinear=bilinear,
    ).eval()
    before = torch.randn(1, 4, hw[0], hw[1])
    after = torch.randn(1, 4, hw[0], hw[1])

    with torch.no_grad():
        logits = model(before, after)
        probs = model.predict(before, after)
        binary = model.predict_binary(before, after, threshold=0.5)

    assert logits.shape == (1, 2, hw[0], hw[1])
    assert probs.shape == (1, 2, hw[0], hw[1])
    assert binary.shape == (1, hw[0], hw[1])
    assert set(binary.unique().tolist()).issubset({0, 1})
    assert torch.allclose(probs.sum(dim=1), torch.ones(1, hw[0], hw[1]), atol=1e-5)


def test_siamese_unet_diff_is_symmetric_in_time_order() -> None:
    """FC-Siam-Diff fuses |f_after - f_before|, so swapping timestamps yields identical logits."""
    model = SiameseUNet(
        in_channels=4, n_classes=2, fusion="diff", base_channels=16
    ).eval()
    before = torch.randn(1, 4, 32, 32)
    after = torch.randn(1, 4, 32, 32)
    with torch.no_grad():
        out_ab = model(before, after)
        out_ba = model(after, before)
    assert torch.allclose(out_ab, out_ba, atol=1e-5)


def test_siamese_unet_backward_gradients() -> None:
    """Gradients should propagate into the shared SiameseUNet encoder."""
    model = SiameseUNet(in_channels=4, n_classes=2, fusion="conc", base_channels=8)
    before = torch.randn(2, 4, 32, 32)
    after = torch.randn(2, 4, 32, 32)
    target = torch.randint(0, 2, (2, 32, 32))
    loss = torch.nn.functional.cross_entropy(model(before, after), target)
    loss.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum().item() > 0
        for p in model.inc.parameters()
    )


def test_siamese_unet_validation_errors() -> None:
    """Invalid fusion modes or base_channels should fail fast."""
    with pytest.raises(ValueError, match="Unsupported fusion mode"):
        SiameseUNet(fusion="multiply")
    with pytest.raises(ValueError, match="base_channels"):
        SiameseUNet(base_channels=2)


def test_get_change_model_factory() -> None:
    """get_change_model should build all supported change architectures."""
    assert isinstance(get_change_model("siamese", in_channels=4), SiameseNetwork)
    assert isinstance(get_change_model("early_fusion", in_channels=4), EarlyFusion)

    diff_m = get_change_model("siamese_unet_diff", in_channels=4, base_channels=16)
    conc_m = get_change_model("siamese_unet_conc", in_channels=4, base_channels=16)
    assert isinstance(diff_m, SiameseUNet) and diff_m.fusion == "diff"
    assert isinstance(conc_m, SiameseUNet) and conc_m.fusion == "conc"

    with pytest.raises(ValueError, match="not found"):
        get_change_model("unknown_change_model")
