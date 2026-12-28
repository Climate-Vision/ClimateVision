"""
Siamese Network for change detection in satellite imagery

Compares two images from different time periods to detect changes
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class SiameseEncoder(nn.Module):
    """Shared encoder for Siamese network"""
    
    def __init__(self, in_channels: int = 13):
        super().__init__()
        
        self.encoder = nn.Sequential(
            # Block 1
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            # Block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            # Block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            # Block 4
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        return self.encoder(x)


class ChangeDecoder(nn.Module):
    """Decoder for change map generation"""
    
    def __init__(self, in_channels: int = 1024):
        super().__init__()
        
        self.decoder = nn.Sequential(
            # Upsample 1
            nn.ConvTranspose2d(in_channels, 256, kernel_size=2, stride=2),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            # Upsample 2
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # Upsample 3
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Output layer (2 classes: no-change, change)
            nn.Conv2d(64, 2, kernel_size=1),
        )
    
    def forward(self, x):
        return self.decoder(x)


class SiameseNetwork(nn.Module):
    """
    Siamese Network for change detection
    
    Takes two images from different time periods and outputs a change map
    
    Args:
        in_channels: Number of input channels per image (e.g., 13 for Sentinel-2)
    """
    
    def __init__(self, in_channels: int = 13):
        super().__init__()
        self.in_channels = in_channels
        
        # Shared encoder
        self.encoder = SiameseEncoder(in_channels)
        
        # Decoder for change map
        self.decoder = ChangeDecoder(in_channels=1024)
    
    def forward(self, image_before: torch.Tensor, image_after: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            image_before: Image from earlier time (N, C, H, W)
            image_after: Image from later time (N, C, H, W)
        
        Returns:
            Change map logits (N, 2, H, W)
        """
        # Extract features from both images using shared encoder
        features_before = self.encoder(image_before)
        features_after = self.encoder(image_after)
        
        # Concatenate features
        combined_features = torch.cat([features_before, features_after], dim=1)
        
        # Generate change map
        change_logits = self.decoder(combined_features)
        
        return change_logits
    
    def predict(self, image_before: torch.Tensor, image_after: torch.Tensor) -> torch.Tensor:
        """
        Get change prediction probabilities
        
        Args:
            image_before: Image from earlier time
            image_after: Image from later time
        
        Returns:
            Change probabilities (N, 2, H, W)
        """
        logits = self.forward(image_before, image_after)
        return F.softmax(logits, dim=1)
    
    def predict_binary(self, image_before: torch.Tensor, image_after: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """
        Get binary change map
        
        Args:
            image_before: Image from earlier time
            image_after: Image from later time
            threshold: Threshold for change detection
        
        Returns:
            Binary change map (N, H, W) - 0: no change, 1: change
        """
        probs = self.predict(image_before, image_after)
        change_prob = probs[:, 1, :, :]  # Probability of change class
        binary_change = (change_prob > threshold).long()
        return binary_change


class EarlyFusion(nn.Module):
    """
    Early fusion approach for change detection
    
    Concatenates images before encoding (simpler alternative to Siamese)
    """
    
    def __init__(self, in_channels: int = 13, n_classes: int = 2):
        super().__init__()
        
        # Encoder for concatenated images
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels * 2, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(64, n_classes, kernel_size=1),
        )
    
    def forward(self, image_before: torch.Tensor, image_after: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with early fusion
        
        Args:
            image_before: Image from earlier time (N, C, H, W)
            image_after: Image from later time (N, C, H, W)
        
        Returns:
            Change map logits (N, 2, H, W)
        """
        # Concatenate images along channel dimension
        combined = torch.cat([image_before, image_after], dim=1)
        
        # Encode and decode
        features = self.encoder(combined)
        change_logits = self.decoder(features)
        
        return change_logits
    
    def predict(self, image_before: torch.Tensor, image_after: torch.Tensor) -> torch.Tensor:
        """Get change prediction probabilities"""
        logits = self.forward(image_before, image_after)
        return F.softmax(logits, dim=1)
    
    def predict_binary(self, image_before: torch.Tensor, image_after: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """Get binary change map"""
        probs = self.predict(image_before, image_after)
        change_prob = probs[:, 1, :, :]
        binary_change = (change_prob > threshold).long()
        return binary_change


class _SiameseUp(nn.Module):
    """Upsampling decoder block supporting arbitrary skip channel widths."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        bilinear: bool = True,
    ) -> None:
        super().__init__()
        if bilinear:
            self.up: nn.Module = nn.Upsample(
                scale_factor=2, mode="bilinear", align_corners=False
            )
            up_out_channels = in_channels
        else:
            up_out_channels = max(in_channels // 2, 1)
            self.up = nn.ConvTranspose2d(
                in_channels, up_out_channels, kernel_size=2, stride=2
            )

        conv_in = up_out_channels + skip_channels
        self.conv = nn.Sequential(
            nn.Conv2d(conv_in, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        diff_y = skip.size(2) - x.size(2)
        diff_x = skip.size(3) - x.size(3)
        if diff_y != 0 or diff_x != 0:
            x = F.pad(
                x,
                [
                    diff_x // 2,
                    diff_x - diff_x // 2,
                    diff_y // 2,
                    diff_y - diff_y // 2,
                ],
            )
        return self.conv(torch.cat([skip, x], dim=1))


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Two 3x3 Conv-BN-ReLU layers."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class SiameseUNet(nn.Module):
    """
    Multi-scale Siamese U-Net for bi-temporal satellite change detection.

    Implements the FC-Siam-Diff (``fusion="diff"``) and FC-Siam-Conc
    (``fusion="conc"``) architectures (Daudt et al., ICIP 2018). Unlike the
    bottleneck-only :class:`SiameseNetwork`, skip connections fuse bi-temporal
    features at every spatial scale to preserve crisp deforestation, flood,
    and sea-ice boundaries.

    Args:
        in_channels: Number of input spectral bands per timestamp.
        n_classes: Number of output classes (default 2: no-change, change).
        fusion: Skip-connection fusion mode, ``"diff"`` (absolute feature
            difference) or ``"conc"`` (channel concatenation).
        base_channels: Width of the first encoder stage (doubled per stage).
        bilinear: Use bilinear upsampling instead of transposed convolutions.
    """

    VALID_FUSIONS = ("diff", "conc")

    def __init__(
        self,
        in_channels: int = 4,
        n_classes: int = 2,
        fusion: str = "diff",
        base_channels: int = 64,
        bilinear: bool = True,
    ) -> None:
        super().__init__()
        if fusion not in self.VALID_FUSIONS:
            raise ValueError(
                f"Unsupported fusion mode {fusion!r}. "
                f"Expected one of {self.VALID_FUSIONS}."
            )
        if base_channels < 4:
            raise ValueError("base_channels must be >= 4")

        self.in_channels = in_channels
        self.n_channels = in_channels
        self.n_classes = n_classes
        self.fusion = fusion
        self.base_channels = base_channels
        self.bilinear = bilinear

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8
        c5 = base_channels * 8 if bilinear else base_channels * 16

        # Shared multi-scale encoder
        self.inc = _conv_block(in_channels, c1)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), _conv_block(c1, c2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), _conv_block(c2, c3))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), _conv_block(c3, c4))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), _conv_block(c4, c5))

        mult = 1 if fusion == "diff" else 2

        # Multi-scale decoder
        self.up1 = _SiameseUp(c5 * mult, c4 * mult, c4, bilinear=bilinear)
        self.up2 = _SiameseUp(c4, c3 * mult, c3, bilinear=bilinear)
        self.up3 = _SiameseUp(c3, c2 * mult, c2, bilinear=bilinear)
        self.up4 = _SiameseUp(c2, c1 * mult, c1, bilinear=bilinear)
        self.outc = nn.Conv2d(c1, n_classes, kernel_size=1)

    def _encode(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        return x1, x2, x3, x4, x5

    def _fuse(self, f_before: torch.Tensor, f_after: torch.Tensor) -> torch.Tensor:
        if self.fusion == "diff":
            return torch.abs(f_after - f_before)
        return torch.cat([f_before, f_after], dim=1)

    def forward(
        self, image_before: torch.Tensor, image_after: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass on a bi-temporal pair.

        Args:
            image_before: Earlier timestamp tensor ``(N, C, H, W)``.
            image_after: Later timestamp tensor ``(N, C, H, W)``.

        Returns:
            Change logits tensor ``(N, n_classes, H, W)``.
        """
        b1, b2, b3, b4, b5 = self._encode(image_before)
        a1, a2, a3, a4, a5 = self._encode(image_after)

        x = self.up1(self._fuse(b5, a5), self._fuse(b4, a4))
        x = self.up2(x, self._fuse(b3, a3))
        x = self.up3(x, self._fuse(b2, a2))
        x = self.up4(x, self._fuse(b1, a1))
        return self.outc(x)

    def predict(
        self, image_before: torch.Tensor, image_after: torch.Tensor
    ) -> torch.Tensor:
        """Return change class probabilities ``(N, n_classes, H, W)``."""
        logits = self.forward(image_before, image_after)
        return F.softmax(logits, dim=1)

    def predict_binary(
        self,
        image_before: torch.Tensor,
        image_after: torch.Tensor,
        threshold: float = 0.5,
    ) -> torch.Tensor:
        """Return binary change map ``(N, H, W)`` using class-1 probability."""
        probs = self.predict(image_before, image_after)
        change_prob = probs[:, 1, :, :]
        return (change_prob > threshold).long()


def get_change_model(
    model_name: str = "siamese_unet_diff", **kwargs
) -> nn.Module:
    """
    Factory function for bi-temporal change-detection architectures.

    Args:
        model_name: One of ``"siamese"``, ``"early_fusion"``,
            ``"siamese_unet_diff"``, or ``"siamese_unet_conc"``.
        **kwargs: Architecture keyword arguments forwarded to the constructor.

    Returns:
        Instantiated change-detection ``nn.Module``.
    """
    registry = {
        "siamese": lambda **kw: SiameseNetwork(**kw),
        "early_fusion": lambda **kw: EarlyFusion(**kw),
        "siamese_unet_diff": lambda **kw: SiameseUNet(fusion="diff", **kw),
        "siamese_unet_conc": lambda **kw: SiameseUNet(fusion="conc", **kw),
    }
    if model_name not in registry:
        raise ValueError(
            f"Change model {model_name!r} not found. "
            f"Available models: {list(registry.keys())}"
        )
    return registry[model_name](**kwargs)
