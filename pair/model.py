"""U-Net with an optional physical readout at the last 64² decoder block."""

from math import sqrt

import torch
import torch.nn.functional as F
from torch import nn


def fourier_lift(x, size):
    """Copy native rFFT bins, including Nyquist, and preserve constant fields."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        h, w = x.shape[-2:]
        if h % 2 or w % 2 or size < max(h, w):
            raise ValueError("Expected an even grid no larger than the target")
        src = torch.fft.rfft2(x.float())
        dst = src.new_zeros(*src.shape[:-2], size, size // 2 + 1)
        dst[..., : h // 2, : w // 2 + 1] = src[..., : h // 2, :]
        dst[..., -h // 2 :, : w // 2 + 1] = src[..., -h // 2 :, :]
        return torch.fft.irfft2(dst * (size**2 / (h * w)), s=(size, size))


class Readout(nn.Conv2d):
    """Predict a physical field and lift it to the final output grid."""

    def __init__(self, channels, outputs, periodic):
        mode = "circular" if periodic else "replicate"
        center = nn.Conv2d(channels, outputs, 1)
        with torch.random.fork_rng(devices=[]):
            super().__init__(channels, outputs, 3, padding=1, padding_mode=mode)
        with torch.no_grad():
            self.weight.zero_()
            self.weight[:, :, 1, 1].copy_(center.weight[:, :, 0, 0])
            self.bias.copy_(center.bias)

    def forward(self, features, size):
        coarse = super().forward(features)
        if self.padding_mode == "circular":
            return fourier_lift(coarse, size)
        return F.interpolate(
            coarse, size=(size, size), mode="bilinear", align_corners=False
        )


def norm(c):
    groups = min(c // 4, 32)
    while c % groups:
        groups -= 1
    return nn.GroupNorm(groups, c)


class Conv(nn.Conv2d):
    """Reproduce the initialization and bias addition of the training models."""

    def __init__(self, cin, cout, k=3, *, zero=False, output=False):
        self.zero, self.output = zero, output
        super().__init__(cin, cout, k, padding=k // 2)

    def reset_parameters(self):
        fan = self.weight[0].numel()
        gain = 0 if self.zero else sqrt(1 / 3)
        with torch.no_grad():
            for p in (self.weight, self.bias):
                if self.output:
                    p.copy_(sqrt(1 / fan) * torch.randn(p.shape) * (p is self.weight))
                else:
                    p.copy_(sqrt(3 / fan) * (torch.rand(p.shape) * 2 - 1) * gain)

    def forward(self, x):
        y = self._conv_forward(x, self.weight.to(x.dtype), None)
        return y + self.bias.to(x.dtype)[None, :, None, None]


class Block(nn.Module):
    def __init__(self, cin, cout, scale=1, attention=False):
        super().__init__()
        self.scale = scale
        self.norm0 = norm(cin)
        self.conv0 = Conv(cin, cout)
        self.norm1 = norm(cout)
        self.conv1 = Conv(cout, cout, zero=True)
        self.skip = Conv(cin, cout, 1) if cin != cout else nn.Identity()
        self.heads = cout // 64 if attention else 0
        if self.heads:
            self.norm2 = norm(cout)
            self.qkv = Conv(cout, 3 * cout, 1)
            self.proj = Conv(cout, cout, 1, zero=True)

    def resize(self, x):
        if self.scale == 2:
            return F.interpolate(x, scale_factor=2, mode="nearest")
        if self.scale == 0.5:
            return F.avg_pool2d(x, 2)
        return x

    def forward(self, x):
        h = self.conv0(self.resize(F.silu(self.norm0(x))))
        h = self.conv1(F.dropout(F.silu(self.norm1(h)), 0.2, self.training))
        x = h + self.skip(self.resize(x))
        if self.heads:
            b, c, _, _ = x.shape
            q, k, v = (
                self.qkv(self.norm2(x))
                .reshape(b * self.heads, c // self.heads, 3, -1)
                .unbind(2)
            )
            scores = torch.einsum(
                "ncq,nck->nqk", q.float(), (k / sqrt(k.size(1))).float()
            )
            attn = scores.float().softmax(-1).to(v.dtype)
            x = x + self.proj(torch.einsum("nqk,nck->ncq", attn, v).reshape_as(x))
        return x


class UNet(nn.Module):
    """NCHW input and output. The acoustic input ends in two static maps."""

    def __init__(self, task="ns", pair=True, *, size=None, width=16):
        super().__init__()
        self.size = size or {"ns": 256, "rd": 128, "acoustic": 256}[task]
        self.inputs, self.outputs = (5, 3) if task == "acoustic" else (2, 2)
        if self.size % 32 or width < 4:
            raise ValueError("Use a multiple of 32 and width >= 4")
        resolutions = [self.size >> i for i in range(6)]
        self.tap = 64 if size is None else self.size // (2 if task == "rd" else 4)
        self.enc, self.dec = nn.ModuleDict(), nn.ModuleDict()
        levels = list(zip(resolutions, [width * m for m in (1, 2, 4, 8, 8, 8)]))
        c = width
        skips = []
        for i, (r, out) in enumerate(levels):
            key = f"{r}x{r}_"
            if i == 0:
                self.enc[key + "conv"] = Conv(self.inputs + 2, c)
            else:
                self.enc[key + "down"] = Block(c, c, 0.5)
            skips.append(c)
            for j in range(2):
                self.enc[key + f"block{j}"] = Block(c, out)
                c = out
                skips.append(c)
        for i, (r, out) in enumerate(reversed(levels)):
            key = f"{r}x{r}_"
            if i == 0:
                self.dec[key + "in0"] = Block(c, c, attention=True)
                self.dec[key + "in1"] = Block(c, c)
            else:
                self.dec[key + "up"] = Block(c, c, 2)
            for j in range(3):
                self.dec[key + f"block{j}"] = Block(c + skips.pop(), out)
                c = out
        self.out_norm = norm(c)
        self.out_conv = Conv(c, self.outputs, output=True)
        if task != "ns":
            for layer in self.modules():
                if isinstance(layer, Conv):
                    layer.padding_mode = "replicate"
        self.readout = (
            Readout(dict(levels)[self.tap], self.outputs, task == "ns")
            if pair
            else None
        )
        coord = torch.linspace(0, 1, self.size)
        self.register_buffer(
            "grid",
            torch.stack(torch.meshgrid(coord, coord, indexing="ij")),
            persistent=False,
        )

    def forward(self, x, *, parts=False):
        if x.shape[1:] != (self.inputs, self.size, self.size):
            raise ValueError(f"Expected (B,{self.inputs},{self.size},{self.size})")
        x = torch.cat([x, self.grid.expand(x.shape[0], -1, -1, -1)], 1)
        skips = []
        for block in self.enc.values():
            x = block(x)
            skips.append(x)
        for key, block in self.dec.items():
            if "_block" in key:
                x = torch.cat([x, skips.pop()], 1)
            x = block(x)
            if key == f"{self.tap}x{self.tap}_block2":
                feature = x
        final = self.out_conv(F.silu(self.out_norm(x)))
        extra = (
            self.readout(feature, self.size)
            if self.readout is not None
            else torch.zeros_like(final)
        )
        return (final, extra) if parts else final + extra
