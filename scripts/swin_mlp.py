"""2D Swin-MLP mixer U-Net (Abouei et al. 2024, Phys. Med. Biol. 69 115048, fig. 1-3), adapted from 3D cardiac MRI
to 10 m Sentinel-2 crops. Drop-in replacement for unet_train.UNet: same (B, C, H, W) -> (B, n_cls, H, W) interface.

As in the paper:
  - 1x1 conv in (32 ch) and 1x1 conv out; encoder 64-128-256-512, decoder 256-128-64-32, concatenated skips
  - every Swin-MLP block = resample conv 3x3 (stride 2 down / transposed conv up) + norm + GELU,
    then window partition -> MLP-mixer (token mixing, channel mixing, both residual) -> window recover,
    then the same on windows shifted by N/2 (cyclic roll, as in the paper: no attention mask)
  - token-mixing MLP mixes the N*N pixels inside a window; channel-mixing MLP mixes channels per pixel
Choices for this data (not in the paper):
  - 2D, not 3D; window sizes 8, 8, 4, 4 for the 4 encoder levels (paper: 4, 8, 4, 4 in 3D)
  - hidden widths: token MLP 4 x N*N, channel MLP 2 x channels (paper uses 256..2048 / 64..512 for 3D windows)
  - GroupNorm after convs (paper: instance norm; GroupNorm is batch-size independent and matches our U-Net)
  - input crops must be divisible by 16 x 4 = 64 per side at the deepest level only if windows are to fit;
    the trainers use 128 crops and 256 tiles, which fit
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Mixer(nn.Module):
    """One MLP-mixer layer on windows: x (B*nW, T, C) with T = N*N tokens."""
    def __init__(self, tokens, ch, tok_mult=4, ch_mult=2, drop=0.0):
        super().__init__()
        self.n1 = nn.LayerNorm(ch)
        self.tok = nn.Sequential(nn.Linear(tokens, tokens * tok_mult), nn.GELU(), nn.Dropout(drop), nn.Linear(tokens * tok_mult, tokens))
        self.n2 = nn.LayerNorm(ch)
        self.chn = nn.Sequential(nn.Linear(ch, ch * ch_mult), nn.GELU(), nn.Dropout(drop), nn.Linear(ch * ch_mult, ch))

    def forward(self, x):
        x = x + self.tok(self.n1(x).transpose(1, 2)).transpose(1, 2)        # token mixing (across pixels)
        return x + self.chn(self.n2(x))                                      # channel mixing (across features)


def to_windows(x, n):
    B, C, H, W = x.shape
    x = x.view(B, C, H // n, n, W // n, n).permute(0, 2, 4, 3, 5, 1)       # B, h, w, n, n, C
    return x.reshape(-1, n * n, C), (B, C, H, W)


def from_windows(t, n, shape):
    B, C, H, W = shape
    return t.view(B, H // n, W // n, n, n, C).permute(0, 5, 1, 3, 2, 4).reshape(B, C, H, W)


class SwinMLPBlock(nn.Module):
    def __init__(self, cin, cout, win, mode, drop=0.0):
        super().__init__()
        if mode == "down":
            conv = nn.Conv2d(cin, cout, 3, 2, 1, padding_mode="reflect")
        elif mode == "up":
            conv = nn.ConvTranspose2d(cin, cout, 2, 2)
        else:
            conv = nn.Conv2d(cin, cout, 3, 1, 1, padding_mode="reflect")
        self.resample = nn.Sequential(conv, nn.GroupNorm(8, cout), nn.GELU())
        self.win = win
        self.m1 = Mixer(win * win, cout, drop=drop)
        self.m2 = Mixer(win * win, cout, drop=drop)

    def mix(self, x, mixer, shift):
        n = self.win
        if x.shape[-1] % n or x.shape[-2] % n:                               # map not divisible into windows: skip mixing
            return x
        if shift:
            x = torch.roll(x, (-(n // 2), -(n // 2)), (-2, -1))
        t, shp = to_windows(x, n)
        x = from_windows(mixer(t), n, shp)
        if shift:
            x = torch.roll(x, (n // 2, n // 2), (-2, -1))
        return x

    def forward(self, x):
        x = self.resample(x)
        x = self.mix(x, self.m1, shift=False)                                # window partition
        return self.mix(x, self.m2, shift=True)                              # shifted window partition


class SwinMLPUNet(nn.Module):
    def __init__(self, cin, n_cls=3, base=32, wins=(8, 8, 4, 4), drop=0.1):
        super().__init__()
        ch = [base * 2 ** i for i in range(5)]                               # 32 64 128 256 512
        self.inp = nn.Sequential(nn.Conv2d(cin, ch[0], 1), nn.GroupNorm(8, ch[0]), nn.GELU())
        self.downs = nn.ModuleList([SwinMLPBlock(ch[i], ch[i + 1], wins[i], "down", drop) for i in range(4)])
        self.ups = nn.ModuleList([SwinMLPBlock(ch[i + 1] if i == 3 else ch[i + 1] * 2, ch[i], wins[max(i - 1, 0)], "up", drop)
                                  for i in reversed(range(4))])
        self.out = nn.Conv2d(ch[0] * 2, n_cls, 1)

    def forward(self, x):
        skips = [self.inp(x)]
        h = skips[0]
        for d in self.downs:
            h = d(h); skips.append(h)
        skips.pop()                                                          # deepest level has no skip partner
        for up in self.ups:
            h = torch.cat([up(h), skips.pop()], 1)
        return self.out(h)


if __name__ == "__main__":
    m = SwinMLPUNet(8)
    for s in (128, 256):
        print(s, m(torch.randn(2, 8, s, s)).shape)
    print(f"{sum(p.numel() for p in m.parameters()) / 1e6:.1f} M parameters")
