import math

import torch
from torch import nn
from torch.nn import functional as F


def device_name():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_channels)
        self.time = nn.Linear(64, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.skip = (nn.Identity() if in_channels == out_channels
                     else nn.Conv2d(in_channels, out_channels, 1))

    def forward(self, x, time):
        h = self.norm1(self.conv1(x))
        h = F.silu(h + self.time(time)[:, :, None, None])
        h = self.norm2(self.conv2(h))
        return F.silu(h + self.skip(x))


class UNet(nn.Module):
    """Predict the noise in a 64 x 64 RGB image at a given timestep."""

    def __init__(self):
        super().__init__()
        frequencies = torch.exp(-math.log(10000) * torch.arange(32) / 31)
        self.register_buffer("frequencies", frequencies)
        self.time_mlp = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 64))
        self.encoder1 = Block(3, 32)
        self.encoder2 = Block(32, 64)
        self.middle1 = Block(64, 96)
        self.middle2 = Block(96, 96)
        self.decoder2 = Block(96 + 64, 64)
        self.decoder1 = Block(64 + 32, 32)
        self.output = nn.Conv2d(32, 3, 3, padding=1)

    def forward(self, x, t):
        angles = t[:, None] * self.frequencies
        time = self.time_mlp(torch.cat([angles.sin(), angles.cos()], dim=1))
        h1 = self.encoder1(x, time)
        h2 = self.encoder2(F.avg_pool2d(h1, 2), time)
        h = self.middle1(F.avg_pool2d(h2, 2), time)
        h = self.middle2(h, time)
        h = self.decoder2(torch.cat([F.interpolate(h, scale_factor=2), h2], dim=1), time)
        h = self.decoder1(torch.cat([F.interpolate(h, scale_factor=2), h1], dim=1), time)
        return self.output(h)


class Diffusion(nn.Module):
    def __init__(self, steps=100):
        super().__init__()
        self.steps = steps
        # Cosine schedule. Compute the coefficients on CPU before moving to the GPU.
        t = torch.arange(steps + 1, dtype=torch.float64) / steps
        curve = torch.cos((t + 0.008) / 1.008 * math.pi / 2).square()
        beta = (1 - curve[1:] / curve[:-1]).clamp(max=0.999)
        alpha = 1 - beta
        cumulative = alpha.cumprod(0)
        previous = torch.cat([torch.ones_like(cumulative[:1]), cumulative[:-1]])

        self.register_buffer("signal", cumulative.sqrt().float())
        self.register_buffer("noise", (1 - cumulative).sqrt().float())
        # Coefficients of q(x_{t-1} | x_t, x_0) for reverse sampling.
        self.register_buffer("weight_clean", (beta * previous.sqrt() / (1 - cumulative)).float())
        self.register_buffer("weight_noisy", (alpha.sqrt() * (1 - previous) / (1 - cumulative)).float())
        self.register_buffer("std", (beta * (1 - previous) / (1 - cumulative)).sqrt().float())

    def loss(self, model, images):
        t = torch.randint(self.steps, (len(images),), device=images.device)
        noise = torch.randn_like(images)
        noisy = self.signal[t, None, None, None] * images + self.noise[t, None, None, None] * noise
        return F.mse_loss(model(noisy, t), noise)

    @torch.no_grad()
    def sample(self, model, count):
        x = torch.randn(count, 3, 64, 64, device=self.signal.device)
        for step in reversed(range(self.steps)):
            t = torch.full((count,), step, device=x.device, dtype=torch.long)
            clean = ((x - self.noise[step] * model(x, t)) / self.signal[step]).clamp(-1, 1)
            x = self.weight_clean[step] * clean + self.weight_noisy[step] * x
            if step > 0:
                x = x + self.std[step] * torch.randn_like(x)
        return x.clamp(-1, 1)
