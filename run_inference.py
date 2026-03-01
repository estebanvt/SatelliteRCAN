#!/usr/bin/env python3
"""
Run super-resolution inference on your own images using trained models.

Models (all perform 4× upscaling):
  rcan   - Best quality (PSNR 28.34, SSIM 0.7596) [default]
  srcnn  - Fastest, lightest
  lapsrn - Progressive 2× upsampling
  srgan  - GAN-based, perceptually sharp

Usage:
  # Single image
  python run_inference.py --input photo.png

  # Whole folder
  python run_inference.py --input my_images/ --model rcan

  # Choose model and output dir
  python run_inference.py --input photo.png --model srgan --output_dir results/

  # Custom weights path
  python run_inference.py --input photo.png --weights my_weights/best.pth
"""

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image


# ── Model definitions (must match the notebooks exactly) ──────────────────────

class ChannelAttention(nn.Module):
    def __init__(self, num_features, reduction):
        super().__init__()
        self.module = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(num_features, num_features // reduction, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_features // reduction, num_features, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.module(x)


class RCAB(nn.Module):
    def __init__(self, num_features, reduction):
        super().__init__()
        self.module = nn.Sequential(
            nn.Conv2d(num_features, num_features, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_features, num_features, kernel_size=3, padding=1),
            ChannelAttention(num_features, reduction),
        )

    def forward(self, x):
        return x + self.module(x)


class RG(nn.Module):
    def __init__(self, num_features, num_rcab, reduction):
        super().__init__()
        self.module = nn.Sequential(
            *[RCAB(num_features, reduction) for _ in range(num_rcab)],
            nn.Conv2d(num_features, num_features, kernel_size=3, padding=1),
        )

    def forward(self, x):
        return x + self.module(x)


class RCAN(nn.Module):
    def __init__(self, scale=4, num_features=64, num_rg=6, num_rcab=16, reduction=16):
        super().__init__()
        self.sf = nn.Conv2d(3, num_features, kernel_size=3, padding=1)
        self.rgs = nn.Sequential(*[RG(num_features, num_rcab, reduction) for _ in range(num_rg)])
        self.conv1 = nn.Conv2d(num_features, num_features, kernel_size=3, padding=1)
        self.upscale = nn.Sequential(
            nn.Conv2d(num_features, num_features * (scale ** 2), kernel_size=3, padding=1),
            nn.PixelShuffle(scale),
        )
        self.conv2 = nn.Conv2d(num_features, 3, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.sf(x)
        residual = x
        x = self.rgs(x)
        x = self.conv1(x)
        x += residual
        x = self.upscale(x)
        x = self.conv2(x)
        return x


class SRCNN(nn.Module):
    def __init__(self, num_channels=1):
        super().__init__()
        self.conv1 = nn.Conv2d(num_channels, 64, kernel_size=9, padding=9 // 2)
        self.conv2 = nn.Conv2d(64, 32, kernel_size=5, padding=5 // 2)
        self.conv3 = nn.Conv2d(32, num_channels, kernel_size=5, padding=5 // 2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.conv3(x)
        return x


def _get_upsample_filter(size):
    factor = (size + 1) // 2
    center = factor - 1 if size % 2 == 1 else factor - 0.5
    og = np.ogrid[:size, :size]
    f = (1 - abs(og[0] - center) / factor) * (1 - abs(og[1] - center) / factor)
    return torch.from_numpy(f).float()


class ConvBlock(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for _ in range(10):
            layers += [
                nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        layers.append(nn.ConvTranspose2d(64, 64, kernel_size=4, stride=2, padding=1, bias=False))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.cov_block = nn.Sequential(*layers)

    def forward(self, x):
        return self.cov_block(x)


class LAPSRN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_input = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.relu = nn.LeakyReLU(0.2, inplace=True)
        self.convt_I1 = nn.ConvTranspose2d(3, 3, kernel_size=4, stride=2, padding=1, bias=False)
        self.convt_R1 = nn.Conv2d(64, 3, kernel_size=3, stride=1, padding=1, bias=False)
        self.convt_F1 = nn.Sequential(ConvBlock())
        self.convt_I2 = nn.ConvTranspose2d(3, 3, kernel_size=4, stride=2, padding=1, bias=False)
        self.convt_R2 = nn.Conv2d(64, 3, kernel_size=3, stride=1, padding=1, bias=False)
        self.convt_F2 = nn.Sequential(ConvBlock())
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))
                if m.bias is not None:
                    m.bias.data.zero_()
            if isinstance(m, nn.ConvTranspose2d):
                c1, c2, h, w = m.weight.data.size()
                weight = _get_upsample_filter(h)
                m.weight.data = weight.view(1, 1, h, w).repeat(c1, c2, 1, 1)
                if m.bias is not None:
                    m.bias.data.zero_()

    def forward(self, x):
        out = self.relu(self.conv_input(x))
        convt_F1 = self.convt_F1(out)
        HR_2x = self.convt_I1(x) + self.convt_R1(convt_F1)
        convt_F2 = self.convt_F2(convt_F1)
        HR_4x = self.convt_I2(HR_2x) + self.convt_R2(convt_F2)
        return HR_2x, HR_4x


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.prelu = nn.PReLU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        r = self.prelu(self.bn1(self.conv1(x)))
        r = self.bn2(self.conv2(r))
        return x + r


class UpsampleBLock(nn.Module):
    def __init__(self, in_channels, up_scale):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels * up_scale ** 2, kernel_size=3, padding=1)
        self.pixel_shuffle = nn.PixelShuffle(up_scale)
        self.prelu = nn.PReLU()

    def forward(self, x):
        return self.prelu(self.pixel_shuffle(self.conv(x)))


class Generator(nn.Module):
    def __init__(self, scale_factor):
        super().__init__()
        upsample_block_num = int(math.log(scale_factor, 2))
        self.block1 = nn.Sequential(nn.Conv2d(3, 32, kernel_size=9, padding=4), nn.PReLU())
        self.block2 = ResidualBlock(32)
        self.block3 = ResidualBlock(32)
        self.block4 = ResidualBlock(32)
        self.block5 = ResidualBlock(32)
        self.block6 = ResidualBlock(32)
        self.block7 = nn.Sequential(nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32))
        block8 = [UpsampleBLock(32, 2) for _ in range(upsample_block_num)]
        block8.append(nn.Conv2d(32, 3, kernel_size=9, padding=4))
        self.block8 = nn.Sequential(*block8)

    def forward(self, x):
        b1 = self.block1(x)
        b2 = self.block2(b1)
        b3 = self.block3(b2)
        b4 = self.block4(b3)
        b5 = self.block5(b4)
        b6 = self.block6(b5)
        b7 = self.block7(b6)
        return (torch.tanh(self.block8(b1 + b7)) + 1) / 2


# ── YCbCr helpers for SRCNN ───────────────────────────────────────────────────

def rgb_to_ycbcr(img_np):
    """Convert HxWx3 float32 [0,255] RGB array to YCbCr."""
    y  = 16.  + (64.738  * img_np[:, :, 0] + 129.057 * img_np[:, :, 1] +  25.064 * img_np[:, :, 2]) / 256.
    cb = 128. + (-37.945 * img_np[:, :, 0] -  74.494 * img_np[:, :, 1] + 112.439 * img_np[:, :, 2]) / 256.
    cr = 128. + (112.439 * img_np[:, :, 0] -  94.154 * img_np[:, :, 1] -  18.285 * img_np[:, :, 2]) / 256.
    return np.stack([y, cb, cr], axis=2)


def ycbcr_to_rgb(img_np):
    """Convert HxWx3 YCbCr array to uint8 RGB."""
    r = 298.082 * img_np[:, :, 0] / 256. + 408.583 * img_np[:, :, 2] / 256. - 222.921
    g = 298.082 * img_np[:, :, 0] / 256. - 100.291 * img_np[:, :, 1] / 256. - 208.120 * img_np[:, :, 2] / 256. + 135.576
    b = 298.082 * img_np[:, :, 0] / 256. + 516.412 * img_np[:, :, 1] / 256. - 276.836
    return np.clip(np.stack([r, g, b], axis=2), 0, 255).astype(np.uint8)


# ── Model loading ─────────────────────────────────────────────────────────────

def _load_weights(model, path, device):
    state_dict = model.state_dict()
    for n, p in torch.load(path, map_location=device).items():
        if n in state_dict:
            state_dict[n].copy_(p)
        else:
            raise KeyError(f"Unexpected key in weights file: {n}")
    return model


def load_model(model_name, weights_path, device):
    if model_name == "rcan":
        model = RCAN(scale=4, num_features=64, num_rg=6, num_rcab=16, reduction=16)
    elif model_name == "srcnn":
        model = SRCNN(num_channels=1)
    elif model_name == "lapsrn":
        model = LAPSRN()
    elif model_name == "srgan":
        model = Generator(scale_factor=4)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model = _load_weights(model, weights_path, device)
    return model.to(device).eval()


# ── Per-model inference ───────────────────────────────────────────────────────

@torch.no_grad()
def infer_rcan(model, img_pil, device):
    arr = np.array(img_pil.convert("RGB")).astype(np.float32) / 255.0
    t = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(device)
    out = model(t).clamp(0.0, 1.0)
    out_np = (out.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    return Image.fromarray(out_np)


@torch.no_grad()
def infer_srcnn(model, img_pil, device):
    # SRCNN was trained on bicubic-upsampled images; upsample 4× first
    w, h = img_pil.size
    lr = img_pil.convert("RGB")
    upsampled = lr.resize((w * 4, h * 4), Image.BICUBIC)
    arr = np.array(upsampled).astype(np.float32)
    ycbcr = rgb_to_ycbcr(arr)
    y = ycbcr[:, :, 0] / 255.0
    t = torch.from_numpy(y).unsqueeze(0).unsqueeze(0).to(device)
    pred_y = model(t).clamp(0.0, 1.0)
    pred_y_np = pred_y.squeeze().cpu().numpy() * 255.0
    out_ycbcr = np.stack([pred_y_np, ycbcr[:, :, 1], ycbcr[:, :, 2]], axis=2)
    return Image.fromarray(ycbcr_to_rgb(out_ycbcr))


@torch.no_grad()
def infer_lapsrn(model, img_pil, device):
    arr = np.array(img_pil.convert("RGB")).astype(np.float32) / 255.0
    t = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(device)
    _, hr_4x = model(t)
    hr_4x = hr_4x.clamp(0.0, 1.0)
    out_np = (hr_4x.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    return Image.fromarray(out_np)


@torch.no_grad()
def infer_srgan(model, img_pil, device):
    arr = np.array(img_pil.convert("RGB")).astype(np.float32) / 255.0
    t = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(device)
    out = model(t).clamp(0.0, 1.0)
    out_np = (out.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    return Image.fromarray(out_np)


INFER_FN = {
    "rcan": infer_rcan,
    "srcnn": infer_srcnn,
    "lapsrn": infer_lapsrn,
    "srgan": infer_srgan,
}

DEFAULT_WEIGHTS = {
    "rcan": "weight_rcan/best.pth",
    "srcnn": "weight_srcnn/best.pth",
    "lapsrn": "weight_lapsrn/best.pth",
    "srgan": "weight_srgan/best.pth",
}

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


# ── CLI ───────────────────────────────────────────────────────────────────────

def collect_images(input_path):
    p = Path(input_path)
    if p.is_file():
        return [p]
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        if not files:
            sys.exit(f"No image files found in {p}")
        return files
    sys.exit(f"Input path not found: {p}")


def main():
    parser = argparse.ArgumentParser(
        description="Super-resolution inference on custom images.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--input", required=True, help="Path to an image file or a folder of images.")
    parser.add_argument(
        "--model",
        default="rcan",
        choices=["rcan", "srcnn", "lapsrn", "srgan"],
        help="Which SR model to use (default: rcan).",
    )
    parser.add_argument("--weights", default=None, help="Path to model weights (.pth). Defaults to weight_<model>/best.pth.")
    parser.add_argument("--output_dir", default="outputs", help="Directory to save results (default: outputs/).")
    args = parser.parse_args()

    weights_path = args.weights or DEFAULT_WEIGHTS[args.model]
    if not os.path.isfile(weights_path):
        sys.exit(
            f"Weights file not found: {weights_path}\n"
            f"Make sure you have trained the {args.model.upper()} model first, or specify --weights."
        )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")
    print(f"Model  : {args.model.upper()}")
    print(f"Weights: {weights_path}")

    print("Loading model...", end=" ", flush=True)
    model = load_model(args.model, weights_path, device)
    print("done.")

    images = collect_images(args.input)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    infer = INFER_FN[args.model]
    for i, img_path in enumerate(images, 1):
        print(f"[{i}/{len(images)}] {img_path.name} ...", end=" ", flush=True)
        img = Image.open(img_path)
        result = infer(model, img, device)
        out_path = out_dir / f"{img_path.stem}_{args.model}_sr{img_path.suffix}"
        result.save(out_path)
        w_in, h_in = img.size
        w_out, h_out = result.size
        print(f"{w_in}x{h_in} → {w_out}x{h_out}  saved to {out_path}")

    print(f"\nDone! {len(images)} image(s) saved to {out_dir}/")


if __name__ == "__main__":
    main()
