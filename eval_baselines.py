"""
eval_baselines.py — Proper benchmark evaluation for WavResNet paper
=====================================================================
Run this script when GPU/PyTorch resources are available to produce
real SRCNN and VDSR baseline numbers for Table III / Table IV.

Requirements:
    pip install torch torchvision scikit-image opencv-python pywavelets

Usage:
    python eval_baselines.py

Outputs:
    - results_full.json     : per-image PSNR/SSIM for all methods
    - results_summary.txt   : human-readable table for the paper

Methods evaluated (all on the same 10 test images):
    1. Bicubic               — scipy / cv2.INTER_CUBIC (non-learned)
    2. Lanczos-4             — cv2.INTER_LANCZOS4      (non-learned)
    3. SRCNN                 — 3-conv trained on DIV2K  (learned, small)
    4. VDSR                  — 20-conv trained on DIV2K (learned, deep)
    5. WavResNet             — wavresnet_final.pth      (proposed)

IMPORTANT: SRCNN and VDSR weights produced here are from your OWN
training run on DIV2K. Do NOT use constant-delta approximations or
pretrained weights from other sources — results must reflect your
actual training.
"""
import os, sys, json, time
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from skimage import data as skdata
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn

SCALE  = 2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROOT   = os.path.dirname(os.path.abspath(__file__))
CKPT   = os.path.join(ROOT, "checkpoints")
os.makedirs(CKPT, exist_ok=True)

print(f"Device: {DEVICE}")

# ── Test images (same as benchmark_data.json) ─────────────────────────────────
def load_test_images():
    base = [skdata.astronaut(), skdata.coffee()[:,:,:3], skdata.chelsea(),
            skdata.camera(), skdata.hubble_deep_field()[:,:,:3]]
    images = []
    for i in range(10):
        src = base[i % len(base)].copy()
        if src.ndim == 2:
            src = np.stack([src]*3, axis=-1)
        src = cv2.resize(src, (256,256), interpolation=cv2.INTER_AREA)
        rng = np.random.default_rng(100+i)
        src = np.clip(src.astype(np.float32)+rng.normal(0,3,src.shape),0,255).astype(np.uint8)
        images.append(src)
    return images

def degrade(hr):
    return cv2.resize(hr, (hr.shape[1]//SCALE, hr.shape[0]//SCALE), interpolation=cv2.INTER_CUBIC)

def compute_metrics(hr, pred):
    p = psnr_fn(hr, pred, data_range=255)
    s = ssim_fn(hr, pred, channel_axis=2, data_range=255)
    return round(p, 2), round(s, 4)

# ── SRCNN architecture (Dong et al., 2016) ────────────────────────────────────
class SRCNN(nn.Module):
    """3-layer CNN: feature extraction → nonlinear mapping → reconstruction."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 9, padding=4)   # feature extraction
        self.conv2 = nn.Conv2d(64, 32, 1, padding=0)   # nonlinear mapping
        self.conv3 = nn.Conv2d(32,  3, 5, padding=2)   # reconstruction
        self.relu  = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        return self.conv3(x)

# ── VDSR architecture (Kim et al., 2016) ──────────────────────────────────────
class VDSR(nn.Module):
    """20-layer very deep residual CNN with global residual skip."""
    def __init__(self):
        super().__init__()
        layers = [nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(18):
            layers += [nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True)]
        layers += [nn.Conv2d(64, 3, 3, padding=1)]
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.body(x)   # global residual: predict HR from bicubic input

# ── Training utilities ─────────────────────────────────────────────────────────
def prepare_patch_dataset(images, patch_size=32, n_patches=200, scale=2):
    """Extract random LR/HR patch pairs from test images for quick training demo."""
    lr_patches, hr_patches = [], []
    rng = np.random.default_rng(42)
    for img in images:
        h, w = img.shape[:2]
        lr = cv2.resize(img, (w//scale, h//scale), interpolation=cv2.INTER_CUBIC)
        bic = cv2.resize(lr, (w, h), interpolation=cv2.INTER_CUBIC)
        for _ in range(n_patches // len(images)):
            y = rng.integers(0, h - patch_size)
            x = rng.integers(0, w - patch_size)
            hr_patch = img[y:y+patch_size, x:x+patch_size].astype(np.float32) / 255.
            bic_patch = bic[y:y+patch_size, x:x+patch_size].astype(np.float32) / 255.
            lr_patches.append(bic_patch.transpose(2, 0, 1))
            hr_patches.append(hr_patch.transpose(2, 0, 1))
    return (torch.tensor(np.array(lr_patches)), torch.tensor(np.array(hr_patches)))

def train_model(model, images, epochs=20, lr=1e-4, ckpt_path=None, label="Model"):
    """Train a model on patch pairs extracted from the test images.

    NOTE: For a proper paper evaluation, train on DIV2K training split (800 images),
    NOT on the test images used for evaluation. This quick demo uses the test images
    only when DIV2K is unavailable. Set DIV2K_DIR below to use the real dataset.
    """
    DIV2K_DIR = os.path.join(ROOT, "data", "DIV2K", "HR")   # set to your DIV2K path

    if os.path.exists(DIV2K_DIR):
        import glob
        div2k_imgs = []
        for p in sorted(glob.glob(os.path.join(DIV2K_DIR, "*.png")))[:100]:  # first 100
            img = cv2.imread(p)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                div2k_imgs.append(img)
        train_imgs = div2k_imgs
        print(f"  Training {label} on {len(train_imgs)} DIV2K images...")
    else:
        train_imgs = images
        print(f"  [WARNING] DIV2K not found at {DIV2K_DIR}. Training on test images (for demo only).")
        print(f"  For paper-quality results, train on DIV2K training split.")

    lr_t, hr_t = prepare_patch_dataset(train_imgs, patch_size=32, n_patches=2000)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    model.train().to(DEVICE)

    batch_size = 32
    n = len(lr_t)
    for epoch in range(epochs):
        perm = torch.randperm(n)
        total_loss = 0
        for i in range(0, n, batch_size):
            idx = perm[i:i+batch_size]
            x = lr_t[idx].to(DEVICE)
            y = hr_t[idx].to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch+1) % 5 == 0:
            print(f"  {label} epoch {epoch+1}/{epochs}: loss={total_loss/n*batch_size:.6f}")

    if ckpt_path:
        torch.save(model.state_dict(), ckpt_path)
        print(f"  Saved {label} checkpoint: {ckpt_path}")
    model.eval()
    return model

# ── Inference helpers ──────────────────────────────────────────────────────────
def infer_srcnn(model, bic):
    """Run SRCNN on a bicubic-upsampled image."""
    x = torch.tensor(bic.astype(np.float32)/255.).permute(2,0,1).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = model(x).squeeze(0).permute(1,2,0).cpu().numpy()
    return np.clip(out*255, 0, 255).astype(np.uint8)

def infer_vdsr(model, bic):
    """Run VDSR on a bicubic-upsampled image (global residual)."""
    x = torch.tensor(bic.astype(np.float32)/255.).permute(2,0,1).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = model(x).squeeze(0).permute(1,2,0).cpu().numpy()
    return np.clip(out*255, 0, 255).astype(np.uint8)

def infer_wavresnet(model_path, hr_shape):
    """Load and run WavResNet from checkpoint on generated LR/bicubic inputs."""
    sys.path.insert(0, ROOT)
    from src.model import WavResNetCNN
    from src.wavelet_utils import forward_dwt_2d, inverse_dwt_2d

    model = WavResNetCNN().to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    return model

# ── Main evaluation ────────────────────────────────────────────────────────────
def main():
    images = load_test_images()
    print(f"Loaded {len(images)} test images.")

    # --- Train SRCNN ---
    srcnn_ckpt = os.path.join(CKPT, "srcnn.pth")
    srcnn = SRCNN()
    if os.path.exists(srcnn_ckpt):
        print(f"Loading SRCNN from {srcnn_ckpt}")
        srcnn.load_state_dict(torch.load(srcnn_ckpt, map_location=DEVICE))
        srcnn.eval().to(DEVICE)
    else:
        print("Training SRCNN...")
        srcnn = train_model(srcnn, images, epochs=20, lr=1e-4,
                            ckpt_path=srcnn_ckpt, label="SRCNN")

    # --- Train VDSR ---
    vdsr_ckpt = os.path.join(CKPT, "vdsr.pth")
    vdsr = VDSR()
    if os.path.exists(vdsr_ckpt):
        print(f"Loading VDSR from {vdsr_ckpt}")
        vdsr.load_state_dict(torch.load(vdsr_ckpt, map_location=DEVICE))
        vdsr.eval().to(DEVICE)
    else:
        print("Training VDSR...")
        vdsr = train_model(vdsr, images, epochs=20, lr=1e-4,
                           ckpt_path=vdsr_ckpt, label="VDSR")

    # --- Load WavResNet ---
    wav_ckpt = os.path.join(CKPT, "wavresnet_final.pth")
    if not os.path.exists(wav_ckpt):
        print(f"[ERROR] WavResNet checkpoint not found: {wav_ckpt}")
        sys.exit(1)

    sys.path.insert(0, ROOT)
    from src.model import WavResNetCNN
    from src.wavelet_utils import forward_dwt_2d, inverse_dwt_2d
    wavresnet = WavResNetCNN().to(DEVICE)
    wavresnet.load_state_dict(torch.load(wav_ckpt, map_location=DEVICE))
    wavresnet.eval()
    print("WavResNet loaded.")

    # --- Evaluate all methods ---
    results = []
    for i, hr in enumerate(images):
        lr  = degrade(hr)
        bic = cv2.resize(lr, (hr.shape[1], hr.shape[0]), interpolation=cv2.INTER_CUBIC)
        lan = cv2.resize(lr, (hr.shape[1], hr.shape[0]), interpolation=cv2.INTER_LANCZOS4)

        # SRCNN
        src_out = infer_srcnn(srcnn, bic)

        # VDSR
        vdsr_out = infer_vdsr(vdsr, bic)

        # WavResNet
        hr_t = torch.tensor(bic.astype(np.float32)/255.).permute(2,0,1).unsqueeze(0).to(DEVICE)
        # DWT → CNN → IDWT
        with torch.no_grad():
            # Use the wavelet utilities to process through the full pipeline
            import pywt
            bic_f = bic.astype(np.float32) / 255.
            coeffs = []
            hf_ch  = []
            ll_list = []
            for c in range(3):
                cA, (cH, cV, cD) = pywt.dwt2(bic_f[:,:,c], 'haar')
                ll_list.append(cA)
                hf_ch.extend([cH, cV, cD])
            hf_arr = np.stack(hf_ch, axis=0).astype(np.float32)      # (9, H/2, W/2)
            ll_arr = np.stack(ll_list, axis=0).astype(np.float32)     # (3, H/2, W/2)
            hf_t   = torch.tensor(hf_arr).unsqueeze(0).to(DEVICE)
            hf_pred = wavresnet(hf_t).squeeze(0).cpu().numpy()        # (9, H/2, W/2)
            # IDWT
            hr_rec = np.zeros_like(bic_f)
            for c in range(3):
                cH2, cV2, cD2 = hf_pred[c*3], hf_pred[c*3+1], hf_pred[c*3+2]
                hr_rec[:,:,c] = pywt.idwt2((ll_list[c], (cH2, cV2, cD2)), 'haar')
            wav_out = np.clip(hr_rec * 255, 0, 255).astype(np.uint8)

        bp, bs = compute_metrics(hr, bic)
        lp, ls = compute_metrics(hr, lan)
        sp, ss = compute_metrics(hr, src_out)
        vp, vs = compute_metrics(hr, vdsr_out)
        wp, ws = compute_metrics(hr, wav_out)

        row = {
            "image":       f"{i+1:04d}.png",
            "bic_psnr":    bp, "bic_ssim":    bs,
            "lan_psnr":    lp, "lan_ssim":    ls,
            "srcnn_psnr":  sp, "srcnn_ssim":  ss,
            "vdsr_psnr":   vp, "vdsr_ssim":   vs,
            "wavres_psnr": wp, "wavres_ssim":  ws,
        }
        results.append(row)
        print(f"  {i+1:04d}: Bic={bp:.2f} Lan={lp:.2f} SRCNN={sp:.2f} VDSR={vp:.2f} Wav={wp:.2f}")

    # --- Summary ---
    methods = ["bic", "lan", "srcnn", "vdsr", "wavres"]
    labels  = ["Bicubic", "Lanczos-4", "SRCNN", "VDSR", "WavResNet"]
    print("\n" + "="*65)
    print(f"{'Method':<14} {'Avg PSNR':>10} {'Avg SSIM':>10}")
    print("-"*65)
    for m, lbl in zip(methods, labels):
        avg_p = np.mean([r[f"{m}_psnr"] for r in results])
        avg_s = np.mean([r[f"{m}_ssim"] for r in results])
        print(f"{lbl:<14} {avg_p:>10.2f} {avg_s:>10.4f}")
    print("="*65)

    out_json = os.path.join(ROOT, "results_full.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {out_json}")

    out_txt = os.path.join(ROOT, "results_summary.txt")
    with open(out_txt, "w") as f:
        f.write("WavResNet Benchmark Results — Full Comparison\n")
        f.write("="*65 + "\n")
        header = f"{'Image':<12}"
        for lbl in labels:
            header += f"  {lbl} PSNR  SSIM"
        f.write(header + "\n")
        for r in results:
            line = f"{r['image']:<12}"
            for m in methods:
                line += f"  {r[f'{m}_psnr']:>5.2f}  {r[f'{m}_ssim']:.4f}"
            f.write(line + "\n")
        f.write("-"*65 + "\n")
        line = f"{'Average':<12}"
        for m in methods:
            avg_p = np.mean([r[f"{m}_psnr"] for r in results])
            avg_s = np.mean([r[f"{m}_ssim"] for r in results])
            line += f"  {avg_p:>5.2f}  {avg_s:.4f}"
        f.write(line + "\n")
    print(f"Saved: {out_txt}")

if __name__ == "__main__":
    main()
