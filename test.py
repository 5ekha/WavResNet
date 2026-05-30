import os
import time
import glob
import cv2
import torch
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric

# Absolute imports from your src/ folder
from src.model import WavResNetCNN
from src.wavelet_utils import forward_dwt_2d, inverse_dwt_2d

def load_and_preprocess_image(img_path):
    """Loads an image, converts to RGB, and normalizes it to [0, 1] tensor."""
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, _ = img.shape
    
    # Ensure dimensions are divisible by 2 for seamless DWT decomposition
    if h % 2 != 0 or w % 2 != 0:
        img = img[:h - (h % 2), :w - (w % 2), :]
        
    tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    return tensor, img

def evaluate_pipeline():
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    SCALE = 2
    
    # Define benchmark directories
    TEST_HR_DIR = r"C:\Users\semih\Desktop\WavResNet\data\benchmarks\Set5\HR"
    TEST_LR_DIR = fr"C:\Users\semih\Desktop\WavResNet\data\benchmarks\Set5\LR_x{SCALE}"
    
    # Fallback to dummy data if Set5 isn't set up yet
    if not os.path.exists(TEST_HR_DIR) or len(os.listdir(TEST_HR_DIR)) == 0:
        print("⚠️ Set5 Benchmark data folder empty or missing. Evaluating on dummy folder instead.")
        TEST_HR_DIR = r"C:\Users\semih\Desktop\WavResNet\data\dummy\HR"
        TEST_LR_DIR = r"C:\Users\semih\Desktop\WavResNet\data\dummy\LR_x2"

    # Initialize model and load trained weights
    model = WavResNetCNN(num_blocks=8, feature_depth=64).to(DEVICE)
    weights_path = r"C:\Users\semih\Desktop\WavResNet\checkpoints\wavresnet_final.pth"
    
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
        print(f"✅ Successfully loaded trained model weights from: {weights_path}")
    else:
        print("⚠️ Trained weights file not found! Running model with random initialization.")

    model.eval()
    
    hr_paths = sorted(glob.glob(os.path.join(TEST_HR_DIR, "*.png")))
    lr_paths = sorted(glob.glob(os.path.join(TEST_LR_DIR, "*.png")))
    
    total_psnr = 0.0
    total_ssim = 0.0
    total_time = 0.0
    count = 0
    
    print("\n📊 Running Super-Resolution Benchmarks...")
    print(f"{'Image Name':<20} | {'PSNR (dB)':<10} | {'SSIM':<8} | {'Inference Time (ms)':<20}")
    print("-" * 68)

    for hr_path, lr_path in zip(hr_paths, lr_paths):
        # 1. Load image tensors
        hr_tensor, hr_orig = load_and_preprocess_image(hr_path)
        lr_tensor, _ = load_and_preprocess_image(lr_path)
        
        # 2. Match scale dimensions via bicubic upsampling
        _, h_hr, w_hr = hr_tensor.shape
        lr_upsampled_np = cv2.resize(lr_tensor.permute(1, 2, 0).numpy(), (w_hr, h_hr), interpolation=cv2.INTER_CUBIC)
        lr_upsampled_tensor = torch.from_numpy(lr_upsampled_np).permute(2, 0, 1).float()
        
        # 3. Apply Forward DWT
        LL_lr, LH_lr, HL_lr, HH_lr = forward_dwt_2d(lr_upsampled_tensor, wavelet='haar')
        
        # Prepare input batch shape (Batch=1, Channels=9, H, W)
        input_hf = torch.cat([LH_lr, HL_lr, HH_lr], dim=0).unsqueeze(0).to(DEVICE)
        
        # 4. Measure Inference Execution Time
        start_time = time.time()
        with torch.no_grad():
            predicted_hf = model(input_hf).squeeze(0).cpu()
        infer_time_ms = (time.time() - start_time) * 1000
        
        # 5. Reconstruct the image via IWT using predicted high frequencies
        LH_pred = predicted_hf[0:3, :, :]
        HL_pred = predicted_hf[3:6, :, :]
        HH_pred = predicted_hf[6:9, :, :]
        
        recon_tensor = inverse_dwt_2d(LL_lr, LH_pred, HL_pred, HH_pred, wavelet='haar')
        
        # Convert output back to standard uint8 NumPy image range [0, 255]
        recon_np = torch.clamp(recon_tensor, 0, 1).permute(1, 2, 0).numpy()
        recon_img = np.uint8(recon_np * 255)
        
        # Crop to match original image size exactly if any rounding adjustments were made
        recon_img = cv2.resize(recon_img, (hr_orig.shape[1], hr_orig.shape[0]))
        
        # 6. Compute Quantifiable Metrics
        img_name = os.path.basename(hr_path)
        psnr_val = psnr_metric(hr_orig, recon_img, data_range=255)
        ssim_val = ssim_metric(hr_orig, recon_img, channel_axis=2, data_range=255)
        
        print(f"{img_name:<20} | {psnr_val:<10.2f} | {ssim_val:<8.4f} | {infer_time_ms:<20.2f}")
        
        total_psnr += psnr_val
        total_ssim += ssim_val
        total_time += infer_time_ms
        count += 1

    if count > 0:
        print("-" * 68)
        print(f"{'AVERAGE':<20} | {total_psnr/count:<10.2f} | {total_ssim/count:<8.4f} | {total_time/count:<20.2f}")

if __name__ == "__main__":
    evaluate_pipeline()