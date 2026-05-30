import os
import glob
import cv2
import torch
from torch.utils.data import Dataset
import numpy as np

# Absolute import matching project root folder execution
from src.wavelet_utils import forward_dwt_2d

class DIV2KWaveletDataset(Dataset):
    """
    Custom Dataset to load DIV2K HR and LR pairs, extract patches,
    upsample the LR patch to match the target scale, and transform both into Wavelet sub-bands.
    """
    def __init__(self, hr_dir, lr_dir, patch_size=128, scale=2):
        super(DIV2KWaveletDataset, self).__init__()
        self.patch_size = patch_size
        self.scale = scale
        
        self.hr_images = sorted(glob.glob(os.path.join(hr_dir, "*.png")))
        self.lr_images = sorted(glob.glob(os.path.join(lr_dir, "*.png")))

    def __len__(self):
        return len(self.hr_images)

    def __getitem__(self, idx):
        # 1. Load HR and LR images
        hr_img = cv2.imread(self.hr_images[idx])
        hr_img = cv2.cvtColor(hr_img, cv2.COLOR_BGR2RGB)
        
        lr_img = cv2.imread(self.lr_images[idx])
        lr_img = cv2.cvtColor(lr_img, cv2.COLOR_BGR2RGB)
        
        # 2. Random Crop coordinates on LR image
        h_lr, w_lr, _ = lr_img.shape
        lr_patch_size = self.patch_size // self.scale
        
        x_lr = np.random.randint(0, max(1, w_lr - lr_patch_size))
        y_lr = np.random.randint(0, max(1, h_lr - lr_patch_size))
        
        x_hr = x_lr * self.scale
        y_hr = y_lr * self.scale
        
        lr_patch = lr_img[y_lr:y_lr+lr_patch_size, x_lr:x_lr+lr_patch_size, :]
        hr_patch = hr_img[y_hr:y_hr+self.patch_size, x_hr:x_hr+self.patch_size, :]
        
        # 3. CRITICAL FIX: Upsample the LR patch using Bicubic Interpolation to match HR scale
        lr_upsampled_patch = cv2.resize(lr_patch, (self.patch_size, self.patch_size), interpolation=cv2.INTER_CUBIC)
        
        # 4. Convert to Tensors and Normalize to [0, 1]
        lr_tensor = torch.from_numpy(lr_upsampled_patch).permute(2, 0, 1).float() / 255.0
        hr_tensor = torch.from_numpy(hr_patch).permute(2, 0, 1).float() / 255.0
        
        # 5. Apply 2D DWT to both (They will now yield identical dimensions!)
        LL_lr, LH_lr, HL_lr, HH_lr = forward_dwt_2d(lr_tensor, wavelet='haar')
        LL_hr, LH_hr, HL_hr, HH_hr = forward_dwt_2d(hr_tensor, wavelet='haar')
        
        # 6. Concatenate High-Frequency Sub-bands (9 channels each)
        input_hf = torch.cat([LH_lr, HL_lr, HH_lr], dim=0) 
        target_hf = torch.cat([LH_hr, HL_hr, HH_hr], dim=0) 
        
        return input_hf, target_hf, LL_lr, LL_hr

# --- DATA PIPELINE SANITY CHECK ---
if __name__ == "__main__":
    os.makedirs("data/dummy/HR", exist_ok=True)
    os.makedirs("data/dummy/LR_x2", exist_ok=True)
    
    dummy_img = np.uint8(np.random.rand(256, 256, 3) * 255)
    cv2.imwrite("data/dummy/HR/0001.png", dummy_img)
    cv2.imwrite("data/dummy/LR_x2/0001x2.png", cv2.resize(dummy_img, (128, 128)))
    
    dataset = DIV2KWaveletDataset(hr_dir="data/dummy/HR", lr_dir="data/dummy/LR_x2", patch_size=128, scale=2)
    input_hf, target_hf, LL_lr, LL_hr = dataset[0]
    
    print("--- Corrected Data Pipeline Verification ---")
    print(f"Network Input HF Shape:  {input_hf.shape}")   # Expected: torch.Size([9, 64, 64])
    print(f"Network Target HF Shape: {target_hf.shape}") # Expected: torch.Size([9, 64, 64])
    print(f"Anchor Low-Freq LL Shape: {LL_lr.shape}")     # Expected: torch.Size([3, 64, 64])
    
    if input_hf.shape == target_hf.shape:
        print("✅ Success! Spatial dimensions match perfectly for training.")