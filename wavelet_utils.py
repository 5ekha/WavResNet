import cv2
import numpy as np
import torch
import pywt

def forward_dwt_2d(img_tensor, wavelet='haar'):
    """
    Decomposes a 3-channel image tensor into LL, LH, HL, HH sub-bands using PyWavelets.
    Expects input shape: (C, H, W)
    """
    img_np = img_tensor.numpy().transpose(1, 2, 0) # Convert to (H, W, C) for pywt
    
    ll_bands, lh_bands, hl_bands, hh_bands = [], [], [], []
    
    # Process each channel (R, G, B) individually
    for c in range(img_np.shape[2]):
        coeffs = pywt.dwt2(img_np[:, :, c], wavelet)
        LL, (LH, HL, HH) = coeffs
        
        ll_bands.append(LL)
        lh_bands.append(LH)
        hl_bands.append(HL)
        hh_bands.append(HH)
        
    # Stack back into tensors of shape (C, H/2, W/2)
    LL_out = torch.tensor(np.stack(ll_bands, axis=0), dtype=torch.float32)
    LH_out = torch.tensor(np.stack(lh_bands, axis=0), dtype=torch.float32)
    HL_out = torch.tensor(np.stack(hl_bands, axis=0), dtype=torch.float32)
    HH_out = torch.tensor(np.stack(hh_bands, axis=0), dtype=torch.float32)
    
    return LL_out, LH_out, HL_out, HH_out

def inverse_dwt_2d(LL, LH, HL, HH, wavelet='haar'):
    """
    Reconstructs the 3-channel image from LL, LH, HL, HH sub-bands.
    Expects tensors of shape (C, H/2, W/2)
    """
    LL_np = LL.numpy()
    LH_np = LH.numpy()
    HL_np = HL.numpy()
    HH_np = HH.numpy()
    
    reconstructed_channels = []
    for c in range(LL_np.shape[0]):
        coeffs = LL_np[c], (LH_np[c], HL_np[c], HH_np[c])
        recon_channel = pywt.idwt2(coeffs, wavelet)
        reconstructed_channels.append(recon_channel)
        
    recon_img = np.stack(reconstructed_channels, axis=0)
    return torch.tensor(recon_img, dtype=torch.float32)

# --- QUICK VERIFICATION TEST ---
if __name__ == "__main__":
    # 1. Create a dummy image tensor (3 channels, 128x128 pixels)
    original_tensor = torch.randint(0, 256, (3, 128, 128)).float()
    
    # 2. Decompose via DWT
    LL, LH, HL, HH = forward_dwt_2d(original_tensor, 'haar')
    print(f"Original Shape: {original_tensor.shape}")
    print(f"Sub-band Shape: {LL.shape} (Expected half height/width)")
    
    # 3. Reconstruct via IWT
    reconstructed_tensor = inverse_dwt_2d(LL, LH, HL, HH, 'haar')
    
    # 4. Check absolute difference (Should be practically 0)
    max_diff = torch.max(torch.abs(original_tensor - reconstructed_tensor)).item()
    print(f"Max reconstruction error: {max_diff:.6f}")
    if max_diff < 1e-4:
        print("✅ Success! The DWT/IWT mathematical pipeline is completely lossless.")
    else:
        print("❌ Error: Reconstruction mismatch detected.")