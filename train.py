import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Absolute imports based on root directory workspace execution
from src.dataset import DIV2KWaveletDataset
from src.model import WavResNetCNN
from src.wavelet_utils import inverse_dwt_2d

def train_model():
    # --- 1. Hyperparameters (From your proposal) ---
    BATCH_SIZE = 16
    LEARNING_RATE = 1e-4  
    EPOCHS = 20           
    PATCH_SIZE = 128
    SCALE = 2             
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"📡 Using execution device: {DEVICE}")

    # --- 2. Paths Configuration (Using Absolute Windows Paths) ---
    HR_DIR = r"C:\Users\semih\Desktop\WavResNet\data\DIV2K\train_HR"
    LR_DIR = r"C:\Users\semih\Desktop\WavResNet\data\DIV2K\train_LR_x2"
    
    # Check if the directories exist and actually contain images
    if not os.path.exists(HR_DIR) or len(os.listdir(HR_DIR)) == 0:
        print("⚠️ DIV2K dataset not found in standard path. Falling back to dummy dataset.")
        HR_DIR = r"C:\Users\semih\Desktop\WavResNet\data\dummy\HR"
        LR_DIR = r"C:\Users\semih\Desktop\WavResNet\data\dummy\LR_x2"
        BATCH_SIZE = 1 # Force batch size to 1 so the dummy image passes cleanly
    else:
        print(f"✅ Successfully located DIV2K Dataset! Found {len(os.listdir(HR_DIR))} training images.")

    # --- 3. Data Loaders ---
    train_dataset = DIV2KWaveletDataset(hr_dir=HR_DIR, lr_dir=LR_DIR, patch_size=PATCH_SIZE, scale=SCALE)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)

    # --- 4. Model, Loss, and Optimizer Initialization ---
    model = WavResNetCNN(num_blocks=8, feature_depth=64).to(DEVICE)
    criterion = nn.MSELoss() 
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("🏋️ Starting WavResNet Training Pipeline...")
    os.makedirs("checkpoints", exist_ok=True)

    # --- 5. Core Training Loop ---
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        predicted_hf = None 
        
        for batch_idx, (input_hf, target_hf, LL_lr, _) in enumerate(train_loader):
            input_hf = input_hf.to(DEVICE)
            target_hf = target_hf.to(DEVICE)
            
            optimizer.zero_grad()
            
            # Forward pass through WavResNet CNN
            predicted_hf = model(input_hf)
            
            # Loss calculation matching asymmetric framework
            loss = criterion(predicted_hf, target_hf)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * input_hf.size(0)
            
        epoch_loss = running_loss / len(train_dataset)
        print(f"Epoch [{epoch}/{EPOCHS}] ─── Loss: {epoch_loss:.6f}")
        
        # Periodic model saves and IWT checks
        if epoch % 5 == 0 and predicted_hf is not None:
            checkpoint_path = f"checkpoints/wavresnet_epoch_{epoch}.pth"
            torch.save(model.state_dict(), checkpoint_path)
            print(f"💾 Checkpoint saved: {checkpoint_path}")
            
            # --- Quick End-to-End Reconstruction Test ---
            with torch.no_grad():
                model.eval()
                pred_hf_cpu = predicted_hf[0].cpu()
                LH_p = pred_hf_cpu[0:3, :, :]
                HL_p = pred_hf_cpu[3:6, :, :]
                HH_p = pred_hf_cpu[6:9, :, :]
                
                LL_p = LL_lr[0].cpu()
                
                # Reconstruct image patch using IWT
                recon_patch = inverse_dwt_2d(LL_p, LH_p, HL_p, HH_p, wavelet='haar')
                print(f"🛡️ Validation Reconstruction Test Output Shape: {recon_patch.shape}")

    torch.save(model.state_dict(), "checkpoints/wavresnet_final.pth")
    print("🏆 Training successfully finished! Final model saved as checkpoints/wavresnet_final.pth")

if __name__ == "__main__":
    train_model()