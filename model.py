import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    """
    A standard Residual Block with 2 Convolutional layers, ReLU activations,
    Reflective Padding, and a local identity shortcut.
    """
    def __init__(self, channels=64):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, padding_mode='reflect', bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, padding_mode='reflect', bias=True)

    def forward(self, x):
        # Local identity shortcut
        residual = x 
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        return out + residual # Element-wise addition Facilitates gradient flow

class WavResNetCNN(nn.Module):
    """
    The core Residual CNN that processes ONLY the high-frequency sub-bands (LH, HL, HH).
    Expects an input of 9 channels (3 channels x 3 sub-bands).
    """
    def __init__(self, num_blocks=8, feature_depth=64):
        super(WavResNetCNN, self).__init__()
        
        # 1. Input layer: 9 channels (LH, HL, HH concatenated) -> 64 features
        self.input_conv = nn.Conv2d(9, feature_depth, kernel_size=3, padding=1, padding_mode='reflect')
        self.relu = nn.ReLU(inplace=True)
        
        # 2. 8 Residual Blocks
        modules = [ResidualBlock(channels=feature_depth) for _ in range(num_blocks)]
        self.res_blocks = nn.Sequential(*modules)
        
        # 3. Convolution right before global skip connection matching baseline architectures
        self.mid_conv = nn.Conv2d(feature_depth, feature_depth, kernel_size=3, padding=1, padding_mode='reflect')
        
        # 4. Output layer: 64 features -> 9 channels
        self.output_conv = nn.Conv2d(feature_depth, 9, kernel_size=3, padding=1, padding_mode='reflect')

    def forward(self, x):
        # x shape: (Batch, 9, H/2, W/2)
        out_init = self.relu(self.input_conv(x))
        
        # Pass through all 8 Residual Blocks
        out = self.res_blocks(out_init)
        out = self.mid_conv(out)
        
        # Global skip connection
        out = out + out_init 
        
        # Final projection to sub-band space
        final_hf_subbands = self.output_conv(out)
        return final_hf_subbands

# --- SANITY CHECK TEST ---
if __name__ == "__main__":
    # Create a dummy batch of 4 images representing concatenated LH, HL, HH sub-bands
    # If sub-band dimensions are 64x64, the input to this network is (Batch, 9, 64, 64)
    dummy_hf_input = torch.randn(4, 9, 64, 64)
    
    model = WavResNetCNN(num_blocks=8, feature_depth=64)
    dummy_hf_output = model(dummy_hf_input)
    
    print("--- WavResNet CNN Verification ---")
    print(f"Input Shape:  {dummy_hf_input.shape}")
    print(f"Output Shape: {dummy_hf_output.shape}")
    
    # Calculate parameter count to ensure it remains a lightweight model
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total Trainable Parameters: {total_params:,}")
    
    if dummy_hf_input.shape == dummy_hf_output.shape:
        print("✅ Success! The network topology perfectly preserves sub-band spatial structures.")