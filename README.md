
# WavResNet: Asymmetric Wavelet-Domain Residual Network for SISR

This repository contains the complete implementation code for **WavResNet**, a lightweight Single Image Super-Resolution (SISR) framework that combines classical 2D Discrete Wavelet Transform (DWT) decomposition with deep residual convolutional learning. 

## 📁 Codebase Architecture & File Overview

The uploaded project files are organized into the core execution scripts and the supporting source modules:

### 🚀 Core Execution Scripts

* **`train.py`** The primary training engine for the model. It handles loading the training dataset, initializing the hyperparameter configurations (learning rate, batch size, optimization tracking), executing the backpropagation training loop, monitoring the mean squared error (MSE) loss convergence, and saving structural model checkpoints (`.pth` files).
* **`test.py`** The evaluation and benchmarking module. It loads the optimized, trained model weights, runs inference on specified evaluation image paths, and calculates quantitative performance metrics, including Peak Signal-to-Noise Ratio (PSNR), Structural Similarity Index (SSIM), and precise inference latency.
* **`main.py`** The main coordinator script of the project. It integrates the training and testing components, serving as the central execution point to run or configure different phases of the WavResNet pipeline.

### 🛠️ Supporting Source Modules

* **`wavelet_utils.py`** Contains the mathematical implementation for the wavelet processing layer. It executes the forward 2D Discrete Wavelet Transform (DWT) using the Haar basis to split images into their structural ($LL$) and directional high-frequency ($LH, HL, HH$) sub-bands, alongside the corresponding Inverse Discrete Wavelet Transform (IDWT) for lossless spatial domain reconstruction.
* **`model.py`** Defines the neural network architecture (`WavResNetCNN`). This file contains the structural layout of the 8-block deep residual convolutional core, specifying the channel expansions, localized skip-connections, element-wise additions, and the reflective padding configurations used to optimize high-frequency mapping.
* **`dataset.py`** The custom data management and patch-extraction engine. It handles loading image pairs, aligning spatial dimensions, performing bicubic upsampling, cropping training windows, and transforming raw images into asymmetric frequency tensors where the low-frequency structural components are pre-isolated.
