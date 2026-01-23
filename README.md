# LIDNeRF: Language-guided NeRF Editing with InstructDiffusion

This repository contains the implementation for editing Neural Radiance Fields (NeRF) using textual prompts. It integrates InstructDiffusion and Lang-SAM to allow for precise, language-guided editing of 3D NeRF scenes.

![Banner](generated_outputs/result1.jpg)

## 🌟 Features
- **Language-Guided Editing**: Edit 3D scenes using natural language prompts.
- **Cross-Platform**: optimized for both **NVIDIA GPUs (CUDA)** and **Apple Silicon (Mac M1/M2/M3)**.
- **Efficient**: Leverages Nerfacto for high-quality scene synthesis.

## 🤝 How to Fork & Contribute
1.  **Fork the Repo**: Click the "Fork" button at the top-right of this page to create your own copy.
2.  **Clone your Fork**:
    ```bash
    git clone https://github.com/YOUR_USERNAME/LIDNeRF.git
    cd LIDNeRF
    ```
3.  **Create a Branch**: `git checkout -b my-new-feature`
4.  **Commit & Push**: Submit a Pull Request!

## 🚀 Installation & Usage

### 🍎 Option A: For Mac Users (Apple Silicon)
The code has been patched to automatically detect `MPS` (Metal Performance Shaders) acceleration.

1.  **Install Dependencies**:
    ```bash
    pip3 install -r requirements.txt
    ```
2.  **Run**:
    ```bash
    python3 main.py --base configs/your_config.yaml --train True --name test_run
    ```
    *Note: Performance will be slower than dedicated NVIDIA GPUs, but fully functional.*

### 🪟 Option B: For Windows/Linux Users (NVIDIA GPU)
For maximum performance using CUDA.

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
2.  **Install DeepSpeed (Optional but Recommended)**:
    Required for faster training on NVIDIA cards.
    ```bash
    pip install deepspeed
    ```
3.  **Run**:
    The script will automatically detect your CUDA device.
    ```bash
    python main.py --base configs/your_config.yaml --train True --name test_run
    ```

## 📂 Project Structure
- `main.py`: **Smart Entry Point** (Auto-detects CUDA vs MPS).
- `edit_app.py`: Interactive editing application.
- `generated_outputs/`: Store for all generated results (clean workspace).
- `ldm/`: Core Latent Diffusion Models package.
- `configs/`: Configuration files.

## 🧹 Notes on Cleanup
This repository has been reorganized to keep the root directory clean. All intermediate outputs (images, masks) are now directed to `generated_outputs/`.
