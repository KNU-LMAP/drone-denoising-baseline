## Experimental Environment

### Software Environment

| Component | Version |
| :--- | :--- |
| Operating System | Linux |
| Python | 3.12.16 |
| PyTorch | 2.15.0 |
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| Pandas | 3.1.1 |
| PyYAML | 6.0.4 |
| tqdm | 4.70.1 |
| CodeCarbon | 3.3.3 |
| Triton | 3.9.0 |

### Installed GPU Libraries

| Component | Version |
| :--- | :--- |
| CUDA Toolkit | 13.2.2 |
| CUDA Runtime | 13.2.86 |
| CUDA Bindings | 13.5.0 |
| cuDNN | 9.26.0.51 |
| cuBLAS | 13.4.1.3 |
| cuFFT | 12.2.0.57 |
| cuSOLVER | 12.2.0.11 |
| cuSPARSE | 12.7.10.12 |
| NCCL | 2.30.7 |

## Data Set

[Data Download Link](https://drive.google.com/drive/folders/1_9Rq5qKDUB2FOz4S2wpKWKxN5uSB5t5Y?usp=drive_link)


## Installation

### 1. Create a Conda Environment

```bash
conda create -n drone python=3.12.16 -y
conda activate drone
```

### 2. Install Required Libraries

```bash
pip install torch==2.15.0
pip install numpy==2.5.5
pip install scipy==1.18.1
pip install pandas==3.1.1
pip install PyYAML==6.0.4
pip install tqdm==4.70.1
pip install codecarbon==3.3.3
```

## Model Information

| Component | Specification |
| :--- | :--- |
| Total Parameters | 6,328,673 |
| Trainable Parameters | 6,328,673 |
| Model Size (FP32 Parameters) | 24.1687 MiB |
| Input Signal Length | 1,024 samples |
| Sampling Rate | 250,000 Hz |

## Execution

```bash
python main.py
```

