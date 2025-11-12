# Group Equivariance Meets Mechanistic Interpretability: Equivariant Sparse Autoencoders

- [Group Equivariance Meets Mechanistic Interpretability: Equivariant Sparse Autoencoders](#group-equivariance-meets-mechanistic-interpretability-equivariant-sparse-autoencoders)
  - [📝 Abstract](#-abstract)
  - [⚙️ Installation](#️-installation)
  - [📚 Tutorial](#-tutorial)
  - [🔬 Reproducing Results](#-reproducing-results)
    - [📊 Dataset](#-dataset)
    - [🚀 Train Models](#-train-models)
  - [🔍 Train and Evaluate Probes](#-train-and-evaluate-probes)
    - [📈 Analysis](#-analysis)

![](figures/overview.png)

🎉 NeurIPS 2025 **Mechanistic Interpretability** and **UniReps** Workshops

## 📝 Abstract

Sparse autoencoders (SAEs) have proven useful in disentangling the opaque activations of neural networks, primarily large language models, into sets of interpretable features. However, adapting them to domains beyond language, such as scientific data with group symmetries, introduces challenges that can hinder their effectiveness. We show that incorporating such group symmetries into the SAEs yields features more useful in downstream tasks. More specifically, we train autoencoders on synthetic images and find that a single matrix can explain how their activations transform as the images are rotated. Building on this, we develop *adaptively equivariant SAEs* that can adapt to the base model's level of equivariance. These adaptive SAEs discover features that lead to superior probing performance compared to regular SAEs, demonstrating the value of incorporating symmetries  in mechanistic interpretability tools.

## ⚙️ Installation

```bash
pip install torch torchvision torchaudio numpy pandas matplotlib opencv-python scikit-learn xgboost scipy tqdm
```

## 📚 Tutorial

Follow the `tutorial.ipynb` to get started with training equivariant SAEs!

## 🔬 Reproducing Results

### 📊 Dataset

The image dataset to train SAEs on is created when the `train_ae_sae.py` script is run. 

The probe datasets for the 180 tasks are placed in the `probe_datasets` folder and are automatically loaded by the `train_probes.py` script. 

### 🚀 Train Models 

`cd` into the `scripts` directory and run the following commands to train SAEs. 

Regular SAE:

```bash
python train_ae_sae.py \
  --orbit-size 4 \
  --train-setup normal \
  --lambda-sym 0.0 \
  --lambda-mse 1.0 \
  --sae-expansion 8 \
  --sae-activation topk \
  --sae-topk 8 \
  --ae-epochs 100 \
  --ae-latent-dim 256 \
  --ae-augment \
  --ae-architecture cnn \
  --lambda-l1 0.0 \
  --batch-size 64 \
  --learning-rate 1e-3 \
  --epochs 500 \
  --warmup-epochs 0 \
  --sae-enc-type linear \
  --save-path models/regular-sae \
  --seed 42
```

Wide regular SAE:

```bash
python train_ae_sae.py \
  --orbit-size 4 \
  --train-setup normal-wide \
  --lambda-sym 0.0 \
  --lambda-mse 1.0 \
  --sae-expansion 8 \
  --sae-activation topk \
  --sae-topk 8 \
  --ae-epochs 100 \
  --ae-latent-dim 256 \
  --ae-augment \
  --ae-architecture cnn \
  --lambda-l1 0.0 \
  --batch-size 64 \
  --learning-rate 1e-3 \
  --epochs 500 \
  --warmup-epochs 0 \
  --sae-enc-type linear \
  --save-path models/regular-wide-sae \
  --seed 42
```

Equivariant SAE:

```bash
python train_ae_sae.py \
  --orbit-size 4 \
  --train-setup equivariant \
  --lambda-sym 1.0 \
  --lambda-mse 0.0 \
  --sae-expansion 8 \
  --sae-activation topk \
  --sae-topk 8 \
  --ae-epochs 100 \
  --ae-latent-dim 256 \
  --ae-augment \
  --ae-architecture cnn \
  --lambda-l1 0.0 \
  --batch-size 64 \
  --learning-rate 1e-3 \
  --epochs 500 \
  --warmup-epochs 0 \
  --sae-enc-type nonlinear \
  --M-epochs 150 \
  --M-train-on-all-k \
  --save-path models/equivariant-sae \
  --seed 42
```

## 🔍 Train and Evaluate Probes

```bash
python train_probes.py \
    --save-path <save-path> \ # save path of the sae  
    --probe-trunc-lengths 8 \ # 8, 16, 32, ...
    --ae-architecture cnn \ # cnn, mlp
```

The results are then saved in `scripts/probe_results_<n>.csv` with increasing `n`.

### 📈 Analysis

The `analyze_results.ipynb` notebook can then be used to see the probing performance. 

<!-- ## 📖 Citation

```bibtex
@article{[citation_key],
  title={[Paper Title]},
  author={[Author Names]},
  journal={[Journal/Conference]},
  year={[Year]}
}
```

## ⚖️ License

[License information] -->
