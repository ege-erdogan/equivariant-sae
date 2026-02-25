# Equivariant Sparse Autoencoders: Mechanistic Interpretability of Neural Networks on Symmetric Data

- [Equivariant Sparse Autoencoders: Mechanistic Interpretability of Neural Networks on Symmetric Data](#equivariant-sparse-autoencoders-mechanistic-interpretability-of-neural-networks-on-symmetric-data)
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

Machine learning (ML) models achieve remarkable performance but remain hard to interpret due to their scale and complexity.
This is an important obstacle in trusting such models and potentially deriving novel insights on phenomena ML models operate on.
Mechanistic interpretability methods such as *sparse autoencoders* (SAEs) can identify interpretable components inside ML models, but suffer from unidentifiability: different explanations can fit equally well without necessarily being faithful to the underlying model.
We show that aligning explanations with data symmetries is a promising solution.
We extend the Linear Representation Hypothesis, the theory behind SAEs, to account for symmetries. This motivates our design of *Equivariant SAEs* with symmetry-aware priors that can (1) avoid the pitfalls of existing SAEs on symmetric data and (2) discover features more useful for downstream tasks across different architectures.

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

Set the ae-architecture to one of `cnn`, `mlp`, or `vit`. 

`sae-latent-dim` is 32 for narrow baselines and 128 for the wide baselines.

#### Vanilla SAEs

```bash
python 02_shapes_train.py \
  --ae-architecture mlp \
  --orbit-size 4 \
  --train-setup normal \
  --lambda-sym 0.0 \
  --sae-loss-type NA \
  --sae-activation topk \
  --sae-topk 8 \
  --ae-epochs 100 \
  --ae-augment \
  --sae-hidden-dim 128 \
  --ae-latent-dim 256 \
  --sae-latent-dim 32 \
  --batch-size 128 \
  --learning-rate 0.0005 \
  --epochs 500 \
  --sae-enc-type nonlinear \
  --sae-unit-decoder \
  --pre-encoder-bias \
  --sae-enc-activation relu \
  --seed 42 \
  --n-samples 10000 \
  --save-path ./models
```

#### Equivariant SAEs

Set the loss type to one of `latent_inv`, `canonical`, or `output_inv`. 

```bash
python 02_shapes_train.py \
  --ae-architecture mlp \
  --orbit-size 4 \
  --train-setup equivariant \
  --lambda-mse 0.0 \
  --sym-loss-type output \
  --sae-loss-type latent_inv \
  --sae-activation topk \
  --sae-topk 4 \
  --ae-epochs 100 \
  --ae-augment \
  --sae-hidden-dim 128 \
  --ae-latent-dim 256 \
  --sae-latent-dim 32 \
  --batch-size 128 \
  --learning-rate 0.0005 \
  --epochs 500 \
  --sae-enc-type nonlinear \
  --sae-unit-decoder \
  --pre-encoder-bias \
  --sae-enc-activation relu \
  --seed 42 \
  --n-samples 10000 \
  --M-epochs 150 \
  --M-train-on-all-k \
  --save-path ./models 
```

#### Archetypal SAEs

```bash
python 02_shapes_train_archetypal.py \
  --ae-architecture mlp \
  --orbit-size 4 \
  --train-setup archetypal \
  --sae-loss-type NA \
  --sae-activation topk \
  --sae-topk 8 \
  --ae-epochs 100 \
  --ae-augment \
  --sae-hidden-dim 128 \
  --ae-latent-dim 256 \
  --sae-latent-dim 32 \
  --n-arch-clusters 2048 \
  --batch-size 128 \
  --learning-rate 0.0005 \
  --epochs 125 \
  --sae-enc-type nonlinear \
  --seed 42 \
  --n-samples 10000 \
  --save-path ./models
```

## 🔍 Train and Evaluate Probes

```bash
python 04_shapes_probes.py \
    --save-path <save-path> \ # save path of the sae  
    --probe-trunc-lengths 8 \ # 4, 8
    --ae-architecture cnn \ # cnn, mlp, vit
    --n-samples 5_000 \
    --probe-sae-topks 4 \ 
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
