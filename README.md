# Equivariant Sparse Autoencoders: Mechanistic Interpretability of Neural Networks on Symmetric Data

![](figures/overview.png)


## 📝 Abstract

  Machine learning (ML) models achieve remarkable performance but remain hard to interpret due to their scale and complexity. In particular, their activations entangle many concepts into fewer dimensions, a phenomenon known as superposition. Mechanistic interpretability methods such as \textit{sparse autoencoders} (SAEs) can disentangle these dense activations into sparse sums of interpretable \textit{features}, but SAEs suffer from unidentifiability: different explanations can fit the data equally well without necessarily being more interpretable or faithful to the underlying model.
  We show that this problem is exacerbated by data symmetries such as rotations that are prevalent in scientific domains. We extend the Linear Representation Hypothesis, the theory behind SAEs, to account for symmetries and show on synthetic as well as real-world scientific datasets and models that the resulting \textit{Equivariant SAEs} can (1) avoid the pitfalls of existing SAEs on symmetric data and (2) discover features more useful for downstream tasks despite worse reconstructions. Our results show that incorporating the correct priors in SAEs can significantly improve their usefulness while highlighting that reconstruction quality can be inversely correlated with feature usefulness under symmetries, cautioning against its use as a key measure of interpretability.

## ⚙️ Installation

1. Create and activate a virtual environment (Python 3.10–3.12 recommended):

```bash
python -m venv equivariant-sae
source equivariant-sae/bin/activate  # On Windows: equivariant-sae\Scripts\activate
```

2. Install the required packages:

```bash
pip install torch torchvision torchaudio numpy pandas matplotlib opencv-python scikit-learn xgboost scipy tqdm overcomplete galaxy_datasets
```

3. Unzip the Shapes probing datasets:

```bash
unzip probe_datasets.zip
unzip probe_datasets_224.zip
``` 

## 🔬 Reproducing Results

### Toy Model

See `01_toy_model.ipynb` for the toy model experiments.

---

### Shapes Dataset

#### Datasets

The image dataset to train SAEs on is created when the training script is run. The probe datasets for the 180 tasks are placed in the `probe_datasets` folder and are automatically loaded by the probing script.

#### Training SAEs

Set `--ae-architecture` to one of `cnn`, `mlp`, or `vit`.

Set `--sae-latent-dim` to 32 for narrow baselines and 128 for wide baselines.

**Vanilla SAE**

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
  --save-path ./models/shapes
```

**Equivariant SAE**

Set `--sae-loss-type` to one of `latent_inv`, `canonical`, or `output_inv`.

```bash
python 02_shapes_train.py \
  --ae-architecture mlp \
  --orbit-size 4 \
  --train-setup equivariant \
  --lambda-mse 0.0 \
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
  --save-path ./models/shapes
```

**Archetypal SAE**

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
  --save-path ./models/shapes
```

#### Probes

```bash
python 04_shapes_probes.py \
  --save-path models/shapes \
  --probe-trunc-lengths 8 \
  --ae-architecture cnn \
  --n-samples 10000 \
  --probe-sae-topks 4 8
```

Results are saved in `probe_results/results_<n>.csv`.

#### Analysis

See `analyze_results.ipynb` for probing performance visualizations.

---

### GalaxyMNIST

#### Training SAEs

Base model activations are already saved in the `data` folder.

**Vanilla SAE**

```bash
python 03_galaxy_train.py \
  --dataset galaxy-mnist \
  --orbit-size 4 \
  --train-setup normal \
  --sae-expansion 2 \
  --sae-loss-type mse \
  --sae-topk 16 \
  --ae-architecture zoobot \
  --sae-hidden-dim 128 \
  --hook 1 \
  --input-dim 160 \
  --batch-size 64 \
  --learning-rate 0.0005 \
  --epochs 400 \
  --sae-unit-decoder \
  --pre-encoder-bias \
  --sae-enc-activation relu \
  --seed 42 \
  --save-path ./models/galaxy
```

**Equivariant SAE**

```bash
python 03_galaxy_train.py \
  --dataset galaxy-mnist \
  --orbit-size 4 \
  --train-setup equivariant \
  --sae-expansion 2 \
  --sae-loss-type latent_inv \
  --sae-topk 8 \
  --ae-architecture zoobot \
  --sae-hidden-dim 128 \
  --hook 1 \
  --input-dim 160 \
  --batch-size 64 \
  --learning-rate 0.0005 \
  --epochs 400 \
  --sae-unit-decoder \
  --pre-encoder-bias \
  --sae-enc-activation relu \
  --seed 42 \
  --M-epochs 150 \
  --M-learning-rate 0.001 \
  --save-path ./models/galaxy
```

**Archetypal SAE**

```bash
python 03_galaxy_train_archetypal.py \
  --dataset galaxy-mnist \
  --orbit-size 4 \
  --train-setup archetypal \
  --sae-topk 16 \
  --ae-architecture zoobot \
  --sae-hidden-dim 128 \
  --sae-loss-type mse \
  --hook 1 \
  --input-dim 160 \
  --sae-expansion 2 \
  --n-arch-clusters 1024 \
  --batch-size 64 \
  --learning-rate 0.0005 \
  --epochs 100 \
  --sae-enc-type nonlinear \
  --seed 42 \
  --save-path ./models/galaxy
```

#### Probes

Run the following command to train XGBoost and logistic probes. Then the results can be loaded and analyzed in `analyze_results.ipynb`.

```bash
python 05_galaxy_probes.py --probe-trunc-length 8 16
```

---

### MLL23 (CytoSAE)

SAEs trained on DINOBloom ViT-S layer 11 embeddings of the MLL23 cytomorphology dataset.

#### Datasets

Pre-computed activations are stored in `data/mll23_activations/`. These contain train/test splits for both C4 and D4 symmetry groups.

#### Training SAEs

**Vanilla SAE**

```bash
python 06_cyto_train.py \
  --orbit-size 4 \
  --train-setup normal \
  --sae-expansion 2 \
  --sae-loss-type mse \
  --sae-topk 16 \
  --sae-hidden-dim 128 \
  --hook 11 \
  --input-dim 384 \
  --batch-size 64 \
  --learning-rate 0.0005 \
  --epochs 5 \
  --sae-unit-decoder \
  --pre-encoder-bias \
  --seed 42 \
  --sym-group C4 \
  --save-path ./models/cyto
```

**Equivariant SAE**

```bash
python 06_cyto_train.py \
  --orbit-size 4 \
  --train-setup equivariant \
  --sae-expansion 2 \
  --sae-loss-type latent_inv \
  --sae-topk 16 \
  --sae-hidden-dim 128 \
  --hook 11 \
  --input-dim 384 \
  --batch-size 64 \
  --learning-rate 0.0005 \
  --epochs 5 \
  --sae-unit-decoder \
  --pre-encoder-bias \
  --seed 42 \
  --sym-group C4 \
  --M-epochs 50 \
  --save-path ./models/cyto
```

For D4 symmetry, set `--sym-group D4` and `--orbit-size 8` (applies to all training commands above).

**Archetypal SAE**

```bash
python 06_cyto_train_archetypal.py \
  --orbit-size 4 \
  --train-setup archetypal \
  --sae-expansion 2 \
  --sae-topk 16 \
  --sae-hidden-dim 128 \
  --sae-enc-type nonlinear \
  --hook 11 \
  --input-dim 384 \
  --n-arch-clusters 256 \
  --batch-size 64 \
  --learning-rate 0.0005 \
  --epochs 100 \
  --seed 42 \
  --sym-group C4 \
  --save-path ./models/cyto
```

#### Probes

```bash
python 07_cyto_probes.py \
  --save-path ./models/cyto \
  --probe-trunc-lengths 8 16
```

Results are saved in `probe_results/CYTO_PROBES_<timestamp>.csv`.

---

### Group Crosscoder (Toy Model)

Toy model experiment studying how crosscoders learn group equivariance, comparing against standard SAEs.

```bash
python 08_group_crosscoder_toy.py
```

Results are saved in `probe_results/crosscoder_toy_results_divided.csv`.

---

### Analysis

See `analyze_results.ipynb` for all probing performance tables (Shapes, GalaxyMNIST, CytoSAE, Group Crosscoder).

---

### Symmetry Groups

All experiments support both C4 and D4 symmetry groups via the `--sym-group` flag (default: `C4`). For D4, set `--sym-group D4` and `--orbit-size 8`. Pre-computed D4 activations are provided in `data/` for both GalaxyMNIST and MLL23.

- **C4**: 4 elements (rotations). Learns one transform matrix M with M^4 = I.
- **D4**: 8 elements (4 rotations + 4 reflections). Learns two matrices: M (rotation) and Q (reflection), satisfying M^4 = I, Q^2 = I.

<!--
## Citation

```bibtex
@article{[citation_key],
  title={[Paper Title]},
  author={[Author Names]},
  journal={[Journal/Conference]},
  year={[Year]}
}
```

## License

[License information]
-->
