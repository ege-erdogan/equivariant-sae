import warnings
from typing import List, Optional, Dict
from overcomplete.sae import RATopKSAE
from sae import SAE
import numpy as np
from tqdm import trange

import os
from torch.linalg import matrix_power
import torch.nn.functional as F
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from typing import Optional
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
import warnings


def train_galaxy_probes(
    train_inputs,
    train_targets,
    test_inputs,
    test_targets,
    probe_method,
    topk=-1,
):
    """
    Train probes on galaxy data (activations or SAE latents).

    Args:
        train_inputs: numpy array of shape (N, S, D) or (N, D) for training
        train_targets: numpy array of shape (N,) with training class labels
        test_inputs: numpy array of shape (M, S, D) or (M, D) for testing
        test_targets: numpy array of shape (M,) with test class labels
        probe_method: str, one of "logistic" or "xgboost"
        topk: number of top dimensions to keep based on centroid variance (-1 for all)

    Returns:
        dict with train/test accuracy and f1 scores
    """
    warnings.filterwarnings("ignore")

    # Average over spatial dimension if 3D input
    if train_inputs.ndim == 3:
        train_inputs_avg = train_inputs.mean(axis=1)
    else:
        train_inputs_avg = train_inputs

    if test_inputs.ndim == 3:
        test_inputs_avg = test_inputs.mean(axis=1)
    else:
        test_inputs_avg = test_inputs

    # Replace any inf/nan values
    train_inputs_avg = np.nan_to_num(train_inputs_avg, nan=0.0, posinf=0.0, neginf=0.0)
    test_inputs_avg = np.nan_to_num(test_inputs_avg, nan=0.0, posinf=0.0, neginf=0.0)

    # Select topk dimensions with highest variance across class centroids (computed on train)
    if topk != -1:
        unique_classes = np.unique(train_targets)
        # Compute centroid for each class on training data
        centroids = np.array(
            [train_inputs_avg[train_targets == c].mean(axis=0) for c in unique_classes]
        )
        # Compute variance across centroids for each dimension
        centroid_variances = np.var(centroids, axis=0)
        # Get indices of topk dimensions with highest variance
        topk_indices = np.argsort(centroid_variances)[-topk:]
        train_inputs_avg = train_inputs_avg[:, topk_indices]
        test_inputs_avg = test_inputs_avg[:, topk_indices]

    # Standardize features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_inputs_avg)
    X_test = scaler.transform(test_inputs_avg)
    # X_train = train_inputs_avg
    # X_test = test_inputs_avg
    y_train = train_targets
    y_test = test_targets

    # Train probe based on method
    if probe_method == "logistic":
        from sklearn.linear_model import LogisticRegression

        probe = LogisticRegression(max_iter=1000, random_state=42)
    elif probe_method == "xgboost":
        from xgboost import XGBClassifier

        probe = XGBClassifier(
            n_estimators=100, max_depth=3, random_state=42, verbosity=0
        )
    else:
        raise ValueError(
            f"Unknown probe_method: {probe_method}. Use 'logistic' or 'xgboost'."
        )

    probe.fit(X_train, y_train)

    # Get predictions
    train_pred = probe.predict(X_train)
    test_pred = probe.predict(X_test)

    # Compute metrics
    results = {
        "train_accuracy": accuracy_score(y_train, train_pred),
        "test_accuracy": accuracy_score(y_test, test_pred),
        "train_f1": f1_score(y_train, train_pred, average="weighted"),
        "test_f1": f1_score(y_test, test_pred, average="weighted"),
    }

    return results


class BaseProbe:
    """Base class for all probes"""

    def __init__(self):
        self.is_fitted = False

    def fit(self, X: torch.Tensor, y: torch.Tensor) -> None:
        """Fit the probe to the data"""
        raise NotImplementedError

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        """Make predictions on new data"""
        raise NotImplementedError

    def predict_proba(self, X: torch.Tensor) -> torch.Tensor:
        """Return prediction probabilities"""
        raise NotImplementedError

    def score(self, X: torch.Tensor, y: torch.Tensor) -> float:
        """Return accuracy score"""
        predictions = self.predict(X)
        return accuracy_score(y.cpu().numpy(), predictions.cpu().numpy())


class LogisticRegressionProbe(BaseProbe):
    """Logistic regression with L1 or L2 regularization using sklearn (much faster)"""

    def __init__(
        self,
        reg_type: str = "l2",
        reg_strength: float = 1e-4,
        learning_rate: float = 1e-3,  # Not used with sklearn but kept for compatibility
        max_epochs: int = 1000,
        tol: float = 1e-6,
        device: str = "cpu",  # Not used with sklearn but kept for compatibility
    ):
        super().__init__()
        penalty = "l2" if reg_type == "l2" else "l1"
        solver = "lbfgs" if reg_type == "l2" else "saga"  # saga supports l1

        self.model = SklearnLogisticRegression(
            penalty=penalty,
            C=1.0 / reg_strength,  # sklearn uses inverse regularization
            solver=solver,
            max_iter=max_epochs,
            tol=tol,
            n_jobs=-1,  # Use all CPU cores
        )
        self.n_classes = None

    def fit(self, X: torch.Tensor, y: torch.Tensor) -> None:
        X_np = X.cpu().numpy()
        y_np = y.cpu().numpy()

        self.model.fit(X_np, y_np)
        self.n_classes = len(np.unique(y_np))
        self.is_fitted = True

    def predict_proba(self, X: torch.Tensor) -> torch.Tensor:
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")

        X_np = X.cpu().numpy()
        probs = self.model.predict_proba(X_np)
        return torch.tensor(probs, dtype=torch.float32)

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")

        X_np = X.cpu().numpy()
        predictions = self.model.predict(X_np)
        return torch.tensor(predictions, dtype=torch.long)


class PCALogisticProbe(BaseProbe):
    """PCA dimensionality reduction followed by logistic regression"""

    def __init__(
        self,
        n_components: int = 50,
        learning_rate: float = 1e-3,
        max_epochs: int = 1000,
        device: str = "cpu",
    ):
        super().__init__()
        self.n_components = n_components
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.device = device
        self.pca = None
        self.scaler = StandardScaler()
        self.logistic = None

    def fit(self, X: torch.Tensor, y: torch.Tensor) -> None:
        # Fit PCA on CPU with numpy
        X_np = X.cpu().numpy()

        # Validate n_components
        n_samples, n_features = X_np.shape
        actual_n_components = min(self.n_components, n_samples - 1, n_features)

        # Standardize data and fit PCA
        X_scaled = self.scaler.fit_transform(X_np)
        self.pca = PCA(n_components=actual_n_components)
        X_pca = self.pca.fit_transform(X_scaled)
        X_pca = torch.tensor(X_pca, dtype=torch.float32)

        # Fit logistic regression on transformed data
        self.logistic = LogisticRegressionProbe(
            reg_type="l2",
            reg_strength=1e-6,  # Small regularization for numerical stability
            learning_rate=self.learning_rate,
            max_epochs=self.max_epochs,
            device=self.device,
        )
        self.logistic.fit(X_pca, y)
        self.is_fitted = True

    def _transform(self, X: torch.Tensor) -> torch.Tensor:
        X_np = X.cpu().numpy()
        X_scaled = self.scaler.transform(X_np)
        X_pca = self.pca.transform(X_scaled)
        return torch.tensor(X_pca, dtype=torch.float32)

    def predict_proba(self, X: torch.Tensor) -> torch.Tensor:
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        X_pca = self._transform(X)
        return self.logistic.predict_proba(X_pca)

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        X_pca = self._transform(X)
        return self.logistic.predict(X_pca)


class KNNProbe(BaseProbe):
    """K-Nearest Neighbors classifier"""

    def __init__(self, n_neighbors: int = 16, metric: str = "euclidean"):
        super().__init__()
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.model = KNeighborsClassifier(
            n_neighbors=n_neighbors,
            metric=metric,
            n_jobs=-1,  # Use all CPU cores
            algorithm="auto",  # Let sklearn choose best algorithm
        )

    def fit(self, X: torch.Tensor, y: torch.Tensor) -> None:
        X_np = X.cpu().numpy()
        y_np = y.cpu().numpy()
        self.model.fit(X_np, y_np)
        self.is_fitted = True

    def predict_proba(self, X: torch.Tensor) -> torch.Tensor:
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        X_np = X.cpu().numpy()
        probs = self.model.predict_proba(X_np)
        return torch.tensor(probs, dtype=torch.float32)

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        X_np = X.cpu().numpy()
        predictions = self.model.predict(X_np)
        return torch.tensor(predictions, dtype=torch.long)


class XGBoostProbe(BaseProbe):
    """XGBoost classifier"""

    def __init__(
        self,
        n_estimators: int = 30,  # Reduced from 100 for speed (probing doesn't need many trees)
        max_depth: int = 4,  # Reduced from 6 for speed
        learning_rate: float = 0.3,
        subsample: float = 1.0,
        colsample_bytree: float = 1.0,
        reg_alpha: float = 0.0,
        reg_lambda: float = 1.0,
        min_child_weight: int = 1,
        random_state: int = 42,
    ):
        super().__init__()
        self.model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            min_child_weight=min_child_weight,
            random_state=random_state,
            verbosity=0,
            n_jobs=12,  # TOOD Use all CPU cores, set to -1 later
            tree_method="hist",  # Faster histogram-based algorithm
        )

    def fit(self, X: torch.Tensor, y: torch.Tensor) -> None:
        X_np = X.cpu().numpy()
        y_np = y.cpu().numpy()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model.fit(X_np, y_np)

        self.is_fitted = True

    def predict_proba(self, X: torch.Tensor) -> torch.Tensor:
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        X_np = X.cpu().numpy()
        probs = self.model.predict_proba(X_np)
        return torch.tensor(probs, dtype=torch.float32)

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        X_np = X.cpu().numpy()
        predictions = self.model.predict(X_np)
        return torch.tensor(predictions, dtype=torch.long)

    def __del__(self):
        """Cleanup XGBoost model to prevent memory leaks"""
        if hasattr(self, "model"):
            del self.model


class MLPProbe(BaseProbe):
    """Multi-layer perceptron classifier"""

    def __init__(
        self,
        depth: int = 2,
        hidden_width: int = 128,
        weight_decay: float = 1e-4,
        learning_rate: float = 1e-3,
        max_epochs: int = 250,
        batch_size: int = 256,
        dropout: float = 0.1,
        device: str = "cpu",
    ):
        super().__init__()
        self.depth = depth
        self.hidden_width = hidden_width
        self.weight_decay = weight_decay
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.dropout = dropout
        self.device = device
        self.model = None

    def _build_model(self, input_dim: int, n_classes: int) -> nn.Module:
        layers = []

        # Input layer
        layers.append(nn.Linear(input_dim, self.hidden_width))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(self.dropout))

        # Hidden layers
        for _ in range(self.depth - 1):
            layers.append(nn.Linear(self.hidden_width, self.hidden_width))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(self.dropout))

        # Output layer
        if n_classes == 2:
            layers.append(nn.Linear(self.hidden_width, 1))
        else:
            layers.append(nn.Linear(self.hidden_width, n_classes))

        return nn.Sequential(*layers)

    def fit(self, X: torch.Tensor, y: torch.Tensor) -> None:
        X = X.to(self.device)
        y = y.to(self.device)

        n_samples, n_features = X.shape
        n_classes = len(torch.unique(y))

        self.model = self._build_model(n_features, n_classes).to(self.device)

        if n_classes == 2:
            criterion = nn.BCEWithLogitsLoss()
            y = y.float()
        else:
            criterion = nn.CrossEntropyLoss()
            y = y.long()

        optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        # Training loop with batching
        dataset = torch.utils.data.TensorDataset(X, y)
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True
        )

        # Early stopping variables
        patience = 15
        best_loss = float("inf")
        patience_counter = 0

        self.model.train()
        for epoch in range(self.max_epochs):
            epoch_loss = 0
            for batch_X, batch_y in dataloader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)

                if n_classes == 2:
                    outputs = outputs.squeeze()

                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            # Early stopping check
            if epoch_loss < best_loss:
                best_loss = epoch_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break  # Stop training early

        self.n_classes = n_classes
        self.is_fitted = True

    def predict_proba(self, X: torch.Tensor) -> torch.Tensor:
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")

        X = X.to(self.device)
        self.model.eval()

        with torch.no_grad():
            outputs = self.model(X)
            if self.n_classes == 2:
                probs = torch.sigmoid(outputs.squeeze())
                return torch.stack([1 - probs, probs], dim=1)
            else:
                return torch.softmax(outputs, dim=1)

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        probs = self.predict_proba(X)
        return torch.argmax(probs, dim=1)


# Utility function for easy probe creation
def create_probe(probe_type: str, **kwargs) -> BaseProbe:
    """Factory function to create probes"""
    probe_classes = {
        "logistic": LogisticRegressionProbe,
        "pca_logistic": PCALogisticProbe,
        "knn": KNNProbe,
        "xgboost": XGBoostProbe,
        "mlp": MLPProbe,
    }

    if probe_type not in probe_classes:
        raise ValueError(
            f"Unknown probe type: {probe_type}. Available: {list(probe_classes.keys())}"
        )

    return probe_classes[probe_type](**kwargs)


def get_pos_neg_latent_diffs(sae_latents, labels, k=8):
    pos_acts = sae_latents[labels].mean(dim=0)
    neg_acts = sae_latents[~labels].mean(dim=0)
    abs_diffs = torch.abs(pos_acts - neg_acts)
    top_k_indices = torch.topk(abs_diffs, k).indices
    return top_k_indices


def get_truncated_latents(sae_latents, labels, k=8):
    top_k_indices = get_pos_neg_latent_diffs(sae_latents, labels, k)
    return sae_latents[:, top_k_indices]


def get_truncated_recons(
    sae, sae_latents, labels, orders, k=8, M: Optional[torch.Tensor] = None
):
    top_k_indices = get_pos_neg_latent_diffs(sae_latents, labels, k)
    if isinstance(sae, SAE):
        dict_vectors = sae.decoder.decoder.weight.data.T
    else:  # archetypal sae
        dict_vectors = sae.dictionary.get_dictionary()

    truncated_latents = torch.zeros_like(sae_latents)
    truncated_latents[:, top_k_indices] = sae_latents[:, top_k_indices]

    bias = sae.decoder.decoder.bias if isinstance(sae, SAE) else 0

    truncated_recons = truncated_latents @ dict_vectors + bias

    # Apply different rotation to each sample based on its order
    if M is not None:
        # Vectorized version: avoid per-sample loop
        Mks = torch.stack([matrix_power(M, i) for i in range(4)])  # [4, d, d]
        # Index into Mks using orders to get per-sample rotation matrices
        rotation_matrices = Mks[orders]  # [n, d, d]
        # Batch matrix multiply: (n, d) @ (n, d, d) -> (n, d)
        truncated_recons = torch.bmm(
            truncated_recons.unsqueeze(1), rotation_matrices  # [n, 1, d]  # [n, d, d]
        ).squeeze(
            1
        )  # [n, d]

    return truncated_recons


def eval_probe(y_test, y_test_pred):
    accuracy = accuracy_score(y_test, y_test_pred)
    f1 = f1_score(y_test, y_test_pred)

    # For imbalanced datasets - these are especially important
    balanced_acc = balanced_accuracy_score(y_test, y_test_pred)
    roc_auc = roc_auc_score(y_test, y_test_pred)
    pr_auc = average_precision_score(y_test, y_test_pred)  # Precision-Recall AUC

    # Summary dictionary
    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_acc,  # Better for imbalanced data
        "f1_score": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,  # Better than ROC-AUC for imbalanced data
    }


def run_probes(
    inputs,
    labels,
    seed=42,
    probe_list=["logistic", "knn", "xgboost", "mlp"],
    n_jobs=1,  # Set to -1 for all cores, or >1 for parallel
):
    # Split data once outside the loop, retry until both classes present in train and test
    X_np = inputs.detach().cpu().numpy()
    y_np = labels.detach().cpu().numpy()

    max_attempts = 100
    for attempt in range(max_attempts):
        X_train, X_test, y_train, y_test = train_test_split(
            X_np,
            y_np,
            test_size=0.2,
            random_state=seed + attempt,
        )

        # Check if both classes are present in both train and test
        if len(np.unique(y_train)) >= 2 and len(np.unique(y_test)) >= 2:
            break
    else:
        # If we exhausted attempts, raise an error
        raise ValueError(
            f"Could not find train/test split with both classes after {max_attempts} attempts. "
            f"Train classes: {np.unique(y_train)}, Test classes: {np.unique(y_test)}"
        )

    def train_single_probe(probe_str):
        """Train a single probe and return results"""
        probe = create_probe(probe_str)
        probe.fit(torch.tensor(X_train), torch.tensor(y_train))
        y_test_pred = probe.predict(torch.tensor(X_test))

        evals = eval_probe(y_test, y_test_pred)
        return [probe_str] + list(evals.values())

    # Parallel or sequential execution
    if n_jobs == 1:
        # Sequential (original behavior)
        results = [train_single_probe(probe_str) for probe_str in probe_list]
    else:
        # Parallel execution
        from concurrent.futures import ProcessPoolExecutor

        max_workers = None if n_jobs == -1 else n_jobs
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(train_single_probe, probe_list))

    cols = [
        "probe_inputs",
        "accuracy",
        "balanced_accuracy",
        "f1_score",
        "roc_auc",
        "pr_auc",
    ]
    return pd.DataFrame(results, columns=cols)


@torch.no_grad()
def prepare_shapes_probes_datasets(
    sae,
    ae,
    images,
    labels,
    orders,
    hook: str,
    K: int,
    M: torch.Tensor,
    ae_acts: Optional[torch.Tensor] = None,
    subset_size: int = 2_500,
    chunk_size: int = 500,  # kept for backwards compatibility but not used
):
    indices = np.arange(len(images))

    # Resample until both classes are present in subset
    max_attempts = 100
    for attempt in range(max_attempts):
        _, subset_indices = train_test_split(
            indices,
            test_size=subset_size / len(images),
            random_state=42 + attempt,  # Different seed each attempt
            stratify=labels.numpy(),
        )

        # Convert to torch tensor and apply
        subset_indices = torch.tensor(subset_indices)
        subset_labels = labels[subset_indices]

        # Check if both classes are present
        if len(torch.unique(subset_labels)) >= 2:
            break
    else:
        # If we exhausted attempts, raise a warning but proceed
        import warnings

        warnings.warn(
            f"Could not find subset with both classes after {max_attempts} attempts"
        )

    images = images[subset_indices]
    if ae_acts is not None:
        ae_acts = ae_acts[subset_indices]

    labels = subset_labels
    orders = orders[subset_indices]

    # Add channel dimension if needed for ViT images
    if images.shape[-1] == 224 and images.dim() == 3:
        images = images.unsqueeze(1)

    # Process all images at once (no chunking)
    if ae_acts is None:
        ae_acts, _ = ae.hooked_forward(images, hook=hook)

    sae_latents = sae.encode(ae_acts)
    if isinstance(sae, RATopKSAE):
        sae_latents = sae_latents[1]

    # # OLD: Process in chunks to reduce memory usage
    # all_ae_acts = []
    # all_sae_latents = []
    #
    # for i in range(0, len(images), chunk_size):
    #     chunk_images = images[i : i + chunk_size]
    #     if chunk_images.shape[-1] == 224 and chunk_images.dim() == 3:
    #         chunk_images = chunk_images.unsqueeze(1)
    #     chunk_ae_acts, _ = ae.hooked_forward(chunk_images, hook=hook)
    #     chunk_sae_latents = sae.encode(chunk_ae_acts)
    #
    #     all_ae_acts.append(chunk_ae_acts)
    #     all_sae_latents.append(chunk_sae_latents)
    #
    #     # Clean up intermediate tensors
    #     del chunk_images, chunk_ae_acts, chunk_sae_latents
    #
    # # Concatenate all chunks
    # ae_acts = torch.cat(all_ae_acts, dim=0)
    # sae_latents = torch.cat(all_sae_latents, dim=0)
    #
    # # Clean up chunk lists
    # del all_ae_acts, all_sae_latents

    truncated_latents = get_truncated_latents(sae_latents, labels, K)

    truncated_recons = get_truncated_recons(sae, sae_latents, labels, orders, K, M)
    untruncated_recons = get_truncated_recons(
        sae, sae_latents, labels, orders, sae_latents.size(1), M
    )

    truncated_recons_mse = F.mse_loss(truncated_recons, ae_acts).item()
    untruncated_recons_mse = F.mse_loss(untruncated_recons, ae_acts).item()

    return {
        "images": images,
        "labels": labels,
        "orders": orders,
        "ae_acts": ae_acts,
        "sae_latents": sae_latents,
        "truncated_latents": truncated_latents,
        "truncated_recons": truncated_recons,
        "untruncated_recons": untruncated_recons,
        "truncated_recons_mse": truncated_recons_mse,
        "untruncated_recons_mse": untruncated_recons_mse,
    }


def probe_dictionary(
    inputs: Dict,
    name,
    K: int,
    probe_list: List[str] = ["xgboost"],
):
    dfs = []

    if "normal" in name:
        ae_act_probe_results = run_probes(
            inputs["ae_acts"], inputs["labels"], probe_list=probe_list
        )
        ae_act_probe_results["probe_inputs"] = "ae act"
        dfs.append(ae_act_probe_results)

    trunc_latent_probe_results = run_probes(
        inputs["truncated_latents"], inputs["labels"], probe_list=probe_list
    )
    trunc_latent_probe_results["probe_inputs"] = "truncated latents"
    dfs.append(trunc_latent_probe_results)

    trunc_recons_probe_results = run_probes(
        inputs["truncated_recons"], inputs["labels"], probe_list=probe_list
    )
    trunc_recons_probe_results["probe_inputs"] = "truncated recons"
    dfs.append(trunc_recons_probe_results)

    probe_results = pd.concat(dfs)
    probe_results["probe_topk"] = K

    probe_results["method"] = name.split("_")[0]
    probe_results["equiv_loss_type"] = name.split("_")[1]
    probe_results["sae_topk"] = name.split("_")[-2]
    probe_results["ae_architecture"] = name.split("_")[-3]
    probe_results.loc[probe_results["probe_inputs"] == "ae act", "method"] = "ae act"
    return probe_results
