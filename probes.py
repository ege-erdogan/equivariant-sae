import warnings
from typing import List, Optional, Dict
import numpy as np

from torch.linalg import matrix_power
import torch.nn.functional as F
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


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


class XGBoostProbe(BaseProbe):
    """XGBoost classifier"""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 6,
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


def create_probe(probe_type: str, **kwargs) -> BaseProbe:
    """Factory function to create probes"""
    probe_classes = {
        "xgboost": XGBoostProbe,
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
    dict_vectors = sae.decoder.decoder.weight.data.T
    decoder_bias = sae.decoder.decoder.bias
    truncated_latents = torch.zeros_like(sae_latents)
    truncated_latents[:, top_k_indices] = sae_latents[:, top_k_indices]
    truncated_recons = truncated_latents @ dict_vectors + decoder_bias

    if M is not None:
        Mks = [matrix_power(M, i) for i in range(4)]
        for i in range(len(truncated_recons)):
            truncated_recons[i] = truncated_recons[i] @ Mks[orders[i]]

    return truncated_recons


def eval_probe(y_test, y_test_pred):
    accuracy = accuracy_score(y_test, y_test_pred)
    f1 = f1_score(y_test, y_test_pred)
    balanced_acc = balanced_accuracy_score(y_test, y_test_pred)
    roc_auc = roc_auc_score(y_test, y_test_pred)
    pr_auc = average_precision_score(y_test, y_test_pred)

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_acc,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }


def run_probes(
    inputs,
    labels,
    seed=42,
    probe_list=["xgboost"],
):
    results = []
    for probe_str in probe_list:
        X_train, X_test, y_train, y_test = train_test_split(
            inputs.detach().cpu().numpy(),
            labels.detach().cpu().numpy(),
            test_size=0.2,
            random_state=seed,
        )
        probe = create_probe(probe_str)
        probe.fit(torch.tensor(X_train), torch.tensor(y_train))
        y_test_pred = probe.predict(torch.tensor(X_test))
        evals = eval_probe(y_test, y_test_pred)

        results.append([probe_str] + list(evals.values()))
    return pd.DataFrame(results, columns=["probe_model"] + list(evals.keys()))


def prepare_shapes_probes_datasets(
    sae,
    ae,
    images,
    labels,
    orders,
    hook: str,
    K: int,
    M: torch.Tensor,
    subset_size: int = 2_500,
    chunk_size: int = 500,
):
    indices = np.arange(len(images))
    _, subset_indices = train_test_split(
        indices,
        test_size=subset_size / len(images),
        random_state=42,
        stratify=labels.numpy(),
    )

    # Convert to torch tensor and apply
    subset_indices = torch.tensor(subset_indices)
    images = images[subset_indices]
    labels = labels[subset_indices]
    orders = orders[subset_indices]

    # Process in chunks to reduce memory usage
    all_ae_acts = []
    all_sae_latents = []

    for i in range(0, len(images), chunk_size):
        chunk_images = images[i : i + chunk_size]
        chunk_ae_acts, _ = ae.hooked_forward(chunk_images, hook=hook)
        chunk_sae_latents = sae.encode(chunk_ae_acts)

        all_ae_acts.append(chunk_ae_acts)
        all_sae_latents.append(chunk_sae_latents)

        # Clean up intermediate tensors
        del chunk_images, chunk_ae_acts, chunk_sae_latents

    # Concatenate all chunks
    ae_acts = torch.cat(all_ae_acts, dim=0)
    sae_latents = torch.cat(all_sae_latents, dim=0)

    # Clean up chunk lists
    del all_ae_acts, all_sae_latents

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
    pd_row,
    hook: str,
    K: int,
    probe_list: List[str] = ["xgboost"],
):
    row_keys = ["seed", "ae_architecture"]

    dfs = []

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
    probe_results["trunc_length"] = K
    probe_results["hook"] = hook

    for k, v in pd_row.items():
        if k in row_keys:
            probe_results[k] = v
    return probe_results
