import random
import io
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import pickle
from torch.utils.data import Dataset


class CPU_Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu")
        else:
            return super().find_class(module, name)


def mutual_coherence(matrix):
    """
    Compute average and max mutual coherence between rows of a matrix.

    Mutual coherence measures correlation between normalized rows.

    Args:
        matrix: torch.Tensor of shape (n_rows, n_cols)

    Returns:
        dict with keys 'avg_mutual_coherence' and 'max_mutual_coherence'
    """
    row_norms = torch.norm(matrix, dim=1, keepdim=True)
    normalized_matrix = matrix / (row_norms + 1e-8)
    correlations = torch.mm(normalized_matrix, normalized_matrix.t())
    n_rows = matrix.shape[0]
    triu_indices = torch.triu_indices(n_rows, n_rows, offset=1)
    off_diagonal_correlations = correlations[triu_indices[0], triu_indices[1]]
    abs_correlations = torch.abs(off_diagonal_correlations)

    avg_coherence = abs_correlations.mean().item()
    max_coherence = abs_correlations.max().item()

    return {"avg": avg_coherence, "max": max_coherence}


def append_dict_lists(target: Dict[str, Any], source: Dict[str, Any]):
    for key, val in source.items():
        target.setdefault(key, []).append(val)


class ShapeDataset(Dataset):
    def __init__(self, num_samples: int = 1000, image_size: int = 64, seed: int = 42):
        """
        Dataset of 64x64 black and white images with 4 shapes (one per quadrant).
        All shapes are NOT invariant to 90-degree rotations.

        Args:
            num_samples: Number of images to generate
            image_size: Size of images (64x64)
            seed: Random seed for reproducibility
        """
        self.num_samples = num_samples
        self.image_size = image_size
        self.quadrant_size = image_size // 2

        # Set random seed
        np.random.seed(seed)
        random.seed(seed)

        self.shapes = {
            0: "star",
            1: "pentagon",
            2: "triangle",
            3: "upwards_arrow",
            4: "sideways_rectangle",
            5: "diagonal_line",
            6: "half_circle",
            7: "square_missing_edge",
        }

        self.images = []
        self.labels = []

        for i in range(num_samples):
            image, label = self._generate_image()
            self.images.append(image)
            self.labels.append(label)

    def _draw_shape(
        self, canvas: np.ndarray, shape_id: int, center: Tuple[int, int], size: int = 12
    ):
        """Draw a filled shape on the canvas at the specified center."""
        cx, cy = center

        if shape_id == 0:  # Star (filled)
            # Create a 5-pointed star
            outer_radius = size
            inner_radius = int(size * 0.4)

            # Calculate 5 outer points and 5 inner points
            angles = np.linspace(0, 2 * np.pi, 11)[:-1]  # 10 points (5 outer + 5 inner)
            star_points = []

            for i in range(10):
                if i % 2 == 0:  # Outer point
                    r = outer_radius
                else:  # Inner point
                    r = inner_radius
                angle = angles[i] - np.pi / 2  # Start from top
                x = cx + int(r * np.cos(angle))
                y = cy + int(r * np.sin(angle))
                star_points.append([x, y])

            pts = np.array(star_points, np.int32)
            cv2.fillPoly(canvas, [pts], 255)

        elif shape_id == 1:  # Pentagon
            # Create a regular pentagon
            angles = np.linspace(0, 2 * np.pi, 6)[:-1] - np.pi / 2  # Start from top
            pentagon_points = []

            for angle in angles:
                x = cx + int(size * np.cos(angle))
                y = cy + int(size * np.sin(angle))
                pentagon_points.append([x, y])

            pts = np.array(pentagon_points, np.int32)
            cv2.fillPoly(canvas, [pts], 255)

        elif shape_id == 2:  # Triangle (pointing up)
            pts = np.array(
                [[cx, cy - size], [cx - size, cy + size], [cx + size, cy + size]],
                np.int32,
            )
            cv2.fillPoly(canvas, [pts], 255)

        elif shape_id == 3:  # Upwards facing arrow
            # Arrow head
            arrow_pts = np.array(
                [
                    [cx, cy - size],
                    [cx - size // 2, cy - size // 2],
                    [cx - size // 4, cy - size // 2],
                    [cx - size // 4, cy + size // 2],
                    [cx + size // 4, cy + size // 2],
                    [cx + size // 4, cy - size // 2],
                    [cx + size // 2, cy - size // 2],
                ],
                np.int32,
            )
            cv2.fillPoly(canvas, [arrow_pts], 255)

        elif shape_id == 4:  # Sideways rectangle (wider than tall)
            width = int(size * 1.5)
            height = int(size * 0.7)
            cv2.rectangle(
                canvas,
                (cx - width // 2, cy - height // 2),
                (cx + width // 2, cy + height // 2),
                255,
                -1,
            )

        elif shape_id == 5:  # Diagonal line (from bottom-left to top-right) - shorter
            thickness = size // 4
            line_size = int(size * 0.7)  # Make diagonal line 30% shorter
            # Draw thick diagonal line
            cv2.line(
                canvas,
                (cx - line_size, cy + line_size),
                (cx + line_size, cy - line_size),
                255,
                thickness,
            )

        elif shape_id == 6:  # Half circle (top half)
            # Draw full circle then cover bottom half
            cv2.circle(canvas, (cx, cy), size, 255, -1)
            cv2.rectangle(canvas, (cx - size, cy), (cx + size, cy + size), 0, -1)

        elif shape_id == 7:  # Square with one edge missing (right edge)
            # Draw three sides of a square
            thickness = size // 6
            # Top edge
            cv2.rectangle(
                canvas,
                (cx - size, cy - size),
                (cx + size, cy - size + thickness),
                255,
                -1,
            )
            # Left edge
            cv2.rectangle(
                canvas,
                (cx - size, cy - size),
                (cx - size + thickness, cy + size),
                255,
                -1,
            )
            # Bottom edge
            cv2.rectangle(
                canvas,
                (cx - size, cy + size - thickness),
                (cx + size, cy + size),
                255,
                -1,
            )

    def _generate_image(self) -> Tuple[np.ndarray, List[int]]:
        """Generate a single image with 4 shapes (one per quadrant)."""
        # Create black canvas
        image = np.zeros((self.image_size, self.image_size), dtype=np.uint8)

        # Select 4 shapes (can be duplicates)
        selected_shapes = [random.randint(0, 7) for _ in range(4)]

        # Define quadrant centers
        quad_centers = [
            (self.quadrant_size // 2, self.quadrant_size // 2),  # Top-left
            (
                self.quadrant_size + self.quadrant_size // 2,
                self.quadrant_size // 2,
            ),  # Top-right
            (
                self.quadrant_size // 2,
                self.quadrant_size + self.quadrant_size // 2,
            ),  # Bottom-left
            (
                self.quadrant_size + self.quadrant_size // 2,
                self.quadrant_size + self.quadrant_size // 2,
            ),  # Bottom-right
        ]

        # Draw shapes in each quadrant
        for i, (shape_id, center) in enumerate(zip(selected_shapes, quad_centers)):
            self._draw_shape(image, shape_id, center)

        return image, selected_shapes

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image = (
            torch.FloatTensor(self.images[idx]).unsqueeze(0) / 255.0
        )  # Normalize to [0, 1]
        label = torch.LongTensor(self.labels[idx])
        return image, label

    def visualize_samples(self, num_samples: int = 8):
        """Visualize random samples from the dataset."""
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        axes = axes.flatten()

        for i in range(num_samples):
            idx = random.randint(0, len(self) - 1)
            image, label = self[idx]

            axes[i].imshow(image.squeeze(), cmap="gray")
            shape_names = [self.shapes[l.item()] for l in label]
            axes[i].set_title(f"Shapes: {shape_names}")
            axes[i].axis("off")

        plt.tight_layout()
        plt.show()

    def visualize_shape_dictionary(self):
        """Visualize all 8 shapes in the dictionary."""
        fig, axes = plt.subplots(1, 8, figsize=(12, 2))
        axes = axes.flatten()

        for shape_id in range(8):
            # Create a single image with just this shape
            image = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
            center = (self.image_size // 2, self.image_size // 2)
            self._draw_shape(image, shape_id, center, size=16)

            axes[shape_id].imshow(image, cmap="viridis")
            axes[shape_id].axis("off")

        plt.tight_layout()
        plt.show()


class OneHotShapeDataset(Dataset):
    """Dataset that returns one-hot encoded labels for shape presence."""

    def __init__(self, shape_dataset: ShapeDataset):
        self.shape_dataset = shape_dataset
        self.num_shapes = len(shape_dataset.shapes)

    def __len__(self):
        return len(self.shape_dataset)

    def __getitem__(self, idx):
        image, quadrant_labels = self.shape_dataset[idx]

        # Create one-hot encoding for shape presence
        one_hot = torch.zeros(self.num_shapes)
        for shape_id in quadrant_labels:
            one_hot[shape_id] = 1.0

        return image, one_hot

    def visualize_samples_with_onehot(self, num_samples: int = 4):
        """Visualize samples with their one-hot encodings."""
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        axes = axes.flatten()

        for i in range(num_samples):
            idx = random.randint(0, len(self) - 1)
            image, one_hot = self[idx]

            # Get shape names for present shapes
            present_shapes = [
                self.shape_dataset.shapes[j]
                for j in range(self.num_shapes)
                if one_hot[j] == 1
            ]

            axes[i].imshow(image.squeeze(), cmap="gray")
            axes[i].set_title(f"Present: {present_shapes}")
            axes[i].axis("off")

        plt.tight_layout()
        plt.show()
