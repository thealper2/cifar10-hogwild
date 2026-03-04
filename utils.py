from typing import Optional, List
import torch
import torch.nn as nn
import random
import numpy as np
import os
import json
from pathlib import Path


def set_seed(seed: int = 42) -> None:
    """
    Set random seed for reproducibility.

    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Set PyTorch to deterministic mode
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"Random seed set to {seed}")


def get_device(use_cuda: bool = False) -> torch.device:
    """
    Get PyTorch device (CPU or CUDA).

    Args:
        use_cuda: Whether to use CUDA if available.

    Returns:
        PyTorch device object.
    """
    if use_cuda and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using device: CUDA ({torch.cuda.get_device_name(0)})")
    else:
        device = torch.device("cpu")
        print(f"Using device: CPU")

    return device


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """
    Count the number of parameters in a model.

    Args:
        model: Neural network model.
        trainable_only: If True, count only trainable parameters.

    Returns:
        Total number of parameters.
    """
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    else:
        return sum(p.numel() for p in model.parameters())


def print_model_summary(model: nn.Module) -> None:
    """
    Print a summary of model architecture and parameters.

    Args:
        model: Neural network model.
    """
    total_params = count_parameters(model, trainable_only=False)
    trainable_params = count_parameters(model, trainable_only=True)

    print(f"\n{'=' * 60}")
    print(f"Model Summary")
    print(f"{'=' * 60}")
    print(f"Architecture: {model.__class__.__name__}")
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print(f"Non-trainable Parameters: {total_params - trainable_params:,}")
    print(f"{'=' * 60}\n")


class LearningRateScheduler:
    """
    Custom learning rate scheduler with multiple strategies.

    Supports step decay, exponential decay, and cosine annealing schedules.

    Attributes:
        initial_lr (float): Initial learning rate.
        strategy (str): Scheduling strategy name.
        step_size (int): Steps between rate changes (for step decay).
        gamma (float): Multiplicative decay factor.
        min_lr (float): Minimum learning rate threshold.
    """

    def __init__(
        self,
        initial_lr: float,
        strategy: str = "step",
        step_size: int = 30,
        gamma: float = 0.1,
        min_lr: float = 1e-6,
    ) -> None:
        """
        Initialize learning rate scheduler.

        Args:
            initial_lr: Starting learning rate.
            strategy: 'step', 'exponential', or 'cosine'.
            step_size: Epochs between decay steps.
            gamma: Decay factor.
            min_lr: Minimum allowed learning rate.

        Raises:
            ValueError: If strategy is not supported.
        """
        valid_strategies = ["step", "exponential", "cosine"]
        if strategy not in valid_strategies:
            raise ValueError(
                f"Strategy '{strategy}' not supported. Choose from {valid_strategies}"
            )

        self.initial_lr = initial_lr
        self.strategy = strategy
        self.step_size = step_size
        self.gamma = gamma
        self.min_lr = min_lr

    def get_lr(self, epoch: int, total_epochs: int) -> float:
        """
        Calculate learning rate for given epoch.

        Args:
            epoch: Current epoch number (0-indexed).
            total_epochs: Total number of training epochs.

        Returns:
            Learning rate for this epoch.
        """
        if self.strategy == "step":
            # Step decay: lr = initial_lr * gamma^(epoch // step_size)
            lr = self.initial_lr * (self.gamma ** (epoch // self.step_size))

        elif self.strategy == "exponential":
            # Exponential decay: lr = initial_lr * gamma^epoch
            lr = self.initial_lr * (self.gamma**epoch)

        elif self.strategy == "cosine":
            # Cosine annealing: smooth decay following cosine curve
            lr = (
                self.min_lr
                + (self.initial_lr - self.min_lr)
                * (1 + np.cos(np.pi * epoch / total_epochs))
                / 2
            )

        # Ensure lr doesn't go below minimum
        return max(lr, self.min_lr)


class MetricsTracker:
    """
    Track and save training/validation metrics over time.

    Attributes:
        metrics (dict): Dictionary storing lists of metric values.
    """

    def __init__(self) -> None:
        """Initialize empty metrics tracker."""
        self.metrics = {}

    def update(self, metric_name: str, value: float) -> None:
        """
        Add a metric value to history.

        Args:
            metric_name: Name of the metric.
            value: Metric value to record.
        """
        if metric_name not in self.metrics:
            self.metrics[metric_name] = []
        self.metrics[metric_name].append(value)

    def get_last(self, metric_name: str) -> Optional[float]:
        """
        Get the most recent value for a metric.

        Args:
            metric_name: Name of the metric.

        Returns:
            Last recorded value or None if metric doesn't exist.
        """
        if metric_name in self.metrics and len(self.metrics[metric_name]) > 0:
            return self.metrics[metric_name][-1]
        return None

    def get_history(self, metric_name: str) -> List[float]:
        """
        Get full history for a metric.

        Args:
            metric_name: Name of the metric.

        Returns:
            List of all recorded values (empty list if not found).
        """
        return self.metrics.get(metric_name, [])

    def save_to_file(self, filepath: str) -> None:
        """
        Save metrics to JSON file.

        Args:
            filepath: Path to save metrics file.

        Raises:
            IOError: If file cannot be written.
        """
        try:
            Path(filepath).parent.mkdir(parents=True, exist_ok=True)
            with open(filepath, "w") as f:
                json.dump(self.metrics, f, indent=2)
            print(f"✓ Metrics saved to {filepath}")
        except Exception as e:
            raise IOError(f"Failed to save metrics: {str(e)}")

    def load_from_file(self, filepath: str) -> None:
        """
        Load metrics from JSON file.

        Args:
            filepath: Path to metrics file.

        Raises:
            FileNotFoundError: If file doesn't exist.
            ValueError: If file contains invalid JSON.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Metrics file not found: {filepath}")

        try:
            with open(filepath, "r") as f:
                self.metrics = json.load(f)
            print(f"✓ Metrics loaded from {filepath}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in metrics file: {str(e)}")

    def print_summary(self) -> None:
        """Print a summary of all tracked metrics."""
        print(f"\n{'=' * 60}")
        print(f"Metrics Summary")
        print(f"{'=' * 60}")

        for metric_name, values in self.metrics.items():
            if len(values) > 0:
                best_value = (
                    max(values) if "acc" in metric_name.lower() else min(values)
                )
                last_value = values[-1]

                print(f"{metric_name}:")
                print(f"  Last: {last_value:.4f}")
                print(f"  Best: {best_value:.4f}")
                print(f"  Total Epochs: {len(values)}")

        print(f"{'=' * 60}\n")


def create_experiment_directory(base_dir: str = "./experiments") -> str:
    """
    Create a new experiment directory with timestamp.

    Args:
        base_dir: Base directory for experiments.

    Returns:
        Path to created experiment directory.
    """
    from datetime import datetime

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = os.path.join(base_dir, f"exp_{timestamp}")

    Path(exp_dir).mkdir(parents=True, exist_ok=True)

    # Create subdirectories
    Path(os.path.join(exp_dir, "checkpoints")).mkdir(exist_ok=True)
    Path(os.path.join(exp_dir, "logs")).mkdir(exist_ok=True)

    print(f"Experiment directory created: {exp_dir}")

    return exp_dir


def save_config(config: dict, filepath: str) -> None:
    """
    Save configuration dictionary to JSON file.

    Args:
        config: Configuration dictionary.
        filepath: Path to save config file.

    Raises:
        IOError: If file cannot be written.
    """
    try:
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(config, f, indent=2)
        print(f"Configuration saved to {filepath}")
    except Exception as e:
        raise IOError(f"Failed to save configuration: {str(e)}")
