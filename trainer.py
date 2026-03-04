from typing import Optional, Callable, Dict, Any, List
import torch
import torch.nn as nn
import torch.optim as optim
import torch.multiprocessing as mp
from torch.utils.data import DataLoader
import time
import os
from pathlib import Path


class HOGWILDTrainer:
    """
    HOGWILD parallel training coordinator.

    Attributes:
        model (nn.Module): Neural network model (shared across processes).
        num_processes (int): Number of parallel training processes.
        device (torch.device): Device for computation (CPU for HOGWILD).
        lr (float): Learning rate for optimization.
        momentum (float): Momentum factor for SGD.
        weight_decay (float): L2 regularization coefficient.
    """

    def __init__(
        self,
        model: nn.Module,
        num_processes: int = 4,
        lr: float = 0.1,
        momentum: float = 0.9,
        weight_decay: float = 5e-4,
    ) -> None:
        """
        Initialize HOGWILD trainer.

        Args:
            model: Neural network model to train.
            num_processes: Number of parallel processes (default: 4).
            lr: Learning rate for SGD.
            momentum: Momentum factor for SGD.
            weight_decay: Weight decay (L2 penalty).

        Raises:
            ValueError: If num_processes < 1 or hyperparameters are invalid.
        """
        if num_processes < 1:
            raise ValueError(f"num_processes must be >= 1, got {num_processes}")
        if lr <= 0:
            raise ValueError(f"Learning rate must be positive, got {lr}")
        if momentum < 0 or momentum >= 1:
            raise ValueError(f"Momentum must be in [0, 1), got {momentum}")
        if weight_decay < 0:
            raise ValueError(f"Weight decay must be non-negative, got {weight_decay}")

        self.model = model
        self.num_processes = num_processes
        self.device = torch.device("cpu")  # HOGWILD requires CPU for shared memory
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay

        # Move model to CPU and share memory across processes
        self.model.to(self.device)
        self.model.share_memory()

        print(f"HOGWILD trainer initialized with {num_processes} processes")

    def _train_worker(
        self,
        rank: int,
        train_loader: DataLoader,
        epochs: int,
        loss_fn: nn.Module,
        shared_metrics: Dict[str, Any],
        lock: mp.Lock,
    ) -> None:
        """
        Training worker process function.

        Args:
            rank: Worker process ID (0 to num_processes-1).
            train_loader: DataLoader for training data.
            epochs: Number of training epochs.
            loss_fn: Loss function for optimization.
            shared_metrics: Shared dictionary for collecting metrics.
            lock: Multiprocessing lock for metric updates.
        """
        try:
            # Create optimizer for this worker (operates on shared parameters)
            optimizer = optim.SGD(
                self.model.parameters(),
                lr=self.lr,
                momentum=self.momentum,
                weight_decay=self.weight_decay,
            )

            self.model.train()

            for epoch in range(epochs):
                epoch_loss = 0.0
                epoch_correct = 0
                epoch_total = 0

                for batch_idx, (data, target) in enumerate(train_loader):
                    # Move data to device
                    data, target = data.to(self.device), target.to(self.device)

                    # Forward
                    optimizer.zero_grad()
                    output = self.model(data)
                    loss = loss_fn(output, target)

                    # Backward pass and asynchronous parameter update
                    loss.backward()
                    optimizer.step()

                    # Calculate accuracy
                    pred = output.argmax(dim=1, keepdim=True)
                    correct = pred.eq(target.view_as(pred)).sum().item()

                    # Accumulate metrics
                    epoch_loss += loss.item() * data.size(0)
                    epoch_correct += correct
                    epoch_total += data.size(0)

                    # Periodic logging
                    if batch_idx % 50 == 0 and rank == 0:
                        batch_acc = 100.0 * correct / data.size(0)
                        print(
                            f"  Worker {rank} | Epoch {epoch + 1} | "
                            f"Batch {batch_idx}/{len(train_loader)} | "
                            f"Loss: {loss.item():.4f} | Acc: {batch_acc:.2f}%"
                        )

                # Update shared metrics for with lock (only for epoch summaries)
                with lock:
                    if epoch not in shared_metrics:
                        shared_metrics[epoch] = {
                            "loss": 0.0,
                            "correct": 0,
                            "total": 0,
                            "workers_reported": 0,
                        }

                    shared_metrics[epoch]["loss"] += epoch_loss
                    shared_metrics[epoch]["correct"] += epoch_correct
                    shared_metrics[epoch]["total"] += epoch_total
                    shared_metrics[epoch]["workers_reported"] += 1

        except Exception as e:
            print(f"Error in worker {rank}: {str(e)}")
            raise

    def train(
        self,
        train_loader: DataLoader,
        epochs: int = 10,
        loss_fn: Optional[nn.Module] = None,
    ) -> Dict[str, List[float]]:
        """
        Train model using HOGWILD parallel SGD.

        Args:
            train_loader: DataLoader for training data.
            epochs: Number of training epochs.
            loss_fn: Loss function (default: CrossEntropyLoss).

        Returns:
            Dictionary containing training history (loss and accuracy per epoch).

        Raises:
            RuntimeError: If training fails or workers crash.
        """
        if loss_fn is None:
            loss_fn = nn.CrossEntropyLoss()

        print(f"\n{'=' * 60}")
        print(f"Starting HOGWILD Training")
        print(f"{'=' * 60}")
        print(f"Processes: {self.num_processes}")
        print(f"Epochs: {epochs}")
        print(f"Learning Rate: {self.lr}")
        print(f"Momentum: {self.momentum}")
        print(f"Weight Decay: {self.weight_decay}")
        print(f"{'=' * 60}\n")

        # Shared dictionary for collecting metrics across workers
        manager = mp.Manager()
        shared_metrics = manager.dict()
        lock = manager.Lock()

        # Start timer
        start_time = time.time()

        try:
            # Spawn worker processes
            processes = []
            for rank in range(self.num_processes):
                p = mp.Process(
                    target=self._train_worker,
                    args=(rank, train_loader, epochs, loss_fn, shared_metrics, lock),
                )
                p.start()
                processes.append(p)

            # Wait for all workers to complete
            for p in processes:
                p.join()

            # Check if any process failed
            for p in processes:
                if p.exitcode != 0:
                    raise RuntimeError(
                        f"Worker process failed with exit code {p.exitcode}"
                    )

        except KeyboardInterrupt:
            print("\nTraining interrupted by user")
            for p in processes:
                p.terminate()

            raise
        except Exception as e:
            print(f"\nTraining failed: {str(e)}")
            for p in processes:
                p.terminate()

            raise RuntimeError(f"Training failed: {str(e)}")

        # Calculate training time
        total_time = time.time() - start_time

        # Aggregate and format metrics
        history = {"loss": [], "accuracy": []}

        print(f"\n{'=' * 60}")
        print(f"Training Summary")
        print(f"{'=' * 60}")

        for epoch in range(epochs):
            if epoch in shared_metrics:
                metrics = shared_metrics[epoch]
                avg_loss = metrics["loss"] / metrics["total"]
                accuracy = 100.0 * metrics["correct"] / metrics["total"]

                history["loss"].append(avg_loss)
                history["accuracy"].append(accuracy)

                print(
                    f"Epoch {epoch + 1}/{epochs} | "
                    f"Loss: {avg_loss:.4f} | "
                    f"Accuracy: {accuracy:.2f}%"
                )

        print(f"{'=' * 60}")
        print(f"Total Training Time: {total_time:.2f}s")
        print(f"Average Time per Epoch: {total_time / epochs:.2f}s")
        print(f"{'=' * 60}\n")

        return history

    def save_checkpoint(
        self,
        filepath: str,
        epoch: int,
        optimizer_state: Optional[Dict] = None,
        additional_info: Optional[Dict] = None,
    ) -> None:
        """
        Save model checkpoint to disk.

        Args:
            filepath: Path to save checkpoint file.
            epoch: Current epoch number.
            optimizer_state: Optimizer state dict (optional).
            additional_info: Additional metadata to save (optional).

        Raises:
            IOError: If checkpoint cannot be saved.
        """
        try:
            # Create directory if it doesn't exist
            Path(filepath).parent.mkdir(parents=True, exist_ok=True)

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "model_architecture": str(self.model.__class__.__name__),
            }

            if optimizer_state is not None:
                checkpoint["optimizer_state_dict"] = optimizer_state

            if additional_info is not None:
                checkpoint.update(additional_info)

            torch.save(checkpoint, filepath)
            print(f"✓ Checkpoint saved to {filepath}")

        except Exception as e:
            raise IOError(f"Failed to save checkpoint: {str(e)}")

    def load_checkpoint(self, filepath: str) -> Dict:
        """
        Load model checkpoint from disk.

        Args:
            filepath: Path to checkpoint file.

        Returns:
            Dictionary containing checkpoint data.

        Raises:
            FileNotFoundError: If checkpoint file doesn't exist.
            RuntimeError: If checkpoint cannot be loaded.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Checkpoint not found: {filepath}")

        try:
            checkpoint = torch.load(filepath, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            print(f"✓ Checkpoint loaded from {filepath}")
            return checkpoint

        except Exception as e:
            raise RuntimeError(f"Failed to load checkpoint: {str(e)}")
