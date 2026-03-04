from typing import Dict, List, Tuple, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm


class ModelEvaluator:
    """
    Model evaluation handler for CIFAR100 classification.

    Attributes:
        model (nn.Module): Model to evaluate.
        device (torch.device): Device for computation.
        num_classes (int): Number of classes in dataset.
    """

    def __init__(
        self, model: nn.Module, device: torch.device, num_classes: int = 100
    ) -> None:
        """
        Initialize model evaluator.

        Args:
            model: Trained model to evaluate.
            device: Device for computation (CPU or CUDA).
            num_classes: Number of classes in dataset.
        """
        self.model = model
        self.device = device
        self.num_classes = num_classes
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def evaluate(
        self,
        test_loader: DataLoader,
        loss_fn: Optional[nn.Module] = None,
        verbose: bool = True,
    ) -> Dict[str, float]:
        """
        Evaluate model on test dataset.

        Args:
            test_loader: DataLoader for test data.
            loss_fn: Loss function (default: CrossEntropyLoss).
            verbose: Whether to show progress bar.

        Returns:
            Dictionary containing evaluation metrics.
        """
        if loss_fn is None:
            loss_fn = nn.CrossEntropyLoss()

        self.model.eval()

        total_loss = 0.0
        correct_top1 = 0
        correct_top5 = 0
        total_samples = 0

        # Wrap dataloader with tqdm for progress bar
        iterator = tqdm(test_loader, desc="Evaluating") if verbose else test_loader

        try:
            for data, target in iterator:
                data, target = data.to(self.device), target.to(self.device)

                # Forward pass
                output = self.model(data)
                loss = loss_fn(output, target)

                # Calculate top-1 accuracy
                pred_top1 = output.argmax(dim=1)
                correct_top1 += pred_top1.eq(target).sum().item()

                # Calculate top-5 accuracy
                _, pred_top5 = output.topk(5, dim=1, largest=True, sorted=True)
                correct_top5 += (
                    pred_top5.eq(target.view(-1, 1).expand_as(pred_top5)).sum().item()
                )

                # Accumulate loss
                total_loss += loss.item() * data.size(0)
                total_samples += data.size(0)

        except Exception as e:
            raise RuntimeError(f"Evaluation failed: {str(e)}")

        # Calculate metrics
        avg_loss = total_loss / total_samples
        top1_accuracy = 100.0 * correct_top1 / total_samples
        top5_accuracy = 100.0 * correct_top5 / total_samples

        metrics = {
            "loss": avg_loss,
            "top1_accuracy": top1_accuracy,
            "top5_accuracy": top5_accuracy,
            "total_samples": total_samples,
        }

        if verbose:
            print(f"\n{'=' * 60}")
            print(f"Evaluation Results")
            print(f"{'=' * 60}")
            print(f"Test Loss: {avg_loss:.4f}")
            print(f"Top-1 Accuracy: {top1_accuracy:.2f}%")
            print(f"Top-5 Accuracy: {top5_accuracy:.2f}%")
            print(f"Total Samples: {total_samples}")
            print(f"{'=' * 60}\n")

        return metrics

    @torch.no_grad()
    def evaluate_per_class(
        self, test_loader: DataLoader, class_names: Optional[List[str]] = None
    ) -> Dict[int, Dict[str, float]]:
        """
        Evaluate model performance for each class separately.

        Args:
            test_loader: DataLoader for test data.
            class_names: List of class names (optional).

        Returns:
            Dictionary mapping class index to metrics.
        """
        self.model.eval()

        # Initialize per-class counters
        class_correct = torch.zeros(self.num_classes, dtype=torch.long)
        class_total = torch.zeros(self.num_classes, dtype=torch.long)

        try:
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)

                # Forward pass
                output = self.model(data)
                pred = output.argmax(dim=1)

                # Update per-class counters
                for i in range(target.size(0)):
                    label = target[i].item()
                    class_total[label] += 1
                    if pred[i] == target[i]:
                        class_correct[label] += 1

        except Exception as e:
            raise RuntimeError(f"Per-class evaluation failed: {str(e)}")

        # Calculate per-class accuracies
        per_class_metrics = {}

        for i in range(self.num_classes):
            total = class_total[i].item()
            correct = class_correct[i].item()
            accuracy = 100.0 * correct / total if total > 0 else 0.0

            class_name = class_names[i] if class_names else f"Class {i}"

            per_class_metrics[i] = {
                "class_name": class_name,
                "accuracy": accuracy,
                "correct": correct,
                "total": total,
            }

        return per_class_metrics

    @torch.no_grad()
    def compute_confusion_matrix(self, test_loader: DataLoader) -> np.ndarray:
        """
        Compute confusion matrix for predictions.

        Args:
            test_loader: DataLoader for test data.

        Returns:
            Confusion matrix as numpy array of shape (num_classes, num_classes).
        """
        self.model.eval()

        confusion_matrix = np.zeros(
            (self.num_classes, self.num_classes), dtype=np.int64
        )

        try:
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)

                # Forward pass
                output = self.model(data)
                pred = output.argmax(dim=1)

                # Update confusion matrix
                for t, p in zip(target.cpu().numpy(), pred.cpu().numpy()):
                    confusion_matrix[t, p] += 1

        except Exception as e:
            raise RuntimeError(f"Confusion matrix computation failed: {str(e)}")

        return confusion_matrix

    def get_misclassified_samples(
        self, test_loader: DataLoader, num_samples: int = 10
    ) -> List[Tuple[torch.Tensor, int, int]]:
        """
        Get examples of misclassified samples.

        Args:
            test_loader: DataLoader for test data.
            num_samples: Maximum number of samples to return.

        Returns:
            List of tuples (image, true_label, predicted_label).
        """
        self.model.eval()

        misclassified = []

        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)

                # Forward pass
                output = self.model(data)
                pred = output.argmax(dim=1)

                # Find misclassified samples
                mask = pred != target
                if mask.any():
                    for i in range(data.size(0)):
                        if mask[i] and len(misclassified) < num_samples:
                            misclassified.append(
                                (data[i].cpu(), target[i].item(), pred[i].item())
                            )

                if len(misclassified) >= num_samples:
                    break

        return misclassified

    def print_per_class_report(
        self,
        test_loader: DataLoader,
        class_names: Optional[List[str]] = None,
        top_n: int = 10,
    ) -> None:
        """
        Print detailed per-class performance report.

        Args:
            test_loader: DataLoader for test data.
            class_names: List of class names (optional).
            top_n: Number of top/bottom classes to highlight.
        """
        per_class_metrics = self.evaluate_per_class(test_loader, class_names)

        # Sort classes by accuracy
        sorted_classes = sorted(
            per_class_metrics.items(), key=lambda x: x[1]["accuracy"], reverse=True
        )

        print(f"\n{'=' * 70}")
        print(f"Per-Class Performance Report")
        print(f"{'=' * 70}")

        # Top performing classes
        print(f"\nTop {top_n} Classes:")
        print(f"{'-' * 70}")
        print(f"{'Class':<30} {'Accuracy':<15} {'Correct/Total':<15}")
        print(f"{'-' * 70}")

        for i, (idx, metrics) in enumerate(sorted_classes[:top_n]):
            name = metrics["class_name"]
            acc = metrics["accuracy"]
            correct = metrics["correct"]
            total = metrics["total"]
            print(f"{name:<30} {acc:>6.2f}% {correct:>6}/{total:<6}")

        # Bottom performing classes
        print(f"\nBottom {top_n} Classes:")
        print(f"{'-' * 70}")
        print(f"{'Class':<30} {'Accuracy':<15} {'Correct/Total':<15}")
        print(f"{'-' * 70}")

        for i, (idx, metrics) in enumerate(sorted_classes[-top_n:]):
            name = metrics["class_name"]
            acc = metrics["accuracy"]
            correct = metrics["correct"]
            total = metrics["total"]
            print(f"{name:<30} {acc:>6.2f}% {correct:>6}/{total:<6}")

        # Overall statistics
        all_accuracies = [m["accuracy"] for m in per_class_metrics.values()]
        mean_acc = np.mean(all_accuracies)
        std_acc = np.std(all_accuracies)

        print(f"\n{'-' * 70}")
        print(f"Overall Statistics:")
        print(f"  Mean Per-Class Accuracy: {mean_acc:.2f}% (±{std_acc:.2f}%)")
        print(f"{'=' * 70}\n")
