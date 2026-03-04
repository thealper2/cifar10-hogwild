from typing import Tuple, Optional
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
import numpy as np


class CIFAR100DataModule:
    """
    Data module for CIFAR100 dataset with train/test splits and augmentation.

    Attributes:
        data_dir (str): Directory to store/load dataset.
        batch_size (int): Batch size for training.
        test_batch_size (int): Batch size for testing.
        num_workers (int): Number of worker processes for data loading.
        train_dataset (Dataset): Training dataset with augmentation.
        test_dataset (Dataset): Test dataset without augmentation.
    """

    # CIFAR100 dataset statistics (pre-calculated mean and std)
    MEAN = (0.5071, 0.4867, 0.4408)
    STD = (0.2675, 0.2565, 0.2761)

    def __init__(
        self,
        data_dir: str = "./data",
        batch_size: int = 128,
        test_batch_size: int = 256,
        num_workers: int = 4,
    ) -> None:
        """
        Initialize CIFAR100 data module.

        Args:
            data_dir: Directory path for dataset storage.
            batch_size: Batch size for training DataLoader.
            test_batch_size: Batch size for test DataLoader.
            num_workers: Number of subprocesses for data loading.

        Raises:
            ValueError: If batch sizes or num_workers are invalid.
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if test_batch_size <= 0:
            raise ValueError(f"test_batch_size must be positive, got {test_batch_size}")
        if num_workers < 0:
            raise ValueError(f"num_workers must be non-negative, got {num_workers}")

        self.data_dir = data_dir
        self.batch_size = batch_size
        self.test_batch_size = test_batch_size
        self.num_workers = num_workers

        self.train_dataset: Optional[Dataset] = None
        self.test_dataset: Optional[Dataset] = None

    def _get_train_transforms(self) -> transforms.Compose:
        """
        Get training data augmentation pipeline.

        Returns:
            Composed transforms for training data.
        """
        return transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(self.MEAN, self.STD),
            ]
        )

    def _get_test_transforms(self) -> transforms.Compose:
        """
        Get test data preprocessing pipeline.

        Returns:
            Composed transforms for test data.
        """
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(self.MEAN, self.STD),
            ]
        )

    def setup(self, download: bool = True) -> None:
        """
        Download and setup CIFAR100 datasets.

        Args:
            download: Whether to download dataset if not present.

        Raises:
            RuntimeError: If dataset cannot be loaded or downloaded.
        """
        try:
            # Load training dataset with augmentation
            self.train_dataset = datasets.CIFAR100(
                root=self.data_dir,
                train=True,
                download=download,
                transform=self._get_train_transforms(),
            )

            # Load test dataset without augmentation
            self.test_dataset = datasets.CIFAR100(
                root=self.data_dir,
                train=False,
                download=download,
                transform=self._get_test_transforms(),
            )

            print("Dataset loaded successfully")
            print(f"Training samples: {len(self.train_dataset)}")
            print(f"Test samples: {len(self.test_dataset)}")

        except Exception as e:
            raise RuntimeError(f"Failed to load CIFAR100 dataset: {str(e)}")

    def train_dataloader(self, shuffle: bool = True) -> DataLoader:
        """
        Create DataLoader for training set.

        Args:
            shuffle: Whether to shuffle training data (default: True).

        Returns:
            DataLoader for training data.

        Raises:
            RuntimeError: If setup() has not been called first.
        """
        if self.train_dataset is None:
            raise RuntimeError("Must call setup() before creating DataLoader")

        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=True,  # Faster data transfer to GPU
            persistent_workers=self.num_workers > 0,  # Keep workers alive
        )

    def test_dataloader(self) -> DataLoader:
        """
        Create DataLoader for test set.

        Returns:
            DataLoader for test data (no shuffling).

        Raises:
            RuntimeError: If setup() has not been called first.
        """
        if self.test_dataset is None:
            raise RuntimeError("Must call setup() before creating DataLoader")

        return DataLoader(
            self.test_dataset,
            batch_size=self.test_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def get_num_classes(self) -> int:
        """
        Get number of classes in CIFAR100.

        Returns:
            Number of classes (100).
        """
        return 100

    def get_class_names(self) -> list:
        """
        Get list of class names in CIFAR100.

        Returns:
            List of 100 class names.

        Raises:
            RuntimeError: If dataset has not been loaded yet.
        """
        if self.train_dataset is None:
            raise RuntimeError("Must call setup() before accessing class names")

        return self.train_dataset.classes


def calculate_dataset_statistics(
    data_dir: str = "./data",
    num_workers: int = 4,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """
    Calculate mean and standard deviation for CIFAR100 dataset.

    Args:
        data_dir: Directory containing the dataset.
        num_workers: Number of workers for data loading.

    Returns:
        Tuple of (mean, std) where each is (R, G, B) tuple.
    """
    # Load dataset without normalization
    transform = transforms.Compose([transforms.ToTensor()])
    dataset = datasets.CIFAR100(
        root=data_dir,
        train=True,
        download=True,
        transform=transform,
    )
    loader = DataLoader(
        dataset,
        batch_size=256,
        shuffle=False,
        num_workers=num_workers,
    )

    # Calculate mean
    mean = torch.zeros(3)
    std = torch.zeros(3)
    total_samples = 0

    print("Calculating dataset statistics...")
    for images, _ in loader:
        batch_samples = images.size(0)
        images = images.view(batch_samples, images.size(1), -1)
        mean += images.mean(2).sum(0)
        std += images.std(2).sum(0)
        total_samples += batch_samples

    mean /= total_samples
    std /= total_samples

    return tuple(mean.tolist()), tuple(std.tolist())
