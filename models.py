from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """
    Simple CNN architecture for CIFAR100 classification.

    Attributes:
        conv1 (nn.Conv2d): First convolutional layer.
        bn1 (nn.BatchNorm2d): First batch normalization.
        conv2 (nn.Conv2d): Second convolutional layer.
        bn2 (nn.BatchNorm2d): Second batch normalization.
        conv3 (nn.Conv2d): Third convolutional layer.
        bn3 (nn.BatchNorm2d): Third batch normalization.
        fc1 (nn.Linear): First fully connected layer.
        dropout (nn.Dropout): Dropout for regularization.
        fc2 (nn.Linear): Final classification layer.
    """

    def __init__(self, num_classes: int = 100) -> None:
        """
        Initialize SimpleCNN model.

        Args:
            num_classes: Number of output classes (default: 100 for CIFAR100).
        """
        super(SimpleCNN, self).__init__()

        # First convolutional block
        # Input: 32x32x3, Output: 16x16x64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)

        # Second convolutional block
        # Input: 16x16x64, Output: 8x8x128
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)

        # Third convolutional block
        # Input: 8x8x128, Output: 4x4x256
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)

        # Fully connected layers
        # After 3 max pools: 32 -> 16 -> 8 -> 4
        self.fc1 = nn.Linear(256 * 4 * 4, 512)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.

        Args:
            x: Input tensor of shape (batch_size, 3, 32, 32).

        Returns:
            Logits tensor of shape (batch_size, num_classes).
        """
        # Conv block 1: conv -> bn -> relu -> maxpool
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)  # 32x32 -> 16x16

        # Conv block 2: conv -> bn -> relu -> maxpool
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)  # 16x16 -> 8x8

        # Conv block 3: conv -> bn -> relu -> maxpool
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)  # 8x8 -> 4x4

        # Flatten and fully connected layers
        x = x.view(x.size(0), -1)  # Flatten to (batch_size, 256*4*4)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x


class TinyCNN(nn.Module):
    """
    Even smaller CNN for very fast training and testing.

    Attributes:
        conv1 (nn.Conv2d): First convolutional layer.
        bn1 (nn.BatchNorm2d): First batch normalization.
        conv2 (nn.Conv2d): Second convolutional layer.
        bn2 (nn.BatchNorm2d): Second batch normalization.
        conv3 (nn.Conv2d): Third convolutional layer.
        bn3 (nn.BatchNorm2d): Third batch normalization.
        fc1 (nn.Linear): First fully connected layer.
        dropout (nn.Dropout): Dropout for regularization.
        fc2 (nn.Linear): Final classification layer.
    """

    def __init__(self, num_classes: int = 100) -> None:
        """
        Initialize TinyCNN model.

        Args:
            num_classes: Number of output classes (default: 100 for CIFAR100).
        """
        super(TinyCNN, self).__init__()

        # Convolutional layers with smaller channel sizes
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        # Fully connected layers
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.

        Args:
            x: Input tensor of shape (batch_size, 3, 32, 32).

        Returns:
            Logits tensor of shape (batch_size, num_classes).
        """
        # Conv block 1
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)  # 32x32 -> 16x16

        # Conv block 2
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)  # 16x16 -> 8x8

        # Conv block 3
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.max_pool2d(x, 2)  # 8x8 -> 4x4

        # Flatten and FC layers
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x


def get_model(model_name: str, num_classes: int = 100) -> nn.Module:
    """
    Factory function to get model by name.

    Args:
        model_name: Name of the model ('simplecnn' or 'tinycnn').
        num_classes: Number of output classes.

    Returns:
        Model instance.

    Raises:
        ValueError: If model_name is not supported.
    """
    models = {
        "simplecnn": SimpleCNN,
        "tinycnn": TinyCNN,
    }

    if model_name.lower() not in models:
        raise ValueError(
            f"Model '{model_name}' not supported. "
            f"Available models: {list(models.keys())}"
        )

    return models[model_name.lower()](num_classes=num_classes)
