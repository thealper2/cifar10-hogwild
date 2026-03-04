import typer
from typing import Optional
from typing_extensions import Annotated
from pathlib import Path
import torch
import torch.multiprocessing as mp
import os

# Import project modules
from models import get_model
from data import CIFAR100DataModule
from trainer import HOGWILDTrainer
from evaluator import ModelEvaluator
from utils import (
    set_seed,
    get_device,
    print_model_summary,
    create_experiment_directory,
    save_config,
    MetricsTracker,
)

# Initialize Typer app
app = typer.Typer(
    help="HOGWILD! Parallel SGD for CIFAR100 Classification", add_completion=False
)


def validate_positive_int(value: int, name: str) -> int:
    """
    Validate that an integer is positive.

    Args:
        value: Value to validate.
        name: Parameter name for error messages.

    Returns:
        Validated value.

    Raises:
        typer.BadParameter: If value is not positive.
    """
    if value <= 0:
        raise typer.BadParameter(f"{name} must be positive, got {value}")
    return value


def validate_positive_float(value: float, name: str) -> float:
    """
    Validate that a float is positive.

    Args:
        value: Value to validate.
        name: Parameter name for error messages.

    Returns:
        Validated value.

    Raises:
        typer.BadParameter: If value is not positive.
    """
    if value <= 0:
        raise typer.BadParameter(f"{name} must be positive, got {value}")
    return value


def validate_range_float(
    value: float, name: str, min_val: float, max_val: float
) -> float:
    """
    Validate that a float is within a specific range.

    Args:
        value: Value to validate.
        name: Parameter name for error messages.
        min_val: Minimum allowed value.
        max_val: Maximum allowed value.

    Returns:
        Validated value.

    Raises:
        typer.BadParameter: If value is out of range.
    """
    if not (min_val <= value <= max_val):
        raise typer.BadParameter(
            f"{name} must be between {min_val} and {max_val}, got {value}"
        )
    return value


@app.command()
def train(
    # Model configuration
    model_name: Annotated[
        str,
        typer.Option("--model", "-m", help="Model architecture (simplecnn or tinycnn)"),
    ] = "tinycnn",
    # Data configuration
    data_dir: Annotated[
        str, typer.Option("--data-dir", "-d", help="Directory for CIFAR100 dataset")
    ] = "./data",
    batch_size: Annotated[
        int, typer.Option("--batch-size", "-b", help="Training batch size per worker")
    ] = 128,
    num_workers: Annotated[
        int,
        typer.Option(
            "--num-workers", help="Number of data loading workers per process"
        ),
    ] = 2,
    # HOGWILD configuration
    num_processes: Annotated[
        int,
        typer.Option(
            "--num-processes", "-p", help="Number of parallel training processes"
        ),
    ] = 4,
    # Training hyperparameters
    epochs: Annotated[
        int, typer.Option("--epochs", "-e", help="Number of training epochs")
    ] = 10,
    lr: Annotated[
        float, typer.Option("--lr", help="Learning rate for SGD optimizer")
    ] = 0.1,
    momentum: Annotated[
        float, typer.Option("--momentum", help="Momentum factor for SGD (0-1)")
    ] = 0.9,
    weight_decay: Annotated[
        float, typer.Option("--weight-decay", help="Weight decay (L2 regularization)")
    ] = 5e-4,
    # Experiment configuration
    seed: Annotated[
        int, typer.Option("--seed", help="Random seed for reproducibility")
    ] = 42,
    output_dir: Annotated[
        str, typer.Option("--output-dir", "-o", help="Directory for saving outputs")
    ] = "./experiments",
    save_checkpoint: Annotated[
        bool,
        typer.Option(
            "--save-checkpoint/--no-save-checkpoint",
            help="Save model checkpoint after training",
        ),
    ] = True,
    evaluate: Annotated[
        bool,
        typer.Option(
            "--evaluate/--no-evaluate", help="Evaluate model on test set after training"
        ),
    ] = True,
) -> None:
    """
    Train a model on CIFAR100 using HOGWILD parallel SGD.

    This command trains a ResNet model on the CIFAR100 dataset using the
    HOGWILD algorithm, which allows multiple processes to update model
    parameters asynchronously without locks.

    Example:
        $ python main.py train --model resnet18 --epochs 50 --num-processes 4
    """
    try:
        # Validate parameters
        validate_positive_int(batch_size, "batch_size")
        validate_positive_int(num_workers, "num_workers")
        validate_positive_int(num_processes, "num_processes")
        validate_positive_int(epochs, "epochs")
        validate_positive_float(lr, "learning rate")
        validate_range_float(momentum, "momentum", 0.0, 1.0)
        validate_positive_float(weight_decay, "weight_decay")

        # Set multiprocessing start method (required for HOGWILD)
        mp.set_start_method("spawn", force=True)

        # Print banner
        print("\n" + "=" * 70)
        print(" " * 15 + "HOGWILD CIFAR100 Training")
        print("=" * 70 + "\n")

        # Set random seed
        set_seed(seed)

        # Create experiment directory
        exp_dir = create_experiment_directory(output_dir)

        # Save configuration
        config = {
            "model_name": model_name,
            "data_dir": data_dir,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "num_processes": num_processes,
            "epochs": epochs,
            "lr": lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
            "seed": seed,
        }
        save_config(config, os.path.join(exp_dir, "config.json"))

        # Initialize data module
        print("Loading CIFAR100 dataset...")
        data_module = CIFAR100DataModule(
            data_dir=data_dir, batch_size=batch_size, num_workers=num_workers
        )
        data_module.setup(download=True)

        # Create model
        print(f"\nInitializing {model_name} model...")
        model = get_model(model_name, num_classes=100)
        print_model_summary(model)

        # Initialize trainer
        trainer = HOGWILDTrainer(
            model=model,
            num_processes=num_processes,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
        )

        # Get data loaders
        train_loader = data_module.train_dataloader()

        # Train model
        print("Starting training...\n")
        history = trainer.train(train_loader=train_loader, epochs=epochs)

        # Save training metrics
        metrics_tracker = MetricsTracker()
        for epoch, (loss, acc) in enumerate(zip(history["loss"], history["accuracy"])):
            metrics_tracker.update("train_loss", loss)
            metrics_tracker.update("train_accuracy", acc)

        metrics_path = os.path.join(exp_dir, "logs", "training_metrics.json")
        metrics_tracker.save_to_file(metrics_path)

        # Save checkpoint
        if save_checkpoint:
            checkpoint_path = os.path.join(exp_dir, "checkpoints", "final_model.pt")
            trainer.save_checkpoint(
                filepath=checkpoint_path,
                epoch=epochs,
                additional_info={
                    "train_accuracy": history["accuracy"][-1],
                    "train_loss": history["loss"][-1],
                    "config": config,
                },
            )

        # Evaluate on test set
        if evaluate:
            print("\nEvaluating on test set...")
            test_loader = data_module.test_dataloader()

            # Use CPU for evaluation (consistent with HOGWILD training)
            device = torch.device("cpu")
            evaluator = ModelEvaluator(model, device, num_classes=100)

            test_metrics = evaluator.evaluate(test_loader, verbose=True)

            # Save test metrics
            test_metrics_path = os.path.join(exp_dir, "logs", "test_metrics.json")
            save_config(test_metrics, test_metrics_path)

            # Print per-class report
            class_names = data_module.get_class_names()
            evaluator.print_per_class_report(test_loader, class_names, top_n=10)

        print(f"\n{'=' * 70}")
        print(f"Training completed successfully!")
        print(f"Experiment directory: {exp_dir}")
        print(f"{'=' * 70}\n")

    except Exception as e:
        typer.echo(f"\n❌ Error: {str(e)}", err=True)
        raise typer.Exit(code=1)


@app.command()
def evaluate_model(
    checkpoint_path: Annotated[
        str, typer.Argument(help="Path to model checkpoint file")
    ],
    model_name: Annotated[
        str,
        typer.Option("--model", "-m", help="Model architecture (simplecnn or tinycnn)"),
    ] = "simplecnn",
    data_dir: Annotated[
        str, typer.Option("--data-dir", "-d", help="Directory for CIFAR100 dataset")
    ] = "./data",
    batch_size: Annotated[
        int, typer.Option("--batch-size", "-b", help="Batch size for evaluation")
    ] = 256,
    num_workers: Annotated[
        int, typer.Option("--num-workers", help="Number of data loading workers")
    ] = 4,
    use_cuda: Annotated[
        bool, typer.Option("--cuda/--cpu", help="Use CUDA for evaluation if available")
    ] = False,
) -> None:
    """
    Evaluate a trained model on CIFAR100 test set.

    Loads a saved checkpoint and evaluates it on the test set,
    providing detailed metrics and per-class performance analysis.

    Example:
        $ python main.py evaluate-model ./checkpoints/final_model.pt --model resnet18
    """
    try:
        # Validate checkpoint path
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        validate_positive_int(batch_size, "batch_size")
        validate_positive_int(num_workers, "num_workers")

        print("\n" + "=" * 70)
        print(" " * 20 + "Model Evaluation")
        print("=" * 70 + "\n")

        # Load data
        print("Loading CIFAR100 test set...")
        data_module = CIFAR100DataModule(
            data_dir=data_dir, test_batch_size=batch_size, num_workers=num_workers
        )
        data_module.setup(download=True)
        test_loader = data_module.test_dataloader()

        # Create model
        print(f"Initializing {model_name} model...")
        model = get_model(model_name, num_classes=100)

        # Load checkpoint
        print(f"Loading checkpoint from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(checkpoint["model_state_dict"])

        # Get device
        device = get_device(use_cuda)

        # Create evaluator
        evaluator = ModelEvaluator(model, device, num_classes=100)

        # Evaluate
        print("\nEvaluating model...\n")
        metrics = evaluator.evaluate(test_loader, verbose=True)

        # Per-class analysis
        class_names = data_module.get_class_names()
        evaluator.print_per_class_report(test_loader, class_names, top_n=10)

        print("✓ Evaluation completed successfully!\n")

    except Exception as e:
        typer.echo(f"\n❌ Error: {str(e)}", err=True)
        raise typer.Exit(code=1)


@app.command()
def info() -> None:
    """
    Display information about the HOGWILD algorithm and project.

    Provides details about HOGWILD, CIFAR100 dataset, and available models.
    """
    info_text = """
╔══════════════════════════════════════════════════════════════════════╗
║                 HOGWILD! CIFAR100 Classification                     ║
╚══════════════════════════════════════════════════════════════════════╝

ABOUT HOGWILD
─────────────
HOGWILD! is a lock-free parallel stochastic gradient descent algorithm
that allows multiple CPU threads to update model parameters asynchronously
without locks. Despite the apparent race conditions, it achieves near-linear
speedup on sparse learning problems.

Reference: Recht et al. "HOGWILD!: A Lock-Free Approach to Parallelizing
           Stochastic Gradient Descent" (NIPS 2011)

CIFAR100 DATASET
────────────────
• 100 classes (fine-grained classification)
• 600 images per class (500 train, 100 test)
• 32×32 color images
• Total: 50,000 training + 10,000 test images

AVAILABLE MODELS
────────────────
• simplecnn: Simple CNN (2.8M parameters) - Fast training on CPU
• tinycnn: Tiny CNN (600K parameters) - Very fast, for quick testing

USAGE EXAMPLES
──────────────
# Train with default settings
$ python main.py train

# Train TinyCNN for 50 epochs with 8 processes
$ python main.py train --model tinycnn --epochs 50 --num-processes 8

# Evaluate a trained model
$ python main.py evaluate-model ./checkpoints/final_model.pt

# Get help on any command
$ python main.py train --help

For more information, visit the project repository.
"""
    print(info_text)


if __name__ == "__main__":
    app()
