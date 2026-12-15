from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, losses
from sentence_transformers.evaluation import (
    EmbeddingSimilarityEvaluator
)
import torch
from datasets import Dataset
from datasets import load_from_disk
from dataclasses import dataclass

def load_model(model_path: str):
    model = SentenceTransformer(model_path, local_files_only=True, device=device)

    return model


def _load_datasets(input_dir):
    train_dataset = load_from_disk(
        f"{input_dir}/train"
    )
    val_dataset = load_from_disk(
        f"{input_dir}/validation"
    )

    return train_dataset, val_dataset

@dataclass
class CoSENTTrainingConfig:
    """
    Config class for specifying parameters for CoSENT model training
    """
    output_dir: str
    epochs: int = 2
    batch_size: int = 32
    per_device_train_batch_size: 16
    learning_rate: float = 1e-5
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0,
    weight_decay: float = 0.01,


def _train_model(
    input_dir,
    train_dataset,
    val_dataset,
    config: CoSENTTrainingConfig,
):
    # Load pretrained TSDAE model
    model = SentenceTransformer(input_dir)

    # Initialize CoSENT loss
    loss = CoSENTLoss(model)

    # Training configuration
    args = _build_training_args(
        config.output_dir,
        config.epochs,
        config.batch_size,
        config.learning_rate,
        config.warmup_ratio,
        config.max_grad_norm,
        config.weight_decay,
    )

    # Initialize trainer
    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        loss=loss,
    )

    # Train
    train_result = trainer.train()

    # Evaluate
    eval_metrics = trainer.evaluate()

    # Log metrics
    print(f"Training metrics: {train_result.metrics}")
    print(f"Validation metrics: {eval_metrics}")

    if "eval_loss" in eval_metrics:
        print(f"Validation loss: {eval_metrics['eval_loss']:.6f}")

    # Save final model
    model.save_pretrained(
        str(Path(config.output_dir) / "final")
    )

    return model, eval_metrics