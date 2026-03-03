#!/usr/bin/env python3
"""Training script for audio deepfake detection."""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, Any

import torch
from omegaconf import OmegaConf

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.data import AudioDataset, create_data_loader, generate_synthetic_dataset
from src.models import create_model
from src.train import Trainer
from src.utils import set_seed, get_device

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    config = OmegaConf.load(config_path)
    return OmegaConf.to_container(config, resolve=True)


def prepare_data(data_dir: str, config: Dict[str, Any]) -> tuple:
    """Prepare training and validation data.
    
    Args:
        data_dir: Data directory
        config: Configuration dictionary
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    data_path = Path(data_dir)
    meta_file = data_path / "meta.csv"
    
    # Generate synthetic data if no real data exists
    if not meta_file.exists():
        logger.info("No metadata found, generating synthetic dataset...")
        generate_synthetic_dataset(
            output_dir=data_dir,
            num_real=config['data'].get('num_real_samples', 200),
            num_fake=config['data'].get('num_fake_samples', 200),
            duration=config['data'].get('max_duration', 10.0),
            sample_rate=config['data'].get('sample_rate', 16000),
        )
    
    # Create datasets
    train_dataset = AudioDataset(
        data_dir=data_dir,
        meta_file=str(meta_file),
        sample_rate=config['data']['sample_rate'],
        max_duration=config['data']['max_duration'],
        feature_type=config['data']['feature_type'],
        split='train',
    )
    
    val_dataset = AudioDataset(
        data_dir=data_dir,
        meta_file=str(meta_file),
        sample_rate=config['data']['sample_rate'],
        max_duration=config['data']['max_duration'],
        feature_type=config['data']['feature_type'],
        split='val',
    )
    
    test_dataset = AudioDataset(
        data_dir=data_dir,
        meta_file=str(meta_file),
        sample_rate=config['data']['sample_rate'],
        max_duration=config['data']['max_duration'],
        feature_type=config['data']['feature_type'],
        split='test',
    )
    
    # Create data loaders
    train_loader = create_data_loader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=4,
    )
    
    val_loader = create_data_loader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=4,
    )
    
    test_loader = create_data_loader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=4,
    )
    
    logger.info(f"Training samples: {len(train_dataset)}")
    logger.info(f"Validation samples: {len(val_dataset)}")
    logger.info(f"Test samples: {len(test_dataset)}")
    
    return train_loader, val_loader, test_loader


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train audio deepfake detection model')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                       help='Path to configuration file')
    parser.add_argument('--data-dir', type=str, default='data',
                       help='Path to data directory')
    parser.add_argument('--output-dir', type=str, default='checkpoints',
                       help='Path to output directory')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    args = parser.parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Load configuration
    config = load_config(args.config)
    logger.info(f"Loaded configuration from {args.config}")
    
    # Get device
    device = get_device()
    logger.info(f"Using device: {device}")
    
    # Prepare data
    train_loader, val_loader, test_loader = prepare_data(args.data_dir, config)
    
    # Create model
    model = create_model(
        config['model']['name'],
        **config['model']
    )
    logger.info(f"Created {config['model']['name']} model")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config['training'],
        device=device,
    )
    
    # Resume from checkpoint if provided
    if args.resume:
        trainer.load_checkpoint(Path(args.resume))
        logger.info(f"Resumed training from {args.resume}")
    
    # Create output directory
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Train model
    history = trainer.train(
        max_epochs=config['training']['max_epochs'],
        checkpoint_dir=str(output_path),
    )
    
    # Save training history
    import json
    with open(output_path / 'training_history.json', 'w') as f:
        json.dump(history, f, indent=2, default=str)
    
    logger.info("Training completed successfully!")
    logger.info(f"Best validation score: {trainer.best_val_score:.4f}")
    logger.info(f"Results saved to {output_path}")


if __name__ == '__main__':
    main()
