#!/usr/bin/env python3
"""Evaluation script for audio deepfake detection."""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, Any

import torch
from omegaconf import OmegaConf

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.data import AudioDataset, create_data_loader
from src.models import create_model
from src.eval import Evaluator, evaluate_model, create_leaderboard, save_leaderboard
from src.utils import get_device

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


def load_model(checkpoint_path: str, config: Dict[str, Any], device: torch.device) -> torch.nn.Module:
    """Load trained model from checkpoint.
    
    Args:
        checkpoint_path: Path to model checkpoint
        config: Configuration dictionary
        device: Device to load model on
        
    Returns:
        Loaded model
    """
    # Create model
    model = create_model(
        config['model']['name'],
        **config['model']
    )
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    logger.info(f"Loaded model from {checkpoint_path}")
    return model


def prepare_test_data(data_dir: str, config: Dict[str, Any]) -> torch.utils.data.DataLoader:
    """Prepare test data.
    
    Args:
        data_dir: Data directory
        config: Configuration dictionary
        
    Returns:
        Test data loader
    """
    data_path = Path(data_dir)
    meta_file = data_path / "meta.csv"
    
    if not meta_file.exists():
        raise FileNotFoundError(f"Metadata file not found: {meta_file}")
    
    # Create test dataset
    test_dataset = AudioDataset(
        data_dir=data_dir,
        meta_file=str(meta_file),
        sample_rate=config['data']['sample_rate'],
        max_duration=config['data']['max_duration'],
        feature_type=config['data']['feature_type'],
        split='test',
    )
    
    # Create test data loader
    test_loader = create_data_loader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=4,
    )
    
    logger.info(f"Test samples: {len(test_dataset)}")
    return test_loader


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description='Evaluate audio deepfake detection model')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                       help='Path to configuration file')
    parser.add_argument('--data-dir', type=str, default='data',
                       help='Path to data directory')
    parser.add_argument('--output-dir', type=str, default='assets',
                       help='Path to output directory')
    parser.add_argument('--save-results', action='store_true',
                       help='Save detailed results')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    logger.info(f"Loaded configuration from {args.config}")
    
    # Get device
    device = get_device()
    logger.info(f"Using device: {device}")
    
    # Load model
    model = load_model(args.checkpoint, config, device)
    
    # Prepare test data
    test_loader = prepare_test_data(args.data_dir, config)
    
    # Create evaluator
    evaluator = Evaluator(model, test_loader, device)
    
    # Evaluate model
    results = evaluator.evaluate()
    
    # Print results
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall: {results['recall']:.4f}")
    print(f"F1-Score: {results['f1_score']:.4f}")
    print(f"ROC-AUC: {results['roc_auc']:.4f}")
    print(f"EER: {results['eer']:.4f}")
    print("="*50)
    
    # Print per-class metrics
    print("\nPer-class metrics:")
    print(f"Real - Precision: {results['precision_real']:.4f}, Recall: {results['recall_real']:.4f}, F1: {results['f1_real']:.4f}")
    print(f"Fake - Precision: {results['precision_fake']:.4f}, Recall: {results['recall_fake']:.4f}, F1: {results['f1_fake']:.4f}")
    
    # Print confusion matrix
    print(f"\nConfusion Matrix:")
    print(f"Real: {results['confusion_matrix'][0]}")
    print(f"Fake: {results['confusion_matrix'][1]}")
    
    # Save results if requested
    if args.save_results:
        output_path = Path(args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        evaluator.save_results(results, str(output_path))
        
        # Save leaderboard
        leaderboard = create_leaderboard([results], [config['model']['name']])
        save_leaderboard(leaderboard, output_path / 'leaderboard.json')
        
        logger.info(f"Results saved to {output_path}")
    
    logger.info("Evaluation completed successfully!")


if __name__ == '__main__':
    main()
