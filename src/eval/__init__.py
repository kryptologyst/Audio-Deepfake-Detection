"""Evaluation utilities for deepfake detection models."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional, List, Tuple
import logging
import numpy as np
from pathlib import Path
import json
import matplotlib.pyplot as plt
import seaborn as sns

from ..utils import get_device
from ..metrics import DeepfakeDetectionMetrics, compute_metrics

logger = logging.getLogger(__name__)


class Evaluator:
    """Evaluator class for deepfake detection models."""
    
    def __init__(
        self,
        model: nn.Module,
        test_loader: DataLoader,
        device: Optional[torch.device] = None,
    ):
        """Initialize evaluator.
        
        Args:
            model: Model to evaluate
            test_loader: Test data loader
            device: Device to use for evaluation
        """
        self.model = model
        self.test_loader = test_loader
        self.device = device or get_device()
        
        # Move model to device
        self.model.to(self.device)
        self.model.eval()
        
        # Initialize metrics
        self.metrics = DeepfakeDetectionMetrics()
        
    def evaluate(self) -> Dict[str, Any]:
        """Evaluate the model on test set.
        
        Returns:
            Dictionary of evaluation metrics
        """
        logger.info("Starting evaluation...")
        
        self.metrics.reset()
        
        with torch.no_grad():
            for batch_idx, (data, targets) in enumerate(self.test_loader):
                data, targets = data.to(self.device), targets.to(self.device)
                
                # Forward pass
                outputs = self.model(data)
                
                # Get predictions and probabilities
                predictions = torch.argmax(outputs, dim=1)
                probabilities = torch.softmax(outputs, dim=1)
                
                # Update metrics
                self.metrics.update(predictions, targets, probabilities)
                
                # Log progress
                if batch_idx % 10 == 0:
                    logger.info(f"Evaluated {batch_idx * len(data)} samples")
        
        # Compute final metrics
        results = self.metrics.compute_detailed_metrics()
        
        logger.info("Evaluation completed")
        logger.info(f"Test Accuracy: {results['accuracy']:.4f}")
        logger.info(f"Test F1-Score: {results['f1_score']:.4f}")
        logger.info(f"Test ROC-AUC: {results['roc_auc']:.4f}")
        logger.info(f"Test EER: {results['eer']:.4f}")
        
        return results
    
    def evaluate_with_confidence(self) -> Dict[str, Any]:
        """Evaluate model with confidence analysis.
        
        Returns:
            Dictionary of evaluation metrics with confidence analysis
        """
        logger.info("Starting evaluation with confidence analysis...")
        
        self.metrics.reset()
        all_embeddings = []
        
        with torch.no_grad():
            for batch_idx, (data, targets) in enumerate(self.test_loader):
                data, targets = data.to(self.device), targets.to(self.device)
                
                # Forward pass
                outputs = self.model(data)
                
                # Get predictions and probabilities
                predictions = torch.argmax(outputs, dim=1)
                probabilities = torch.softmax(outputs, dim=1)
                
                # Get confidence scores (max probability)
                confidence_scores = torch.max(probabilities, dim=1)[0]
                
                # Get embeddings if available
                if hasattr(self.model, 'get_embeddings'):
                    embeddings = self.model.get_embeddings(data)
                    all_embeddings.append(embeddings.cpu().numpy())
                
                # Update metrics
                self.metrics.update(predictions, targets, probabilities, confidence_scores)
                
                # Log progress
                if batch_idx % 10 == 0:
                    logger.info(f"Evaluated {batch_idx * len(data)} samples")
        
        # Compute final metrics
        results = self.metrics.compute_detailed_metrics()
        
        # Add embedding analysis if available
        if all_embeddings:
            all_embeddings = np.concatenate(all_embeddings, axis=0)
            results['embeddings'] = all_embeddings
        
        logger.info("Evaluation with confidence analysis completed")
        
        return results
    
    def generate_predictions(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate predictions for all test samples.
        
        Returns:
            Tuple of (predictions, targets, probabilities)
        """
        all_predictions = []
        all_targets = []
        all_probabilities = []
        
        with torch.no_grad():
            for data, targets in self.test_loader:
                data, targets = data.to(self.device), targets.to(self.device)
                
                # Forward pass
                outputs = self.model(data)
                
                # Get predictions and probabilities
                predictions = torch.argmax(outputs, dim=1)
                probabilities = torch.softmax(outputs, dim=1)
                
                all_predictions.append(predictions.cpu().numpy())
                all_targets.append(targets.cpu().numpy())
                all_probabilities.append(probabilities.cpu().numpy())
        
        return (
            np.concatenate(all_predictions),
            np.concatenate(all_targets),
            np.concatenate(all_probabilities)
        )
    
    def save_results(self, results: Dict[str, Any], output_dir: str) -> None:
        """Save evaluation results.
        
        Args:
            results: Evaluation results
            output_dir: Output directory
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save metrics as JSON
        metrics_to_save = {k: v for k, v in results.items() 
                          if not isinstance(v, (np.ndarray, dict)) or k in ['roc_curve', 'pr_curve']}
        
        with open(output_path / 'evaluation_metrics.json', 'w') as f:
            json.dump(metrics_to_save, f, indent=2, default=str)
        
        # Save confusion matrix
        if 'confusion_matrix' in results:
            self._plot_confusion_matrix(
                results['confusion_matrix'],
                output_path / 'confusion_matrix.png'
            )
        
        # Save ROC curve
        if 'roc_curve' in results:
            self._plot_roc_curve(
                results['roc_curve'],
                output_path / 'roc_curve.png'
            )
        
        # Save precision-recall curve
        if 'pr_curve' in results:
            self._plot_pr_curve(
                results['pr_curve'],
                output_path / 'pr_curve.png'
            )
        
        logger.info(f"Results saved to {output_path}")
    
    def _plot_confusion_matrix(self, cm: np.ndarray, filepath: Path) -> None:
        """Plot confusion matrix.
        
        Args:
            cm: Confusion matrix
            filepath: Output file path
        """
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Real', 'Fake'],
                   yticklabels=['Real', 'Fake'])
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_roc_curve(self, roc_data: Dict[str, np.ndarray], filepath: Path) -> None:
        """Plot ROC curve.
        
        Args:
            roc_data: ROC curve data
            filepath: Output file path
        """
        plt.figure(figsize=(8, 6))
        plt.plot(roc_data['fpr'], roc_data['tpr'], linewidth=2)
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1)
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_pr_curve(self, pr_data: Dict[str, np.ndarray], filepath: Path) -> None:
        """Plot precision-recall curve.
        
        Args:
            pr_data: Precision-recall curve data
            filepath: Output file path
        """
        plt.figure(figsize=(8, 6))
        plt.plot(pr_data['recall'], pr_data['precision'], linewidth=2)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: Optional[torch.device] = None,
    save_results: bool = False,
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate a model on test set.
    
    Args:
        model: Model to evaluate
        test_loader: Test data loader
        device: Device to use for evaluation
        save_results: Whether to save results
        output_dir: Output directory for results
        
    Returns:
        Evaluation results
    """
    evaluator = Evaluator(model, test_loader, device)
    results = evaluator.evaluate()
    
    if save_results and output_dir:
        evaluator.save_results(results, output_dir)
    
    return results


def create_leaderboard(results: List[Dict[str, Any]], model_names: List[str]) -> Dict[str, Any]:
    """Create a leaderboard from multiple model results.
    
    Args:
        results: List of evaluation results
        model_names: List of model names
        
    Returns:
        Leaderboard data
    """
    leaderboard = {}
    
    for i, (result, name) in enumerate(zip(results, model_names)):
        leaderboard[name] = {
            'rank': i + 1,
            'accuracy': result['accuracy'],
            'precision': result['precision'],
            'recall': result['recall'],
            'f1_score': result['f1_score'],
            'roc_auc': result['roc_auc'],
            'eer': result['eer'],
        }
    
    # Sort by F1 score
    sorted_models = sorted(
        leaderboard.items(),
        key=lambda x: x[1]['f1_score'],
        reverse=True
    )
    
    # Update ranks
    for i, (name, metrics) in enumerate(sorted_models):
        leaderboard[name]['rank'] = i + 1
    
    return leaderboard


def save_leaderboard(leaderboard: Dict[str, Any], output_path: str) -> None:
    """Save leaderboard to file.
    
    Args:
        leaderboard: Leaderboard data
        output_path: Output file path
    """
    with open(output_path, 'w') as f:
        json.dump(leaderboard, f, indent=2)
    
    logger.info(f"Leaderboard saved to {output_path}")
