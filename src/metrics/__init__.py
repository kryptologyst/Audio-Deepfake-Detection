"""Evaluation metrics for deepfake detection."""

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
)
from typing import Dict, List, Optional, Tuple, Any
import logging

logger = logging.getLogger(__name__)


class MetricsCalculator:
    """Calculate various evaluation metrics for deepfake detection."""
    
    def __init__(self, num_classes: int = 2):
        """Initialize metrics calculator.
        
        Args:
            num_classes: Number of classes
        """
        self.num_classes = num_classes
        self.reset()
    
    def reset(self) -> None:
        """Reset all accumulated metrics."""
        self.predictions = []
        self.targets = []
        self.probabilities = []
    
    def update(self, predictions: torch.Tensor, targets: torch.Tensor, probabilities: Optional[torch.Tensor] = None) -> None:
        """Update metrics with new batch.
        
        Args:
            predictions: Predicted class labels
            targets: Ground truth labels
            probabilities: Predicted probabilities (optional)
        """
        self.predictions.extend(predictions.cpu().numpy())
        self.targets.extend(targets.cpu().numpy())
        
        if probabilities is not None:
            self.probabilities.extend(probabilities.cpu().numpy())
    
    def compute(self) -> Dict[str, float]:
        """Compute all metrics.
        
        Returns:
            Dictionary of computed metrics
        """
        predictions = np.array(self.predictions)
        targets = np.array(self.targets)
        
        metrics = {}
        
        # Basic classification metrics
        metrics['accuracy'] = accuracy_score(targets, predictions)
        metrics['precision'] = precision_score(targets, predictions, average='weighted', zero_division=0)
        metrics['recall'] = recall_score(targets, predictions, average='weighted', zero_division=0)
        metrics['f1_score'] = f1_score(targets, predictions, average='weighted', zero_division=0)
        
        # Per-class metrics
        metrics['precision_real'] = precision_score(targets, predictions, pos_label=0, zero_division=0)
        metrics['precision_fake'] = precision_score(targets, predictions, pos_label=1, zero_division=0)
        metrics['recall_real'] = recall_score(targets, predictions, pos_label=0, zero_division=0)
        metrics['recall_fake'] = recall_score(targets, predictions, pos_label=1, zero_division=0)
        metrics['f1_real'] = f1_score(targets, predictions, pos_label=0, zero_division=0)
        metrics['f1_fake'] = f1_score(targets, predictions, pos_label=1, zero_division=0)
        
        # ROC-AUC if probabilities are available
        if len(self.probabilities) > 0:
            probabilities = np.array(self.probabilities)
            if probabilities.ndim > 1 and probabilities.shape[1] > 1:
                # Multi-class probabilities
                metrics['roc_auc'] = roc_auc_score(targets, probabilities, multi_class='ovr', average='weighted')
            else:
                # Binary probabilities
                metrics['roc_auc'] = roc_auc_score(targets, probabilities.flatten())
        
        # Equal Error Rate (EER) for biometric applications
        if len(self.probabilities) > 0:
            metrics['eer'] = self._compute_eer(targets, probabilities.flatten())
        
        return metrics
    
    def _compute_eer(self, targets: np.ndarray, probabilities: np.ndarray) -> float:
        """Compute Equal Error Rate.
        
        Args:
            targets: Ground truth labels
            probabilities: Predicted probabilities
            
        Returns:
            Equal Error Rate
        """
        fpr, tpr, thresholds = roc_curve(targets, probabilities)
        fnr = 1 - tpr
        
        # Find threshold where FPR = FNR
        eer_threshold = thresholds[np.nanargmin(np.absolute((fnr - fpr)))]
        eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
        
        return eer
    
    def get_confusion_matrix(self) -> np.ndarray:
        """Get confusion matrix.
        
        Returns:
            Confusion matrix
        """
        return confusion_matrix(self.targets, self.predictions)
    
    def get_classification_report(self) -> str:
        """Get detailed classification report.
        
        Returns:
            Classification report string
        """
        return classification_report(
            self.targets,
            self.predictions,
            target_names=['Real', 'Fake'],
            digits=4
        )


class DeepfakeDetectionMetrics:
    """Specialized metrics for deepfake detection evaluation."""
    
    def __init__(self):
        """Initialize deepfake detection metrics."""
        self.reset()
    
    def reset(self) -> None:
        """Reset all metrics."""
        self.all_predictions = []
        self.all_targets = []
        self.all_probabilities = []
        self.all_confidence_scores = []
    
    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        probabilities: torch.Tensor,
        confidence_scores: Optional[torch.Tensor] = None,
    ) -> None:
        """Update metrics with new batch.
        
        Args:
            predictions: Predicted class labels
            targets: Ground truth labels
            probabilities: Predicted probabilities
            confidence_scores: Confidence scores (optional)
        """
        self.all_predictions.extend(predictions.cpu().numpy())
        self.all_targets.extend(targets.cpu().numpy())
        self.all_probabilities.extend(probabilities.cpu().numpy())
        
        if confidence_scores is not None:
            self.all_confidence_scores.extend(confidence_scores.cpu().numpy())
    
    def compute_detailed_metrics(self) -> Dict[str, Any]:
        """Compute detailed metrics for deepfake detection.
        
        Returns:
            Dictionary of detailed metrics
        """
        predictions = np.array(self.all_predictions)
        targets = np.array(self.all_targets)
        probabilities = np.array(self.all_probabilities)
        
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = accuracy_score(targets, predictions)
        metrics['precision'] = precision_score(targets, predictions, average='weighted', zero_division=0)
        metrics['recall'] = recall_score(targets, predictions, average='weighted', zero_division=0)
        metrics['f1_score'] = f1_score(targets, predictions, average='weighted', zero_division=0)
        
        # Per-class metrics
        metrics['precision_real'] = precision_score(targets, predictions, pos_label=0, zero_division=0)
        metrics['precision_fake'] = precision_score(targets, predictions, pos_label=1, zero_division=0)
        metrics['recall_real'] = recall_score(targets, predictions, pos_label=0, zero_division=0)
        metrics['recall_fake'] = recall_score(targets, predictions, pos_label=1, zero_division=0)
        metrics['f1_real'] = f1_score(targets, predictions, pos_label=0, zero_division=0)
        metrics['f1_fake'] = f1_score(targets, predictions, pos_label=1, zero_division=0)
        
        # ROC-AUC
        if probabilities.ndim > 1 and probabilities.shape[1] > 1:
            metrics['roc_auc'] = roc_auc_score(targets, probabilities, multi_class='ovr', average='weighted')
        else:
            metrics['roc_auc'] = roc_auc_score(targets, probabilities.flatten())
        
        # Equal Error Rate
        metrics['eer'] = self._compute_eer(targets, probabilities.flatten())
        
        # Confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(targets, predictions)
        
        # Classification report
        metrics['classification_report'] = classification_report(
            targets,
            predictions,
            target_names=['Real', 'Fake'],
            digits=4
        )
        
        # ROC curve data
        fpr, tpr, roc_thresholds = roc_curve(targets, probabilities.flatten())
        metrics['roc_curve'] = {
            'fpr': fpr,
            'tpr': tpr,
            'thresholds': roc_thresholds
        }
        
        # Precision-Recall curve data
        precision, recall, pr_thresholds = precision_recall_curve(targets, probabilities.flatten())
        metrics['pr_curve'] = {
            'precision': precision,
            'recall': recall,
            'thresholds': pr_thresholds
        }
        
        # Confidence analysis
        if len(self.all_confidence_scores) > 0:
            confidence_scores = np.array(self.all_confidence_scores)
            metrics['confidence_stats'] = {
                'mean': np.mean(confidence_scores),
                'std': np.std(confidence_scores),
                'min': np.min(confidence_scores),
                'max': np.max(confidence_scores)
            }
        
        return metrics
    
    def _compute_eer(self, targets: np.ndarray, probabilities: np.ndarray) -> float:
        """Compute Equal Error Rate.
        
        Args:
            targets: Ground truth labels
            probabilities: Predicted probabilities
            
        Returns:
            Equal Error Rate
        """
        fpr, tpr, thresholds = roc_curve(targets, probabilities)
        fnr = 1 - tpr
        
        # Find threshold where FPR = FNR
        eer_threshold = thresholds[np.nanargmin(np.absolute((fnr - fpr)))]
        eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
        
        return eer
    
    def compute_leaderboard_metrics(self) -> Dict[str, float]:
        """Compute metrics suitable for leaderboard display.
        
        Returns:
            Dictionary of leaderboard metrics
        """
        predictions = np.array(self.all_predictions)
        targets = np.array(self.all_targets)
        probabilities = np.array(self.all_probabilities)
        
        return {
            'Accuracy': accuracy_score(targets, predictions),
            'Precision': precision_score(targets, predictions, average='weighted', zero_division=0),
            'Recall': recall_score(targets, predictions, average='weighted', zero_division=0),
            'F1-Score': f1_score(targets, predictions, average='weighted', zero_division=0),
            'ROC-AUC': roc_auc_score(targets, probabilities.flatten()),
            'EER': self._compute_eer(targets, probabilities.flatten()),
        }


def compute_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    probabilities: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Compute basic metrics for a single batch.
    
    Args:
        predictions: Predicted class labels
        targets: Ground truth labels
        probabilities: Predicted probabilities (optional)
        
    Returns:
        Dictionary of metrics
    """
    predictions_np = predictions.cpu().numpy()
    targets_np = targets.cpu().numpy()
    
    metrics = {
        'accuracy': accuracy_score(targets_np, predictions_np),
        'precision': precision_score(targets_np, predictions_np, average='weighted', zero_division=0),
        'recall': recall_score(targets_np, predictions_np, average='weighted', zero_division=0),
        'f1_score': f1_score(targets_np, predictions_np, average='weighted', zero_division=0),
    }
    
    if probabilities is not None:
        probabilities_np = probabilities.cpu().numpy()
        metrics['roc_auc'] = roc_auc_score(targets_np, probabilities_np.flatten())
    
    return metrics
