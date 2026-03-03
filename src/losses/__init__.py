"""Loss functions for deepfake detection."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance."""
    
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, reduction: str = 'mean'):
        """Initialize Focal Loss.
        
        Args:
            alpha: Weighting factor for rare class
            gamma: Focusing parameter
            reduction: Reduction method ('mean', 'sum', 'none')
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            inputs: Predicted logits
            targets: Ground truth labels
            
        Returns:
            Focal loss
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class LabelSmoothingLoss(nn.Module):
    """Label Smoothing Loss for better generalization."""
    
    def __init__(self, smoothing: float = 0.1, num_classes: int = 2):
        """Initialize Label Smoothing Loss.
        
        Args:
            smoothing: Smoothing factor
            num_classes: Number of classes
        """
        super().__init__()
        self.smoothing = smoothing
        self.num_classes = num_classes
        
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            inputs: Predicted logits
            targets: Ground truth labels
            
        Returns:
            Label smoothing loss
        """
        log_preds = F.log_softmax(inputs, dim=1)
        true_dist = torch.zeros_like(log_preds)
        true_dist.fill_(self.smoothing / (self.num_classes - 1))
        true_dist.scatter_(1, targets.unsqueeze(1), 1 - self.smoothing)
        
        return torch.mean(torch.sum(-true_dist * log_preds, dim=1))


class ContrastiveLoss(nn.Module):
    """Contrastive Loss for learning better representations."""
    
    def __init__(self, margin: float = 1.0):
        """Initialize Contrastive Loss.
        
        Args:
            margin: Margin for contrastive loss
        """
        super().__init__()
        self.margin = margin
        
    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            embeddings: Feature embeddings
            labels: Ground truth labels
            
        Returns:
            Contrastive loss
        """
        # Compute pairwise distances
        distances = torch.pdist(embeddings, p=2)
        
        # Create pairwise labels
        labels_expanded = labels.unsqueeze(0).expand(len(labels), -1)
        same_class = (labels_expanded == labels_expanded.T).float()
        
        # Mask for upper triangular matrix
        mask = torch.triu(torch.ones_like(same_class), diagonal=1).bool()
        same_class = same_class[mask]
        
        # Contrastive loss
        positive_loss = same_class * distances ** 2
        negative_loss = (1 - same_class) * torch.clamp(self.margin - distances, min=0) ** 2
        
        return torch.mean(positive_loss + negative_loss)


class TripletLoss(nn.Module):
    """Triplet Loss for metric learning."""
    
    def __init__(self, margin: float = 1.0):
        """Initialize Triplet Loss.
        
        Args:
            margin: Margin for triplet loss
        """
        super().__init__()
        self.margin = margin
        
    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            embeddings: Feature embeddings
            labels: Ground truth labels
            
        Returns:
            Triplet loss
        """
        # Compute pairwise distances
        distances = torch.pdist(embeddings, p=2)
        
        # Create pairwise labels
        labels_expanded = labels.unsqueeze(0).expand(len(labels), -1)
        same_class = (labels_expanded == labels_expanded.T).float()
        
        # Mask for upper triangular matrix
        mask = torch.triu(torch.ones_like(same_class), diagonal=1).bool()
        same_class = same_class[mask]
        
        # Triplet loss
        positive_distances = distances[same_class.bool()]
        negative_distances = distances[~same_class.bool()]
        
        if len(positive_distances) > 0 and len(negative_distances) > 0:
            # Compute all positive-negative pairs
            pos_expanded = positive_distances.unsqueeze(1)
            neg_expanded = negative_distances.unsqueeze(0)
            
            triplet_loss = torch.clamp(
                pos_expanded - neg_expanded + self.margin, min=0
            )
            return torch.mean(triplet_loss)
        else:
            return torch.tensor(0.0, device=embeddings.device)


class CombinedLoss(nn.Module):
    """Combined loss function with multiple components."""
    
    def __init__(
        self,
        classification_weight: float = 1.0,
        contrastive_weight: float = 0.1,
        triplet_weight: float = 0.1,
        use_focal: bool = False,
        use_label_smoothing: bool = False,
    ):
        """Initialize Combined Loss.
        
        Args:
            classification_weight: Weight for classification loss
            contrastive_weight: Weight for contrastive loss
            triplet_weight: Weight for triplet loss
            use_focal: Whether to use focal loss
            use_label_smoothing: Whether to use label smoothing
        """
        super().__init__()
        
        self.classification_weight = classification_weight
        self.contrastive_weight = contrastive_weight
        self.triplet_weight = triplet_weight
        
        # Classification loss
        if use_focal:
            self.classification_loss = FocalLoss()
        elif use_label_smoothing:
            self.classification_loss = LabelSmoothingLoss()
        else:
            self.classification_loss = nn.CrossEntropyLoss()
        
        # Representation learning losses
        self.contrastive_loss = ContrastiveLoss()
        self.triplet_loss = TripletLoss()
        
    def forward(
        self,
        logits: torch.Tensor,
        embeddings: torch.Tensor,
        targets: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass.
        
        Args:
            logits: Classification logits
            embeddings: Feature embeddings
            targets: Ground truth labels
            
        Returns:
            Dictionary of losses
        """
        losses = {}
        
        # Classification loss
        losses['classification'] = self.classification_loss(logits, targets)
        
        # Representation learning losses
        if self.contrastive_weight > 0:
            losses['contrastive'] = self.contrastive_loss(embeddings, targets)
        
        if self.triplet_weight > 0:
            losses['triplet'] = self.triplet_loss(embeddings, targets)
        
        # Total loss
        total_loss = (
            self.classification_weight * losses['classification'] +
            self.contrastive_weight * losses.get('contrastive', 0) +
            self.triplet_weight * losses.get('triplet', 0)
        )
        losses['total'] = total_loss
        
        return losses


def create_loss_function(
    loss_type: str,
    **kwargs
) -> nn.Module:
    """Create a loss function.
    
    Args:
        loss_type: Type of loss function
        **kwargs: Additional parameters
        
    Returns:
        Loss function instance
    """
    if loss_type == "cross_entropy":
        return nn.CrossEntropyLoss(**kwargs)
    
    elif loss_type == "focal":
        return FocalLoss(**kwargs)
    
    elif loss_type == "label_smoothing":
        return LabelSmoothingLoss(**kwargs)
    
    elif loss_type == "contrastive":
        return ContrastiveLoss(**kwargs)
    
    elif loss_type == "triplet":
        return TripletLoss(**kwargs)
    
    elif loss_type == "combined":
        return CombinedLoss(**kwargs)
    
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
