"""Training utilities for deepfake detection models."""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional, Callable, Tuple
import logging
import time
from pathlib import Path
import json

from ..utils import EarlyStopping, get_device, format_time
from ..metrics import MetricsCalculator, DeepfakeDetectionMetrics
from ..losses import create_loss_function

logger = logging.getLogger(__name__)


class Trainer:
    """Trainer class for deepfake detection models."""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict[str, Any],
        device: Optional[torch.device] = None,
    ):
        """Initialize trainer.
        
        Args:
            model: Model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            config: Training configuration
            device: Device to use for training
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device or get_device()
        
        # Move model to device
        self.model.to(self.device)
        
        # Initialize optimizer
        self.optimizer = self._create_optimizer()
        
        # Initialize loss function
        self.criterion = create_loss_function(config.get('loss_type', 'cross_entropy'))
        
        # Initialize metrics
        self.train_metrics = MetricsCalculator()
        self.val_metrics = DeepfakeDetectionMetrics()
        
        # Initialize early stopping
        self.early_stopping = EarlyStopping(
            patience=config.get('patience', 10),
            min_delta=config.get('min_delta', 0.001),
        )
        
        # Training state
        self.current_epoch = 0
        self.best_val_score = 0.0
        self.train_losses = []
        self.val_losses = []
        self.val_scores = []
        
    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer based on config.
        
        Returns:
            Optimizer instance
        """
        optimizer_type = self.config.get('optimizer', 'adam').lower()
        learning_rate = self.config.get('learning_rate', 0.001)
        weight_decay = self.config.get('weight_decay', 0.0)
        
        if optimizer_type == 'adam':
            return optim.Adam(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay,
            )
        elif optimizer_type == 'adamw':
            return optim.AdamW(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay,
            )
        elif optimizer_type == 'sgd':
            return optim.SGD(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay,
                momentum=self.config.get('momentum', 0.9),
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_type}")
    
    def _create_scheduler(self) -> Optional[optim.lr_scheduler._LRScheduler]:
        """Create learning rate scheduler based on config.
        
        Returns:
            Learning rate scheduler or None
        """
        scheduler_type = self.config.get('scheduler', None)
        
        if scheduler_type is None:
            return None
        
        if scheduler_type == 'step':
            return optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.config.get('step_size', 30),
                gamma=self.config.get('gamma', 0.1),
            )
        elif scheduler_type == 'cosine':
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.get('max_epochs', 100),
            )
        elif scheduler_type == 'plateau':
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                factor=self.config.get('factor', 0.5),
                patience=self.config.get('scheduler_patience', 5),
            )
        else:
            raise ValueError(f"Unknown scheduler: {scheduler_type}")
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch.
        
        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        self.train_metrics.reset()
        
        total_loss = 0.0
        num_batches = len(self.train_loader)
        
        for batch_idx, (data, targets) in enumerate(self.train_loader):
            data, targets = data.to(self.device), targets.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(data)
            
            # Compute loss
            if isinstance(self.criterion, nn.CrossEntropyLoss):
                loss = self.criterion(outputs, targets)
            else:
                # For combined losses that need embeddings
                if hasattr(self.model, 'get_embeddings'):
                    embeddings = self.model.get_embeddings(data)
                    loss_dict = self.criterion(outputs, embeddings, targets)
                    loss = loss_dict['total']
                else:
                    loss = self.criterion(outputs, targets)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config.get('grad_clip', None) is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['grad_clip']
                )
            
            # Update weights
            self.optimizer.step()
            
            # Update metrics
            predictions = torch.argmax(outputs, dim=1)
            probabilities = torch.softmax(outputs, dim=1)
            
            self.train_metrics.update(predictions, targets, probabilities)
            total_loss += loss.item()
            
            # Log progress
            if batch_idx % self.config.get('log_interval', 10) == 0:
                logger.info(
                    f'Epoch {self.current_epoch}, Batch {batch_idx}/{num_batches}, '
                    f'Loss: {loss.item():.4f}'
                )
        
        # Compute epoch metrics
        epoch_metrics = self.train_metrics.compute()
        epoch_metrics['loss'] = total_loss / num_batches
        
        return epoch_metrics
    
    def validate_epoch(self) -> Dict[str, Any]:
        """Validate for one epoch.
        
        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        self.val_metrics.reset()
        
        total_loss = 0.0
        num_batches = len(self.val_loader)
        
        with torch.no_grad():
            for data, targets in self.val_loader:
                data, targets = data.to(self.device), targets.to(self.device)
                
                # Forward pass
                outputs = self.model(data)
                
                # Compute loss
                if isinstance(self.criterion, nn.CrossEntropyLoss):
                    loss = self.criterion(outputs, targets)
                else:
                    if hasattr(self.model, 'get_embeddings'):
                        embeddings = self.model.get_embeddings(data)
                        loss_dict = self.criterion(outputs, embeddings, targets)
                        loss = loss_dict['total']
                    else:
                        loss = self.criterion(outputs, targets)
                
                # Update metrics
                predictions = torch.argmax(outputs, dim=1)
                probabilities = torch.softmax(outputs, dim=1)
                
                self.val_metrics.update(predictions, targets, probabilities)
                total_loss += loss.item()
        
        # Compute validation metrics
        val_metrics = self.val_metrics.compute_detailed_metrics()
        val_metrics['loss'] = total_loss / num_batches
        
        return val_metrics
    
    def train(self, max_epochs: int, checkpoint_dir: Optional[str] = None) -> Dict[str, Any]:
        """Train the model.
        
        Args:
            max_epochs: Maximum number of epochs
            checkpoint_dir: Directory to save checkpoints
            
        Returns:
            Training history
        """
        logger.info(f"Starting training for {max_epochs} epochs")
        logger.info(f"Model has {sum(p.numel() for p in self.model.parameters())} parameters")
        
        # Create checkpoint directory
        if checkpoint_dir:
            checkpoint_path = Path(checkpoint_dir)
            checkpoint_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize scheduler
        scheduler = self._create_scheduler()
        
        start_time = time.time()
        
        for epoch in range(max_epochs):
            self.current_epoch = epoch
            
            # Train epoch
            train_metrics = self.train_epoch()
            self.train_losses.append(train_metrics['loss'])
            
            # Validate epoch
            val_metrics = self.validate_epoch()
            self.val_losses.append(val_metrics['loss'])
            self.val_scores.append(val_metrics['accuracy'])
            
            # Update learning rate
            if scheduler:
                if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_metrics['accuracy'])
                else:
                    scheduler.step()
            
            # Log epoch results
            logger.info(
                f'Epoch {epoch+1}/{max_epochs} - '
                f'Train Loss: {train_metrics["loss"]:.4f}, '
                f'Train Acc: {train_metrics["accuracy"]:.4f}, '
                f'Val Loss: {val_metrics["loss"]:.4f}, '
                f'Val Acc: {val_metrics["accuracy"]:.4f}, '
                f'Val F1: {val_metrics["f1_score"]:.4f}'
            )
            
            # Save best model
            if val_metrics['accuracy'] > self.best_val_score:
                self.best_val_score = val_metrics['accuracy']
                if checkpoint_dir:
                    self.save_checkpoint(checkpoint_path / 'best_model.ckpt')
            
            # Save latest checkpoint
            if checkpoint_dir:
                self.save_checkpoint(checkpoint_path / 'latest_model.ckpt')
            
            # Early stopping
            if self.early_stopping(val_metrics['accuracy'], self.model):
                logger.info(f"Early stopping at epoch {epoch+1}")
                break
        
        training_time = time.time() - start_time
        logger.info(f"Training completed in {format_time(training_time)}")
        
        # Return training history
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_scores': self.val_scores,
            'best_val_score': self.best_val_score,
            'training_time': training_time,
            'epochs_trained': self.current_epoch + 1,
        }
    
    def save_checkpoint(self, filepath: Path) -> None:
        """Save model checkpoint.
        
        Args:
            filepath: Path to save checkpoint
        """
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_score': self.best_val_score,
            'config': self.config,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_scores': self.val_scores,
        }
        
        torch.save(checkpoint, filepath)
        logger.info(f"Checkpoint saved to {filepath}")
    
    def load_checkpoint(self, filepath: Path) -> None:
        """Load model checkpoint.
        
        Args:
            filepath: Path to checkpoint file
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_score = checkpoint['best_val_score']
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.val_scores = checkpoint.get('val_scores', [])
        
        logger.info(f"Checkpoint loaded from {filepath}")


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: Dict[str, Any],
    checkpoint_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Train a model with given configuration.
    
    Args:
        model: Model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        config: Training configuration
        checkpoint_dir: Directory to save checkpoints
        
    Returns:
        Training history
    """
    trainer = Trainer(model, train_loader, val_loader, config)
    return trainer.train(config.get('max_epochs', 100), checkpoint_dir)
