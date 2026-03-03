"""Deepfake detection model architectures."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any
import logging

logger = logging.getLogger(__name__)


class CNNBaseline(nn.Module):
    """CNN-based baseline model for deepfake detection."""
    
    def __init__(
        self,
        input_shape: Tuple[int, int, int] = (128, 128, 1),
        num_classes: int = 2,
        dropout_rate: float = 0.5,
    ):
        """Initialize CNN baseline model.
        
        Args:
            input_shape: Input shape (height, width, channels)
            num_classes: Number of output classes
            dropout_rate: Dropout rate
        """
        super().__init__()
        
        self.input_shape = input_shape
        self.num_classes = num_classes
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(input_shape[2], 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        
        # Pooling layers
        self.pool = nn.MaxPool2d(2, 2)
        
        # Calculate flattened size
        with torch.no_grad():
            x = torch.zeros(1, *input_shape)
            x = self.pool(F.relu(self.conv1(x)))
            x = self.pool(F.relu(self.conv2(x)))
            x = self.pool(F.relu(self.conv3(x)))
            x = self.pool(F.relu(self.conv4(x)))
            self.flattened_size = x.numel()
        
        # Fully connected layers
        self.fc1 = nn.Linear(self.flattened_size, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, num_classes)
        
        # Dropout
        self.dropout = nn.Dropout(dropout_rate)
        
        # Batch normalization
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor
            
        Returns:
            Output logits
        """
        # Convolutional layers with batch normalization and pooling
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.pool(F.relu(self.bn4(self.conv4(x))))
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        
        return x


class TransformerDetector(nn.Module):
    """Transformer-based model for deepfake detection."""
    
    def __init__(
        self,
        input_dim: int = 128,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 6,
        num_classes: int = 2,
        dropout_rate: float = 0.1,
        max_length: int = 1000,
    ):
        """Initialize transformer detector.
        
        Args:
            input_dim: Input feature dimension
            d_model: Model dimension
            nhead: Number of attention heads
            num_layers: Number of transformer layers
            num_classes: Number of output classes
            dropout_rate: Dropout rate
            max_length: Maximum sequence length
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.d_model = d_model
        self.max_length = max_length
        
        # Input projection
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # Positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(max_length, d_model))
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout_rate,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(d_model // 2, num_classes),
        )
        
        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
            
        Returns:
            Output logits
        """
        batch_size, seq_len, _ = x.shape
        
        # Project input to model dimension
        x = self.input_projection(x)
        
        # Add positional encoding
        if seq_len <= self.max_length:
            x = x + self.pos_encoding[:seq_len].unsqueeze(0)
        else:
            x = x + self.pos_encoding.unsqueeze(0)
        
        # Transformer encoding
        x = self.transformer(x)
        
        # Global average pooling
        x = x.transpose(1, 2)  # (batch_size, d_model, seq_len)
        x = self.global_pool(x).squeeze(-1)  # (batch_size, d_model)
        
        # Classification
        x = self.classifier(x)
        
        return x


class ResNetDetector(nn.Module):
    """ResNet-based model for deepfake detection."""
    
    def __init__(
        self,
        input_channels: int = 1,
        num_classes: int = 2,
        dropout_rate: float = 0.5,
    ):
        """Initialize ResNet detector.
        
        Args:
            input_channels: Number of input channels
            num_classes: Number of output classes
            dropout_rate: Dropout rate
        """
        super().__init__()
        
        # Initial convolution
        self.conv1 = nn.Conv2d(input_channels, 64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Residual blocks
        self.layer1 = self._make_layer(64, 64, 2)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)
        
        # Global average pooling
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifier
        self.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes),
        )
        
    def _make_layer(self, in_channels: int, out_channels: int, blocks: int, stride: int = 1):
        """Make a residual layer.
        
        Args:
            in_channels: Input channels
            out_channels: Output channels
            blocks: Number of blocks
            stride: Stride
            
        Returns:
            Sequential layer
        """
        layers = []
        
        # First block with potential downsampling
        layers.append(ResidualBlock(in_channels, out_channels, stride))
        
        # Remaining blocks
        for _ in range(1, blocks):
            layers.append(ResidualBlock(out_channels, out_channels))
        
        return nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor
            
        Returns:
            Output logits
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        
        return x


class ResidualBlock(nn.Module):
    """Residual block for ResNet."""
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        """Initialize residual block.
        
        Args:
            in_channels: Input channels
            out_channels: Output channels
            stride: Stride
        """
        super().__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # Shortcut connection
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels),
            )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor
            
        Returns:
            Output tensor
        """
        residual = self.shortcut(x)
        
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        out += residual
        out = F.relu(out)
        
        return out


class EnsembleDetector(nn.Module):
    """Ensemble model combining multiple detectors."""
    
    def __init__(
        self,
        models: list,
        weights: Optional[list] = None,
        fusion_method: str = "weighted_average",
    ):
        """Initialize ensemble detector.
        
        Args:
            models: List of trained models
            weights: Optional weights for each model
            fusion_method: Fusion method ("weighted_average", "voting", "stacking")
        """
        super().__init__()
        
        self.models = nn.ModuleList(models)
        self.fusion_method = fusion_method
        
        if weights is None:
            self.weights = [1.0 / len(models)] * len(models)
        else:
            self.weights = weights
        
        # Stacking classifier
        if fusion_method == "stacking":
            self.stacking_classifier = nn.Linear(len(models), 2)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor
            
        Returns:
            Ensemble output
        """
        outputs = []
        
        for model in self.models:
            output = model(x)
            outputs.append(output)
        
        if self.fusion_method == "weighted_average":
            # Weighted average of outputs
            weighted_output = torch.zeros_like(outputs[0])
            for i, output in enumerate(outputs):
                weighted_output += self.weights[i] * output
            return weighted_output
        
        elif self.fusion_method == "voting":
            # Majority voting
            predictions = torch.stack(outputs)
            votes = torch.sum(predictions, dim=0)
            return votes / len(outputs)
        
        elif self.fusion_method == "stacking":
            # Stacking with learned weights
            stacked_outputs = torch.stack(outputs, dim=-1)
            return self.stacking_classifier(stacked_outputs)
        
        else:
            raise ValueError(f"Unknown fusion method: {self.fusion_method}")


def create_model(
    model_type: str,
    input_shape: Optional[Tuple] = None,
    **kwargs
) -> nn.Module:
    """Create a model instance.
    
    Args:
        model_type: Type of model to create
        input_shape: Input shape for the model
        **kwargs: Additional model parameters
        
    Returns:
        Model instance
    """
    if model_type == "cnn_baseline":
        if input_shape is None:
            input_shape = (128, 128, 1)
        return CNNBaseline(input_shape=input_shape, **kwargs)
    
    elif model_type == "transformer":
        return TransformerDetector(**kwargs)
    
    elif model_type == "resnet":
        return ResNetDetector(**kwargs)
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")
