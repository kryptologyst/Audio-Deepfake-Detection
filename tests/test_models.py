"""Test cases for audio deepfake detection."""

import pytest
import torch
import numpy as np
import tempfile
import os
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.models import CNNBaseline, TransformerDetector, ResNetDetector
from src.data import AudioDataset, AudioLoader
from src.features import AudioFeatureExtractor
from src.losses import FocalLoss, LabelSmoothingLoss
from src.metrics import MetricsCalculator, DeepfakeDetectionMetrics
from src.utils import set_seed, get_device, normalize_audio, ensure_mono


class TestModels:
    """Test model architectures."""
    
    def test_cnn_baseline(self):
        """Test CNN baseline model."""
        model = CNNBaseline()
        x = torch.randn(2, 1, 128, 128)
        output = model(x)
        assert output.shape == (2, 2)
    
    def test_transformer_detector(self):
        """Test Transformer detector model."""
        model = TransformerDetector()
        x = torch.randn(2, 100, 128)
        output = model(x)
        assert output.shape == (2, 2)
    
    def test_resnet_detector(self):
        """Test ResNet detector model."""
        model = ResNetDetector()
        x = torch.randn(2, 1, 128, 128)
        output = model(x)
        assert output.shape == (2, 2)


class TestDataProcessing:
    """Test data processing utilities."""
    
    def test_audio_loader(self):
        """Test audio loading functionality."""
        loader = AudioLoader()
        
        # Create dummy audio data
        audio = np.random.randn(16000)  # 1 second at 16kHz
        sample_rate = 16000
        
        # Test normalization
        normalized = normalize_audio(audio)
        assert isinstance(normalized, np.ndarray)
        assert len(normalized) == len(audio)
        
        # Test mono conversion
        stereo_audio = np.random.randn(2, 16000)
        mono_audio = ensure_mono(stereo_audio)
        assert mono_audio.shape == (16000,)
    
    def test_feature_extraction(self):
        """Test feature extraction."""
        extractor = AudioFeatureExtractor()
        audio = np.random.randn(16000)
        
        # Test mel spectrogram extraction
        mel_spec = extractor.extract_mel_spectrogram(audio)
        assert mel_spec.shape[0] == 128  # n_mels
        
        # Test MFCC extraction
        mfcc = extractor.extract_mfcc(audio)
        assert mfcc.shape[0] == 13  # n_mfcc


class TestLossFunctions:
    """Test loss functions."""
    
    def test_focal_loss(self):
        """Test focal loss."""
        loss_fn = FocalLoss()
        inputs = torch.randn(4, 2)
        targets = torch.randint(0, 2, (4,))
        
        loss = loss_fn(inputs, targets)
        assert isinstance(loss, torch.Tensor)
        assert loss.item() >= 0
    
    def test_label_smoothing_loss(self):
        """Test label smoothing loss."""
        loss_fn = LabelSmoothingLoss()
        inputs = torch.randn(4, 2)
        targets = torch.randint(0, 2, (4,))
        
        loss = loss_fn(inputs, targets)
        assert isinstance(loss, torch.Tensor)
        assert loss.item() >= 0


class TestMetrics:
    """Test evaluation metrics."""
    
    def test_metrics_calculator(self):
        """Test metrics calculator."""
        calculator = MetricsCalculator()
        
        # Add some dummy data
        predictions = torch.tensor([0, 1, 0, 1])
        targets = torch.tensor([0, 1, 1, 1])
        probabilities = torch.tensor([[0.8, 0.2], [0.3, 0.7], [0.6, 0.4], [0.2, 0.8]])
        
        calculator.update(predictions, targets, probabilities)
        metrics = calculator.compute()
        
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1_score' in metrics
    
    def test_deepfake_metrics(self):
        """Test deepfake detection metrics."""
        metrics = DeepfakeDetectionMetrics()
        
        # Add some dummy data
        predictions = torch.tensor([0, 1, 0, 1])
        targets = torch.tensor([0, 1, 1, 1])
        probabilities = torch.tensor([[0.8, 0.2], [0.3, 0.7], [0.6, 0.4], [0.2, 0.8]])
        
        metrics.update(predictions, targets, probabilities)
        results = metrics.compute_detailed_metrics()
        
        assert 'accuracy' in results
        assert 'roc_auc' in results
        assert 'eer' in results
        assert 'confusion_matrix' in results


class TestUtils:
    """Test utility functions."""
    
    def test_seed_setting(self):
        """Test random seed setting."""
        set_seed(42)
        # This should not raise an exception
        assert True
    
    def test_device_detection(self):
        """Test device detection."""
        device = get_device()
        assert isinstance(device, torch.device)


class TestIntegration:
    """Integration tests."""
    
    def test_model_training_step(self):
        """Test a single training step."""
        model = CNNBaseline()
        optimizer = torch.optim.Adam(model.parameters())
        criterion = torch.nn.CrossEntropyLoss()
        
        # Dummy data
        x = torch.randn(2, 1, 128, 128)
        y = torch.randint(0, 2, (2,))
        
        # Forward pass
        output = model(x)
        loss = criterion(output, y)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        assert loss.item() >= 0
    
    def test_model_evaluation_step(self):
        """Test a single evaluation step."""
        model = CNNBaseline()
        model.eval()
        
        # Dummy data
        x = torch.randn(2, 1, 128, 128)
        y = torch.randint(0, 2, (2,))
        
        with torch.no_grad():
            output = model(x)
            predictions = torch.argmax(output, dim=1)
            probabilities = torch.softmax(output, dim=1)
        
        assert predictions.shape == y.shape
        assert probabilities.shape == output.shape


if __name__ == '__main__':
    pytest.main([__file__])
