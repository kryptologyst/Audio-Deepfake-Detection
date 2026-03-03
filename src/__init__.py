"""Main deepfake detection class."""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Dict, Any, Tuple, Union
import logging
from pathlib import Path

from .models import create_model
from .data import AudioLoader
from .features import AudioFeatureExtractor
from .utils import get_device, normalize_audio, ensure_mono, pad_or_truncate

logger = logging.getLogger(__name__)


class DeepfakeDetector:
    """Main deepfake detection class."""
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        model_type: str = "cnn_baseline",
        device: Optional[torch.device] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        """Initialize deepfake detector.
        
        Args:
            model_path: Path to trained model checkpoint
            model_type: Type of model to use
            device: Device to use for inference
            config: Model configuration
        """
        self.device = device or get_device()
        self.model_type = model_type
        self.config = config or self._get_default_config()
        
        # Initialize model
        self.model = create_model(model_type, **self.config.get('model', {}))
        self.model.to(self.device)
        self.model.eval()
        
        # Initialize audio loader and feature extractor
        self.audio_loader = AudioLoader(
            sample_rate=self.config.get('sample_rate', 16000)
        )
        self.feature_extractor = AudioFeatureExtractor(
            sample_rate=self.config.get('sample_rate', 16000),
            n_mels=self.config.get('n_mels', 128),
            hop_length=self.config.get('hop_length', 512),
        )
        
        # Load model if path provided
        if model_path:
            self.load_model(model_path)
        
        logger.info(f"DeepfakeDetector initialized with {model_type} model")
        logger.info(f"Using device: {self.device}")
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration.
        
        Returns:
            Default configuration dictionary
        """
        return {
            'sample_rate': 16000,
            'n_mels': 128,
            'hop_length': 512,
            'max_duration': 10.0,
            'model': {
                'input_shape': (128, 128, 1),
                'num_classes': 2,
                'dropout_rate': 0.5,
            }
        }
    
    def load_model(self, model_path: str) -> None:
        """Load trained model from checkpoint.
        
        Args:
            model_path: Path to model checkpoint
        """
        checkpoint = torch.load(model_path, map_location=self.device)
        
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        
        logger.info(f"Model loaded from {model_path}")
    
    def preprocess_audio(self, audio: np.ndarray, sr: int) -> torch.Tensor:
        """Preprocess audio for model input.
        
        Args:
            audio: Input audio array
            sr: Sample rate
            
        Returns:
            Preprocessed audio tensor
        """
        # Ensure mono
        audio = ensure_mono(audio)
        
        # Normalize
        audio = normalize_audio(audio)
        
        # Resample if needed
        if sr != self.config['sample_rate']:
            import librosa
            audio = librosa.resample(
                audio, 
                orig_sr=sr, 
                target_sr=self.config['sample_rate']
            )
        
        # Pad or truncate
        max_samples = int(self.config['max_duration'] * self.config['sample_rate'])
        audio = pad_or_truncate(audio, max_samples)
        
        # Extract features based on model type
        if self.model_type == "cnn_baseline":
            # Extract mel spectrogram
            mel_spec = self.feature_extractor.extract_mel_spectrogram(audio)
            
            # Resize to expected input shape
            target_height, target_width = self.config['model']['input_shape'][:2]
            if mel_spec.shape != (target_height, target_width):
                import cv2
                mel_spec = cv2.resize(mel_spec, (target_width, target_height))
            
            # Convert to tensor and add channel dimension
            features = torch.from_numpy(mel_spec).float().unsqueeze(0)
            
        elif self.model_type == "transformer":
            # Extract mel spectrogram and transpose for transformer
            mel_spec = self.feature_extractor.extract_mel_spectrogram(audio)
            features = torch.from_numpy(mel_spec.T).float().unsqueeze(0)
            
        else:
            # Raw audio for other models
            features = torch.from_numpy(audio).float().unsqueeze(0)
        
        return features
    
    def predict(self, audio: Union[str, np.ndarray], sr: Optional[int] = None) -> Dict[str, Any]:
        """Predict if audio is real or fake.
        
        Args:
            audio: Audio file path or audio array
            sr: Sample rate (required if audio is array)
            
        Returns:
            Prediction results
        """
        # Load audio if path provided
        if isinstance(audio, str):
            audio_array, sr = self.audio_loader.load_audio(audio)
        else:
            if sr is None:
                raise ValueError("Sample rate must be provided when audio is array")
            audio_array = audio
        
        # Preprocess audio
        features = self.preprocess_audio(audio_array, sr)
        features = features.to(self.device)
        
        # Make prediction
        with torch.no_grad():
            outputs = self.model(features)
            probabilities = torch.softmax(outputs, dim=1)
            prediction = torch.argmax(outputs, dim=1).item()
            confidence = torch.max(probabilities, dim=1)[0].item()
        
        # Format results
        results = {
            'prediction': 'fake' if prediction == 1 else 'real',
            'probability': probabilities[0, 1].item(),  # Probability of being fake
            'confidence': confidence,
            'is_fake': prediction == 1,
            'raw_outputs': outputs.cpu().numpy().tolist(),
            'probabilities': probabilities.cpu().numpy().tolist(),
        }
        
        return results
    
    def predict_batch(self, audio_list: list, sr_list: Optional[list] = None) -> list:
        """Predict for multiple audio files.
        
        Args:
            audio_list: List of audio file paths or arrays
            sr_list: List of sample rates (if audio_list contains arrays)
            
        Returns:
            List of prediction results
        """
        results = []
        
        for i, audio in enumerate(audio_list):
            sr = sr_list[i] if sr_list else None
            result = self.predict(audio, sr)
            results.append(result)
        
        return results
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information.
        
        Returns:
            Model information dictionary
        """
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        return {
            'model_type': self.model_type,
            'device': str(self.device),
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'config': self.config,
        }
    
    def save_model(self, filepath: str) -> None:
        """Save model to file.
        
        Args:
            filepath: Path to save model
        """
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'model_type': self.model_type,
            'config': self.config,
        }
        
        torch.save(checkpoint, filepath)
        logger.info(f"Model saved to {filepath}")


class PredictionResult:
    """Container for prediction results."""
    
    def __init__(self, results: Dict[str, Any]):
        """Initialize prediction result.
        
        Args:
            results: Raw prediction results
        """
        self.prediction = results['prediction']
        self.probability = results['probability']
        self.confidence = results['confidence']
        self.is_fake = results['is_fake']
        self.raw_outputs = results['raw_outputs']
        self.probabilities = results['probabilities']
    
    def __str__(self) -> str:
        """String representation."""
        return f"Prediction: {self.prediction} (confidence: {self.confidence:.3f})"
    
    def __repr__(self) -> str:
        """Representation."""
        return f"PredictionResult(prediction='{self.prediction}', confidence={self.confidence:.3f})"
