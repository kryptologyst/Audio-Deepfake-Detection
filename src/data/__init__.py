"""Audio data loading and preprocessing utilities."""

import os
import pandas as pd
import numpy as np
import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Optional, Dict, Any, Union
import logging
import soundfile as sf
from pathlib import Path

logger = logging.getLogger(__name__)


class AudioDataset(Dataset):
    """Dataset class for audio deepfake detection."""
    
    def __init__(
        self,
        data_dir: str,
        meta_file: str,
        sample_rate: int = 16000,
        max_duration: float = 10.0,
        feature_type: str = "mel_spectrogram",
        transform: Optional[Any] = None,
        split: Optional[str] = None,
    ):
        """Initialize audio dataset.
        
        Args:
            data_dir: Directory containing audio files
            meta_file: Path to metadata CSV file
            sample_rate: Target sample rate
            max_duration: Maximum audio duration in seconds
            feature_type: Type of features to extract
            transform: Optional data augmentation transforms
            split: Data split (train/val/test)
        """
        self.data_dir = Path(data_dir)
        self.sample_rate = sample_rate
        self.max_duration = max_duration
        self.feature_type = feature_type
        self.transform = transform
        
        # Load metadata
        self.meta_df = pd.read_csv(meta_file)
        if split:
            self.meta_df = self.meta_df[self.meta_df['split'] == split]
        
        logger.info(f"Loaded {len(self.meta_df)} samples for split: {split}")
        
    def __len__(self) -> int:
        """Return dataset length."""
        return len(self.meta_df)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Get item from dataset.
        
        Args:
            idx: Index of item to retrieve
            
        Returns:
            Tuple of (features, label)
        """
        row = self.meta_df.iloc[idx]
        audio_path = self.data_dir / row['path']
        
        # Load audio
        audio, sr = torchaudio.load(str(audio_path))
        
        # Convert to mono if needed
        if audio.shape[0] > 1:
            audio = torch.mean(audio, dim=0, keepdim=True)
        
        # Resample if needed
        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            audio = resampler(audio)
        
        # Truncate or pad to max duration
        max_samples = int(self.max_duration * self.sample_rate)
        if audio.shape[1] > max_samples:
            audio = audio[:, :max_samples]
        elif audio.shape[1] < max_samples:
            padding = max_samples - audio.shape[1]
            audio = torch.nn.functional.pad(audio, (0, padding))
        
        # Extract features
        if self.feature_type == "raw":
            features = audio.squeeze(0)  # Remove channel dimension
        elif self.feature_type == "mel_spectrogram":
            mel_transform = torchaudio.transforms.MelSpectrogram(
                sample_rate=self.sample_rate,
                n_fft=2048,
                hop_length=512,
                n_mels=128,
            )
            features = mel_transform(audio).squeeze(0)
        else:
            raise ValueError(f"Unknown feature type: {self.feature_type}")
        
        # Apply transforms if provided
        if self.transform:
            features = self.transform(features)
        
        label = int(row['label'])
        return features, label


class AudioLoader:
    """Utility class for loading and preprocessing audio files."""
    
    def __init__(self, sample_rate: int = 16000):
        """Initialize audio loader.
        
        Args:
            sample_rate: Target sample rate
        """
        self.sample_rate = sample_rate
    
    def load_audio(self, file_path: str) -> Tuple[np.ndarray, int]:
        """Load audio file.
        
        Args:
            file_path: Path to audio file
            
        Returns:
            Tuple of (audio_array, sample_rate)
        """
        try:
            audio, sr = sf.read(file_path)
            
            # Convert to mono if stereo
            if len(audio.shape) > 1:
                audio = np.mean(audio, axis=1)
            
            # Resample if needed
            if sr != self.sample_rate:
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate)
                sr = self.sample_rate
            
            return audio, sr
            
        except Exception as e:
            logger.error(f"Error loading audio file {file_path}: {e}")
            raise
    
    def load_audio_torch(self, file_path: str) -> Tuple[torch.Tensor, int]:
        """Load audio file as PyTorch tensor.
        
        Args:
            file_path: Path to audio file
            
        Returns:
            Tuple of (audio_tensor, sample_rate)
        """
        try:
            audio, sr = torchaudio.load(file_path)
            
            # Convert to mono if stereo
            if audio.shape[0] > 1:
                audio = torch.mean(audio, dim=0, keepdim=True)
            
            # Resample if needed
            if sr != self.sample_rate:
                resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
                audio = resampler(audio)
            
            return audio, sr
            
        except Exception as e:
            logger.error(f"Error loading audio file {file_path}: {e}")
            raise


class AudioAugmentation:
    """Audio data augmentation utilities."""
    
    def __init__(self, sample_rate: int = 16000):
        """Initialize audio augmentation.
        
        Args:
            sample_rate: Audio sample rate
        """
        self.sample_rate = sample_rate
    
    def add_noise(self, audio: torch.Tensor, noise_factor: float = 0.005) -> torch.Tensor:
        """Add Gaussian noise to audio.
        
        Args:
            audio: Input audio tensor
            noise_factor: Noise strength factor
            
        Returns:
            Augmented audio tensor
        """
        noise = torch.randn_like(audio) * noise_factor
        return audio + noise
    
    def time_shift(self, audio: torch.Tensor, shift_factor: float = 0.2) -> torch.Tensor:
        """Apply time shifting to audio.
        
        Args:
            audio: Input audio tensor
            shift_factor: Maximum shift factor
            
        Returns:
            Augmented audio tensor
        """
        shift_samples = int(shift_factor * audio.shape[-1])
        shift = torch.randint(-shift_samples, shift_samples + 1, (1,)).item()
        
        if shift > 0:
            audio = torch.cat([audio[..., shift:], audio[..., :shift]], dim=-1)
        elif shift < 0:
            audio = torch.cat([audio[..., shift:], audio[..., :shift]], dim=-1)
        
        return audio
    
    def pitch_shift(self, audio: torch.Tensor, shift_steps: int = 2) -> torch.Tensor:
        """Apply pitch shifting to audio.
        
        Args:
            audio: Input audio tensor
            shift_steps: Number of semitones to shift
            
        Returns:
            Augmented audio tensor
        """
        # Convert to numpy for librosa
        audio_np = audio.numpy()
        
        # Apply pitch shift
        import librosa
        audio_shifted = librosa.effects.pitch_shift(
            audio_np, sr=self.sample_rate, n_steps=shift_steps
        )
        
        return torch.from_numpy(audio_shifted)
    
    def speed_change(self, audio: torch.Tensor, speed_factor: float = 1.1) -> torch.Tensor:
        """Apply speed change to audio.
        
        Args:
            audio: Input audio tensor
            speed_factor: Speed change factor
            
        Returns:
            Augmented audio tensor
        """
        # Convert to numpy for librosa
        audio_np = audio.numpy()
        
        # Apply speed change
        import librosa
        audio_stretched = librosa.effects.time_stretch(audio_np, rate=speed_factor)
        
        return torch.from_numpy(audio_stretched)


def create_data_loader(
    dataset: Dataset,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> DataLoader:
    """Create data loader for dataset.
    
    Args:
        dataset: PyTorch dataset
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes
        pin_memory: Whether to pin memory
        
    Returns:
        DataLoader instance
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def generate_synthetic_dataset(
    output_dir: str,
    num_real: int = 100,
    num_fake: int = 100,
    duration: float = 5.0,
    sample_rate: int = 16000,
) -> None:
    """Generate synthetic dataset for testing.
    
    Args:
        output_dir: Output directory for generated data
        num_real: Number of real audio samples to generate
        num_fake: Number of fake audio samples to generate
        duration: Duration of each sample in seconds
        sample_rate: Sample rate
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Create subdirectories
    (output_path / "real").mkdir(exist_ok=True)
    (output_path / "fake").mkdir(exist_ok=True)
    
    metadata = []
    
    # Generate real audio samples (sine waves with different frequencies)
    for i in range(num_real):
        freq = np.random.uniform(200, 800)  # Random frequency
        t = np.linspace(0, duration, int(sample_rate * duration))
        audio = np.sin(2 * np.pi * freq * t) * 0.5
        
        # Add some noise to make it more realistic
        noise = np.random.normal(0, 0.1, len(audio))
        audio += noise
        
        filename = f"real_{i:03d}.wav"
        filepath = output_path / "real" / filename
        sf.write(filepath, audio, sample_rate)
        
        metadata.append({
            'id': f"real_{i:03d}",
            'path': f"real/{filename}",
            'label': 0,
            'duration': duration,
            'split': 'train' if i < num_real * 0.7 else 'val' if i < num_real * 0.9 else 'test'
        })
    
    # Generate fake audio samples (more complex synthetic patterns)
    for i in range(num_fake):
        t = np.linspace(0, duration, int(sample_rate * duration))
        
        # Create more complex synthetic audio
        audio = np.zeros_like(t)
        for _ in range(3):  # Multiple frequency components
            freq = np.random.uniform(100, 1000)
            phase = np.random.uniform(0, 2 * np.pi)
            amplitude = np.random.uniform(0.1, 0.3)
            audio += amplitude * np.sin(2 * np.pi * freq * t + phase)
        
        # Add artificial artifacts
        artifacts = np.random.normal(0, 0.05, len(audio))
        audio += artifacts
        
        filename = f"fake_{i:03d}.wav"
        filepath = output_path / "fake" / filename
        sf.write(filepath, audio, sample_rate)
        
        metadata.append({
            'id': f"fake_{i:03d}",
            'path': f"fake/{filename}",
            'label': 1,
            'duration': duration,
            'split': 'train' if i < num_fake * 0.7 else 'val' if i < num_fake * 0.9 else 'test'
        })
    
    # Save metadata
    meta_df = pd.DataFrame(metadata)
    meta_df.to_csv(output_path / "meta.csv", index=False)
    
    logger.info(f"Generated synthetic dataset with {num_real} real and {num_fake} fake samples")
