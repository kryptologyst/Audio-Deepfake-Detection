"""Audio feature extraction utilities."""

import librosa
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from typing import Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)


class AudioFeatureExtractor:
    """Extract various audio features for deepfake detection."""
    
    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 128,
        n_mfcc: int = 13,
        hop_length: int = 512,
        n_fft: int = 2048,
        fmin: float = 0.0,
        fmax: Optional[float] = None,
    ):
        """Initialize feature extractor.
        
        Args:
            sample_rate: Target sample rate
            n_mels: Number of mel filter banks
            n_mfcc: Number of MFCC coefficients
            hop_length: Hop length for STFT
            n_fft: FFT window size
            fmin: Minimum frequency for mel filters
            fmax: Maximum frequency for mel filters
        """
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_mfcc = n_mfcc
        self.hop_length = hop_length
        self.n_fft = n_fft
        self.fmin = fmin
        self.fmax = fmax or sample_rate // 2
        
    def extract_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """Extract mel spectrogram from audio.
        
        Args:
            audio: Input audio array
            
        Returns:
            np.ndarray: Mel spectrogram
        """
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_mels=self.n_mels,
            hop_length=self.hop_length,
            n_fft=self.n_fft,
            fmin=self.fmin,
            fmax=self.fmax,
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db
    
    def extract_mfcc(self, audio: np.ndarray) -> np.ndarray:
        """Extract MFCC features from audio.
        
        Args:
            audio: Input audio array
            
        Returns:
            np.ndarray: MFCC features
        """
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=self.sample_rate,
            n_mfcc=self.n_mfcc,
            hop_length=self.hop_length,
            n_fft=self.n_fft,
            fmin=self.fmin,
            fmax=self.fmax,
        )
        return mfcc
    
    def extract_spectral_centroid(self, audio: np.ndarray) -> np.ndarray:
        """Extract spectral centroid from audio.
        
        Args:
            audio: Input audio array
            
        Returns:
            np.ndarray: Spectral centroid
        """
        spectral_centroid = librosa.feature.spectral_centroid(
            y=audio,
            sr=self.sample_rate,
            hop_length=self.hop_length,
        )
        return spectral_centroid
    
    def extract_zero_crossing_rate(self, audio: np.ndarray) -> np.ndarray:
        """Extract zero crossing rate from audio.
        
        Args:
            audio: Input audio array
            
        Returns:
            np.ndarray: Zero crossing rate
        """
        zcr = librosa.feature.zero_crossing_rate(
            audio,
            hop_length=self.hop_length,
        )
        return zcr
    
    def extract_chroma(self, audio: np.ndarray) -> np.ndarray:
        """Extract chroma features from audio.
        
        Args:
            audio: Input audio array
            
        Returns:
            np.ndarray: Chroma features
        """
        chroma = librosa.feature.chroma_stft(
            y=audio,
            sr=self.sample_rate,
            hop_length=self.hop_length,
            n_fft=self.n_fft,
        )
        return chroma
    
    def extract_tonnetz(self, audio: np.ndarray) -> np.ndarray:
        """Extract tonnetz features from audio.
        
        Args:
            audio: Input audio array
            
        Returns:
            np.ndarray: Tonnetz features
        """
        tonnetz = librosa.feature.tonnetz(
            y=audio,
            sr=self.sample_rate,
            chroma=librosa.feature.chroma_stft(
                y=audio,
                sr=self.sample_rate,
                hop_length=self.hop_length,
            ),
        )
        return tonnetz
    
    def extract_spectral_rolloff(self, audio: np.ndarray) -> np.ndarray:
        """Extract spectral rolloff from audio.
        
        Args:
            audio: Input audio array
            
        Returns:
            np.ndarray: Spectral rolloff
        """
        rolloff = librosa.feature.spectral_rolloff(
            y=audio,
            sr=self.sample_rate,
            hop_length=self.hop_length,
        )
        return rolloff
    
    def extract_all_features(self, audio: np.ndarray) -> dict:
        """Extract all available features from audio.
        
        Args:
            audio: Input audio array
            
        Returns:
            dict: Dictionary containing all extracted features
        """
        features = {
            'mel_spectrogram': self.extract_mel_spectrogram(audio),
            'mfcc': self.extract_mfcc(audio),
            'spectral_centroid': self.extract_spectral_centroid(audio),
            'zero_crossing_rate': self.extract_zero_crossing_rate(audio),
            'chroma': self.extract_chroma(audio),
            'tonnetz': self.extract_tonnetz(audio),
            'spectral_rolloff': self.extract_spectral_rolloff(audio),
        }
        return features


class TorchAudioFeatureExtractor:
    """PyTorch-based audio feature extraction for GPU acceleration."""
    
    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 128,
        hop_length: int = 512,
        n_fft: int = 2048,
        fmin: float = 0.0,
        fmax: Optional[float] = None,
    ):
        """Initialize PyTorch feature extractor.
        
        Args:
            sample_rate: Target sample rate
            n_mels: Number of mel filter banks
            hop_length: Hop length for STFT
            n_fft: FFT window size
            fmin: Minimum frequency for mel filters
            fmax: Maximum frequency for mel filters
        """
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.hop_length = hop_length
        self.n_fft = n_fft
        self.fmin = fmin
        self.fmax = fmax or sample_rate // 2
        
        # Initialize mel scale
        self.mel_scale = torchaudio.transforms.MelScale(
            n_mels=n_mels,
            sample_rate=sample_rate,
            f_min=fmin,
            f_max=self.fmax,
            n_stft=n_fft // 2 + 1,
        )
        
        # Initialize mel spectrogram transform
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=fmin,
            f_max=self.fmax,
        )
    
    def extract_mel_spectrogram(self, audio: torch.Tensor) -> torch.Tensor:
        """Extract mel spectrogram from audio tensor.
        
        Args:
            audio: Input audio tensor
            
        Returns:
            torch.Tensor: Mel spectrogram
        """
        mel_spec = self.mel_transform(audio)
        mel_spec_db = torchaudio.transforms.AmplitudeToDB()(mel_spec)
        return mel_spec_db
    
    def extract_spectrogram(self, audio: torch.Tensor) -> torch.Tensor:
        """Extract linear spectrogram from audio tensor.
        
        Args:
            audio: Input audio tensor
            
        Returns:
            torch.Tensor: Linear spectrogram
        """
        stft = torch.stft(
            audio,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            return_complex=True,
        )
        magnitude = torch.abs(stft)
        return magnitude
