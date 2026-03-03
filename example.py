#!/usr/bin/env python3
"""Example usage of the audio deepfake detection system."""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src import DeepfakeDetector
from src.data import generate_synthetic_dataset
from src.utils import set_seed

def main():
    """Demonstrate basic usage of the deepfake detection system."""
    print("🎵 Audio Deepfake Detection - Example Usage")
    print("=" * 50)
    
    # Set random seed for reproducibility
    set_seed(42)
    
    # Generate synthetic dataset if it doesn't exist
    data_dir = "data"
    meta_file = Path(data_dir) / "meta.csv"
    
    if not meta_file.exists():
        print("📁 Generating synthetic dataset...")
        generate_synthetic_dataset(
            output_dir=data_dir,
            num_real=50,
            num_fake=50,
            duration=5.0,
            sample_rate=16000,
        )
        print("✓ Synthetic dataset generated")
    else:
        print("✓ Using existing dataset")
    
    # Initialize detector
    print("\n🤖 Initializing deepfake detector...")
    detector = DeepfakeDetector(model_type="cnn_baseline")
    
    # Display model info
    model_info = detector.get_model_info()
    print(f"Model Type: {model_info['model_type']}")
    print(f"Device: {model_info['device']}")
    print(f"Parameters: {model_info['total_parameters']:,}")
    
    # Test with sample files
    print("\n🔍 Testing with sample audio files...")
    
    test_files = [
        "data/real/real_000.wav",
        "data/fake/fake_000.wav",
        "data/real/real_001.wav",
        "data/fake/fake_001.wav",
    ]
    
    for i, file_path in enumerate(test_files):
        if Path(file_path).exists():
            print(f"\n{i+1}. Analyzing: {Path(file_path).name}")
            
            try:
                results = detector.predict(file_path)
                
                print(f"   Prediction: {results['prediction'].upper()}")
                print(f"   Fake Probability: {results['probability']:.3f}")
                print(f"   Confidence: {results['confidence']:.3f}")
                
                # Check if prediction matches expected label
                expected_label = "fake" if "fake" in file_path else "real"
                is_correct = results['prediction'] == expected_label
                print(f"   Correct: {'✓' if is_correct else '✗'}")
                
            except Exception as e:
                print(f"   Error: {e}")
        else:
            print(f"\n{i+1}. File not found: {file_path}")
    
    # Batch analysis
    print("\n📊 Batch analysis...")
    existing_files = [f for f in test_files if Path(f).exists()]
    
    if existing_files:
        batch_results = detector.predict_batch(existing_files)
        
        print("Batch Results:")
        print("-" * 40)
        for file_path, result in zip(existing_files, batch_results):
            filename = Path(file_path).name
            print(f"{filename}: {result['prediction'].upper()} "
                  f"(conf: {result['confidence']:.3f})")
    
    print("\n" + "=" * 50)
    print("🎉 Example completed successfully!")
    print("\nFor more advanced usage:")
    print("- Run training: python scripts/train.py")
    print("- Launch demo: streamlit run demo/streamlit_app.py")
    print("- Check notebook: jupyter notebook notebooks/quick_start.ipynb")

if __name__ == "__main__":
    main()
