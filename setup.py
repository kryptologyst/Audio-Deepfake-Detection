#!/usr/bin/env python3
"""Setup script for audio deepfake detection project."""

import subprocess
import sys
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors."""
    print(f"Running: {description}")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False

def main():
    """Main setup function."""
    print("🎵 Audio Deepfake Detection - Setup Script")
    print("=" * 50)
    
    # Check Python version
    if sys.version_info < (3, 10):
        print("✗ Python 3.10 or higher is required")
        sys.exit(1)
    
    print(f"✓ Python {sys.version_info.major}.{sys.version_info.minor} detected")
    
    # Install dependencies
    print("\n📦 Installing dependencies...")
    
    commands = [
        ("pip install --upgrade pip", "Upgrading pip"),
        ("pip install -e .", "Installing project in development mode"),
        ("pip install -e .[dev]", "Installing development dependencies"),
    ]
    
    for command, description in commands:
        if not run_command(command, description):
            print(f"Warning: {description} failed, but continuing...")
    
    # Create necessary directories
    print("\n📁 Creating directories...")
    directories = [
        "data/wav",
        "checkpoints",
        "logs",
        "assets",
        "notebooks",
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created directory: {directory}")
    
    # Generate synthetic dataset
    print("\n🎲 Generating synthetic dataset...")
    try:
        from src.data import generate_synthetic_dataset
        generate_synthetic_dataset(
            output_dir="data",
            num_real=100,
            num_fake=100,
            duration=5.0,
            sample_rate=16000,
        )
        print("✓ Synthetic dataset generated successfully")
    except Exception as e:
        print(f"✗ Failed to generate synthetic dataset: {e}")
    
    # Run tests
    print("\n🧪 Running tests...")
    if run_command("python -m pytest tests/ -v", "Running unit tests"):
        print("✓ All tests passed")
    else:
        print("⚠ Some tests failed, but setup completed")
    
    # Final message
    print("\n" + "=" * 50)
    print("🎉 Setup completed!")
    print("\nNext steps:")
    print("1. Run the training script: python scripts/train.py")
    print("2. Launch the demo: streamlit run demo/streamlit_app.py")
    print("3. Check the notebook: jupyter notebook notebooks/quick_start.ipynb")
    print("\nFor more information, see README.md")

if __name__ == "__main__":
    main()
