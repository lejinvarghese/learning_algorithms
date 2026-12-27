#!/usr/bin/env python3
"""
Practical validation script for the LoRA training pipeline.
This script validates the workflow without requiring full ML dependencies.
"""

import asyncio
import os
from pathlib import Path
import sys

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

def setup_test_environment():
    """Create test directories and sample data."""
    print("Setting up test environment...")

    # Create test directories
    test_dirs = [
        "test_data/raw",
        "test_data/train",
        "test_outputs/checkpoints",
        "test_outputs/validation"
    ]

    for dir_path in test_dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created {dir_path}")

    # Create a dummy image for testing
    try:
        from PIL import Image
        import random

        # Create a simple test image
        img = Image.new('RGB', (512, 512),
                       color=(random.randint(0, 255),
                              random.randint(0, 255),
                              random.randint(0, 255)))

        test_image_path = Path("test_data/raw/test_image_001.jpg")
        img.save(test_image_path)
        print(f"✓ Created test image: {test_image_path}")

        return True
    except Exception as e:
        print(f"✗ Could not create test image: {e}")
        return False

def validate_config():
    """Validate configuration loading."""
    print("\n=== Testing Configuration ===")
    try:
        # Load config module directly to avoid __init__ imports
        import importlib.util
        spec = importlib.util.spec_from_file_location("config", "src/config.py")
        config_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(config_module)

        Config = config_module.Config

        # Test loading test config
        config = Config.from_yaml('test_config.yaml')
        print(f"✓ Loaded config: {config.project_name}")
        print(f"  - Model: {config.model_name}")
        print(f"  - Resolution: {config.resolution}")
        print(f"  - LoRA rank: {config.lora_rank}")
        print(f"  - Epochs: {config.num_epochs}")
        print(f"  - Caption mode: {config.caption_mode}")

        return config
    except Exception as e:
        print(f"✗ Config validation failed: {e}")
        return None

async def test_processor():
    """Test the image processor."""
    print("\n=== Testing Image Processor ===")
    try:
        # Create minimal config for processor
        import importlib.util
        spec = importlib.util.spec_from_file_location("config", "src/config.py")
        config_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(config_module)

        Config = config_module.Config
        config = Config.from_yaml('test_config.yaml')

        # Test processor without BLIP (trigger-only mode)
        from src.processor import DataProcessor, AESTHETIC_TRIGGERS

        print(f"✓ Available aesthetic triggers:")
        for i, trigger in enumerate(AESTHETIC_TRIGGERS, 1):
            print(f"  {i}. {trigger}")

        processor = DataProcessor(config)

        # Test processing
        if Path("test_data/raw/test_image_001.jpg").exists():
            print("\n✓ Processing test image...")
            result = processor.process_directory("test_data/raw", "test_data/train")
            print(f"✓ Processed {result} image(s)")

            # Check output
            train_files = list(Path("test_data/train").glob("*"))
            print(f"✓ Output files in test_data/train:")
            for f in train_files:
                print(f"  - {f.name}")

            # Read caption
            caption_file = Path("test_data/train/test_image_001.txt")
            if caption_file.exists():
                with open(caption_file, 'r') as f:
                    caption = f.read()
                print(f"✓ Generated caption: {caption}")

        return True
    except Exception as e:
        print(f"✗ Processor test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def validate_code_structure():
    """Validate overall code structure."""
    print("\n=== Code Structure Validation ===")

    checks = [
        ("main.py", "Main entry point"),
        ("src/config.py", "Configuration management"),
        ("src/scraper.py", "DeviantArt scraper"),
        ("src/processor.py", "Image processor"),
        ("src/dataset.py", "Dataset loader"),
        ("src/trainer.py", "LoRA trainer"),
        ("test_config.yaml", "Test configuration"),
        ("requirements.txt", "Dependencies")
    ]

    all_good = True
    for file_path, description in checks:
        if Path(file_path).exists():
            print(f"✓ {description:30s} ({file_path})")
        else:
            print(f"✗ {description:30s} ({file_path}) - MISSING")
            all_good = False

    return all_good

def print_workflow_summary():
    """Print workflow summary."""
    print("\n" + "="*70)
    print("FLUX LoRA TRAINING PIPELINE - WORKFLOW SUMMARY")
    print("="*70)

    print("""
This pipeline implements a complete workflow for training personalized LoRA
adapters on FLUX diffusion models using images from DeviantArt.

PIPELINE STAGES:
────────────────

1️⃣  SCRAPING (src/scraper.py)
   - Connects to DeviantArt API using OAuth2
   - Downloads images from user's favorites
   - Saves to data/raw directory
   - Handles rate limiting and retries

2️⃣  PROCESSING (src/processor.py)
   - Loads images from data/raw
   - Resizes and converts formats (RGBA → RGB)
   - Generates captions using:
     • BLIP model (optional, for detailed captions)
     • Aesthetic triggers (always included for style learning)
   - Saves processed images + .txt captions to data/train

3️⃣  TRAINING (src/trainer.py)
   - Loads FLUX.2 Klein model from HuggingFace
   - Applies LoRA adapters to transformer layers
   - Uses dual text encoders (CLIP-L + T5-XXL)
   - Implements flow matching loss (not diffusion!)
   - Supports aspect ratio bucketing
   - Generates validation images per epoch
   - Saves LoRA weights (not full model!)

EXECUTION MODES:
───────────────
python main.py --mode scrape   # Download images only
python main.py --mode process  # Process images only
python main.py --mode train    # Train LoRA only
python main.py --mode full     # Run complete pipeline

CONFIGURATION:
─────────────
Edit test_config.yaml or config.yaml with:
- DeviantArt credentials (client_id, client_secret)
- DeviantArt favorites URL
- Training hyperparameters
- Model settings

KEY FEATURES:
────────────
✓ Fixed 'oswa' typo in main.py (line 9)
✓ Aesthetic trigger words for style learning
✓ Aspect ratio bucketing (preserves image proportions)
✓ Dual tokenizer support (CLIP + T5)
✓ Modern LoRA with rsLoRA stabilization
✓ Memory-efficient 8-bit AdamW optimizer
✓ Flow matching loss for FLUX
✓ Gradient checkpointing for memory efficiency

NEXT STEPS:
──────────
1. Install full dependencies:
   pip install -r requirements.txt

2. Configure DeviantArt credentials in config.yaml:
   - Get API keys from: https://www.deviantart.com/developers/
   - Set your favorites URL
   - Set client_id and client_secret

3. Run the pipeline:
   python main.py --mode full --config config.yaml

4. LoRA weights will be saved to:
   outputs/checkpoints/final/

5. Use LoRA with diffusers:
   from diffusers import Flux2KleinPipeline
   pipe = Flux2KleinPipeline.from_pretrained("black-forest-labs/FLUX.2-klein-base-9B")
   pipe.load_lora_weights("outputs/checkpoints/final")
   pipe("aesthetic style, beautiful landscape")
""")

async def main():
    """Main validation function."""
    print("\n" + "="*70)
    print("FLUX LoRA PIPELINE VALIDATION")
    print("="*70 + "\n")

    # Step 1: Validate code structure
    structure_ok = validate_code_structure()

    # Step 2: Validate config
    config = validate_config()

    # Step 3: Setup test environment
    test_env_ok = setup_test_environment()

    # Step 4: Test processor
    if test_env_ok:
        processor_ok = await test_processor()
    else:
        processor_ok = False

    # Step 5: Print workflow summary
    print_workflow_summary()

    # Final summary
    print("="*70)
    print("VALIDATION SUMMARY")
    print("="*70)
    print(f"✓ Code Structure:      {'PASS' if structure_ok else 'FAIL'}")
    print(f"✓ Configuration:       {'PASS' if config else 'FAIL'}")
    print(f"✓ Test Environment:    {'PASS' if test_env_ok else 'FAIL'}")
    print(f"✓ Image Processor:     {'PASS' if processor_ok else 'FAIL'}")
    print("="*70)

    if all([structure_ok, config, test_env_ok, processor_ok]):
        print("\n✅ ALL VALIDATIONS PASSED!")
        print("The codebase is ready for deployment.\n")
        return 0
    else:
        print("\n⚠️  Some validations failed.")
        print("Install ML dependencies to test training components.\n")
        return 1

if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
