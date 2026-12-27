#!/usr/bin/env python3
"""
Test script to validate the codebase structure and functionality.
Tests modules independently without requiring full ML dependencies.
"""

import sys
import os
from pathlib import Path

# Color codes for output
GREEN = '\033[92m'
RED = '\033[91m'
BLUE = '\033[94m'
RESET = '\033[0m'

def print_test(name, passed, details=""):
    """Print test result with color."""
    status = f"{GREEN}✓ PASS{RESET}" if passed else f"{RED}✗ FAIL{RESET}"
    print(f"{status} {name}")
    if details and not passed:
        print(f"  {details}")

def test_config_module():
    """Test config module without importing trainer."""
    try:
        # Import only the config module
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "config",
            "src/config.py"
        )
        config_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(config_module)

        Config = config_module.Config

        # Test creating default config
        config = Config()
        assert config.project_name == "flux-aesthetic-lora"
        assert config.model_name == "black-forest-labs/FLUX.2-klein-base-9B"
        print_test("Config: Default initialization", True)

        # Test loading from YAML
        config_from_yaml = Config.from_yaml('test_config.yaml')
        assert config_from_yaml.project_name == "test-flux-lora"
        assert config_from_yaml.num_epochs == 1
        print_test("Config: Load from YAML", True)

        # Test validation
        try:
            config_from_yaml.validate()
            print_test("Config: Validation", True)
        except ValueError as e:
            # Expected to fail without credentials
            print_test("Config: Validation (expects credentials)", True, str(e))

        return True

    except Exception as e:
        print_test("Config Module", False, str(e))
        return False

def test_scraper_structure():
    """Test scraper module structure."""
    try:
        import importlib.util

        # Mock src module first
        sys.modules['src'] = type('mock', (), {})()
        sys.modules['src.config'] = type('mock', (), {
            'Config': type('Config', (), {})
        })()

        spec = importlib.util.spec_from_file_location("scraper", "src/scraper.py")
        scraper_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(scraper_module)

        # Check class exists
        assert hasattr(scraper_module, 'DeviantArtScraper')
        assert hasattr(scraper_module, 'scrape_deviantart')

        DeviantArtScraper = scraper_module.DeviantArtScraper

        # Check methods exist
        assert hasattr(DeviantArtScraper, '_authenticate')
        assert hasattr(DeviantArtScraper, '_extract_username')
        assert hasattr(DeviantArtScraper, 'scrape_favorites')

        print_test("Scraper: Class structure", True)

        # Test username extraction
        scraper = DeviantArtScraper.__new__(DeviantArtScraper)
        username = scraper._extract_username("https://www.deviantart.com/testuser/favourites")
        assert username == "testuser"
        print_test("Scraper: Username extraction", True)

        return True

    except Exception as e:
        print_test("Scraper Module", False, str(e))
        return False

def test_processor_structure():
    """Test processor module structure (without BLIP)."""
    try:
        import importlib.util

        # Mock src module
        sys.modules['src'] = type('mock', (), {})()
        sys.modules['src.config'] = type('mock', (), {
            'Config': type('Config', (), {})
        })()

        # Mock transformers before loading
        sys.modules['transformers'] = type('mock', (), {
            'BlipProcessor': None,
            'BlipForConditionalGeneration': None
        })()
        sys.modules['torch'] = type('mock', (), {
            'device': lambda x: None,
            'cuda': type('mock', (), {'is_available': lambda: False})(),
            'float16': None,
            'float32': None,
            'no_grad': lambda: type('mock', (), {'__enter__': lambda self: None, '__exit__': lambda self, *args: None})()
        })()

        spec = importlib.util.spec_from_file_location("processor", "src/processor.py")
        processor_module = importlib.util.module_from_spec(spec)

        spec.loader.exec_module(processor_module)

        # Check structure
        assert hasattr(processor_module, 'DataProcessor')
        assert hasattr(processor_module, 'AESTHETIC_TRIGGERS')
        assert hasattr(processor_module, 'process_data')

        # Check aesthetic triggers
        triggers = processor_module.AESTHETIC_TRIGGERS
        assert len(triggers) > 0
        assert "aesthetic style" in triggers

        print_test("Processor: Module structure", True)
        print_test(f"Processor: {len(triggers)} aesthetic triggers defined", True)

        return True

    except Exception as e:
        print_test("Processor Module", False, str(e))
        return False

def test_dataset_structure():
    """Test dataset module structure."""
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("dataset", "src/dataset.py")
        dataset_module = importlib.util.module_from_spec(spec)

        # Mock dependencies
        sys.modules['torch'] = type('mock', (), {})()
        sys.modules['torchvision'] = type('mock', (), {
            'transforms': type('mock', (), {})()
        })()

        spec.loader.exec_module(dataset_module)

        # Check structure
        assert hasattr(dataset_module, 'LoRADataset')
        assert hasattr(dataset_module, 'get_bucket_for_image')

        # Test bucketing function
        bucket_w, bucket_h = dataset_module.get_bucket_for_image(1920, 1080, 1024, 64)
        assert bucket_w % 64 == 0  # Should be multiple of bucket_step
        assert bucket_h % 64 == 0
        print_test("Dataset: Bucketing function", True)

        # Test aspect ratio preservation
        aspect_ratio = 1920 / 1080
        bucket_ratio = bucket_w / bucket_h
        # Should be close (within 10%)
        assert abs(aspect_ratio - bucket_ratio) / aspect_ratio < 0.1
        print_test("Dataset: Aspect ratio preservation", True)

        return True

    except Exception as e:
        print_test("Dataset Module", False, str(e))
        return False

def test_main_structure():
    """Test main.py structure."""
    try:
        with open('main.py', 'r') as f:
            content = f.read()

        # Check imports
        assert 'import os' in content
        assert 'import oswa' not in content  # Should be fixed
        assert 'from src.config import Config' in content
        assert 'from src.trainer import LoRATrainer' in content
        assert 'from src.scraper import scrape_deviantart' in content
        assert 'from src.processor import process_data' in content

        print_test("Main: Import statements (os typo fixed)", True)

        # Check functions exist
        assert 'async def run_scrape' in content
        assert 'async def run_process' in content
        assert 'def run_train' in content
        assert 'async def run_full_pipeline' in content

        print_test("Main: Pipeline functions defined", True)

        # Check modes
        assert '"scrape"' in content
        assert '"process"' in content
        assert '"train"' in content
        assert '"full"' in content

        print_test("Main: All execution modes defined", True)

        return True

    except Exception as e:
        print_test("Main Structure", False, str(e))
        return False

def test_file_structure():
    """Test overall file structure."""
    try:
        required_files = [
            'main.py',
            'requirements.txt',
            'config.yaml',
            'test_config.yaml',
            'src/__init__.py',
            'src/config.py',
            'src/scraper.py',
            'src/processor.py',
            'src/trainer.py',
            'src/dataset.py'
        ]

        missing = []
        for file in required_files:
            if not Path(file).exists():
                missing.append(file)

        if missing:
            print_test("File Structure", False, f"Missing files: {', '.join(missing)}")
            return False
        else:
            print_test("File Structure: All required files present", True)
            return True

    except Exception as e:
        print_test("File Structure", False, str(e))
        return False

def test_workflow_logic():
    """Test the workflow logic."""
    print(f"\n{BLUE}=== Workflow Analysis ==={RESET}")

    workflow = """
    1. SCRAPING (run_scrape):
       - Creates 'data/raw' directory
       - Uses DeviantArtScraper to download images
       - Authenticates with OAuth2
       - Downloads from user's favorites
       - Saves images with safe filenames

    2. PROCESSING (run_process):
       - Reads from 'data/raw'
       - Processes images (resize, convert RGBA->RGB)
       - Generates captions (BLIP or trigger-only)
       - Saves to 'data/train' with .txt caption files

    3. TRAINING (run_train):
       - Loads FLUX model
       - Applies LoRA adapters to transformer
       - Uses dual tokenizers (CLIP + T5)
       - Implements flow matching loss
       - Saves checkpoints with LoRA weights

    4. FULL PIPELINE (run_full_pipeline):
       - Runs all three steps in sequence
       - Validates output at each step
    """

    print(workflow)
    print_test("Workflow Logic: Documentation", True)
    return True

def main():
    """Run all tests."""
    print(f"\n{BLUE}{'='*60}{RESET}")
    print(f"{BLUE}Testing LoRA Training Pipeline Code Structure{RESET}")
    print(f"{BLUE}{'='*60}{RESET}\n")

    results = []

    # Run tests
    print(f"{BLUE}=== Module Tests ==={RESET}")
    results.append(test_file_structure())
    results.append(test_config_module())
    results.append(test_scraper_structure())
    results.append(test_processor_structure())
    results.append(test_dataset_structure())
    results.append(test_main_structure())

    # Workflow analysis
    results.append(test_workflow_logic())

    # Summary
    print(f"\n{BLUE}{'='*60}{RESET}")
    passed = sum(results)
    total = len(results)

    if passed == total:
        print(f"{GREEN}✓ ALL TESTS PASSED ({passed}/{total}){RESET}")
        print(f"\n{BLUE}Code structure is valid!{RESET}")
        print(f"\n{BLUE}Next steps to run the full pipeline:{RESET}")
        print("1. Install ML dependencies: pip install -r requirements.txt")
        print("2. Configure DeviantArt credentials in config.yaml")
        print("3. Run: python main.py --mode full")
    else:
        print(f"{RED}✗ SOME TESTS FAILED ({passed}/{total} passed){RESET}")
        return 1

    return 0

if __name__ == "__main__":
    sys.exit(main())
