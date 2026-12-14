# Project Structure

Clean, organized structure for the FLUX LoRA training pipeline.

## Directory Layout

```
flux-lora-training/
│
├── README.md                    # Main documentation (start here!)
├── requirements.txt             # Python dependencies
├── main.py                      # Main entry point
│
├── config.yaml                  # Configuration template
├── runpod_config.yaml           # RunPod-optimized config
│
├── src/                         # Source code
│   ├── __init__.py             # Package init (lazy imports)
│   ├── config.py               # Configuration management
│   ├── scraper.py              # DeviantArt OAuth2 scraper
│   ├── processor.py            # Image processing & captioning
│   ├── dataset.py              # PyTorch dataset with bucketing
│   ├── trainer.py              # FLUX LoRA trainer
│   └── cloud_storage.py        # GCS integration
│
├── docs/                        # Documentation
│   ├── RUNPOD_DEPLOYMENT.md    # Complete RunPod guide
│   ├── VALIDATION_REPORT.md    # Code validation results
│   └── PROJECT_STRUCTURE.md    # This file
│
├── tests/                       # Testing & validation
│   ├── test_code.py            # Module tests
│   ├── validate_pipeline.py    # End-to-end validation
│   └── test_config.yaml        # Test configuration
│
├── Dockerfile                   # Container definition
├── setup_cloud.sh              # Cloud environment setup
└── runpod_quickstart.sh        # Interactive quick start
```

## File Descriptions

### Root Files

- **README.md** - Main documentation with quick start, usage, and examples
- **main.py** - CLI entry point for running scrape/process/train modes
- **requirements.txt** - All Python dependencies
- **config.yaml** - Configuration template (don't commit credentials!)
- **runpod_config.yaml** - RunPod-optimized configuration
- **.gitignore** - Ignore credentials, outputs, and generated files

### Source Code (`src/`)

- **config.py** - Type-safe configuration with YAML support and validation
- **scraper.py** - Async DeviantArt API client with OAuth2 authentication
- **processor.py** - Image processing with optional BLIP captioning
- **dataset.py** - PyTorch dataset with aspect ratio bucketing
- **trainer.py** - FLUX LoRA trainer with flow matching loss
- **cloud_storage.py** - GCS integration for automatic checkpoint upload
- **__init__.py** - Package initialization with lazy imports

### Documentation (`docs/`)

- **RUNPOD_DEPLOYMENT.md** - Complete guide for deploying on RunPod
  - Environment setup
  - GCS configuration
  - Cost estimates
  - Troubleshooting
- **VALIDATION_REPORT.md** - Code testing and validation results
  - Bugs fixed
  - Tests passed
  - Workflow validation
- **PROJECT_STRUCTURE.md** - This file

### Tests (`tests/`)

- **validate_pipeline.py** - End-to-end pipeline validation
  - Creates test environment
  - Tests image processing
  - Validates workflow
- **test_code.py** - Module-level tests
  - Config loading
  - Scraper structure
  - Dataset bucketing
- **test_config.yaml** - Test configuration with small dataset

### Deployment Scripts

- **setup_cloud.sh** - Automated cloud environment setup
  - Installs dependencies
  - Configures from env variables
  - Tests GPU and credentials
- **runpod_quickstart.sh** - Interactive quick start menu
  - One-command deployment
  - Environment validation
  - Training launcher
- **Dockerfile** - Container for custom RunPod images

## Usage Patterns

### Local Development

```bash
# Install and test
pip install -r requirements.txt
python tests/validate_pipeline.py

# Run training
python main.py --mode full --config config.yaml
```

### RunPod Deployment

```bash
# In RunPod terminal
cd /workspace
git clone <repo> flux-lora-training
cd flux-lora-training
bash runpod_quickstart.sh
```

### Testing

```bash
# Run validation
python tests/validate_pipeline.py

# Run module tests
python tests/test_code.py

# Test with small dataset
python main.py --mode full --config tests/test_config.yaml
```

## What's Ignored (.gitignore)

### Never Commit
- `gcs-credentials.json` - GCS service account credentials
- `*credentials*.json` - Any credential files
- `my_config.yaml` - Personal configuration with real credentials
- `.env` - Environment variables

### Generated During Use
- `data/` - Downloaded and processed images
- `outputs/` - Model checkpoints and validation images
- `venv/` - Virtual environment
- `__pycache__/` - Python cache
- `*.log` - Log files
- `wandb/` - W&B experiment tracking

### Keep for Reference
- `config.yaml` - Template configuration (no credentials)
- `diffusion.ipynb` - Source notebook (optional)

## Design Principles

1. **Separation of Concerns**
   - Docs in `docs/`
   - Tests in `tests/`
   - Source in `src/`

2. **Self-Documenting**
   - Clear file names
   - Organized structure
   - README links to detailed docs

3. **Security First**
   - No credentials in git
   - Templates for configuration
   - Environment variable support

4. **Easy Deployment**
   - One-command scripts
   - Docker support
   - Clear prerequisites

## Next Steps

1. **First Time Setup**
   ```bash
   python tests/validate_pipeline.py
   ```

2. **Local Development**
   ```bash
   cp config.yaml my_config.yaml
   # Edit my_config.yaml with your credentials
   python main.py --mode full --config my_config.yaml
   ```

3. **Cloud Deployment**
   ```bash
   # See docs/RUNPOD_DEPLOYMENT.md
   bash runpod_quickstart.sh
   ```

---

**Questions?** Check [README.md](../README.md) or [RUNPOD_DEPLOYMENT.md](RUNPOD_DEPLOYMENT.md)
