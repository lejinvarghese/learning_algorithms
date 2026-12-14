"""
Simplified LoRA Personal Taste Training Pipeline.
"""

__version__ = "1.0.0"

# Lazy imports to avoid loading heavy dependencies unless needed
def __getattr__(name):
    """Lazy import to avoid loading heavy ML dependencies on import."""
    if name == "Config":
        from src.config import Config
        return Config
    elif name == "LoRATrainer":
        from src.trainer import LoRATrainer
        return LoRATrainer
    elif name == "scrape_deviantart":
        from src.scraper import scrape_deviantart
        return scrape_deviantart
    elif name == "process_data":
        from src.processor import process_data
        return process_data
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "Config",
    "LoRATrainer",
    "scrape_deviantart",
    "process_data"
]