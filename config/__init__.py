"""Configuration module for gesture control system."""
import os
import yaml

CONFIG_DIR = os.path.dirname(os.path.abspath(__file__))


def load_config(filename: str) -> dict:
    """Load a YAML configuration file."""
    filepath = os.path.join(CONFIG_DIR, filename)
    with open(filepath, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def load_settings() -> dict:
    """Load application settings."""
    return load_config('settings.yaml')


def load_gesture_map() -> dict:
    """Load gesture-to-action mappings."""
    return load_config('gestures.yaml')
