"""
Configuration management for the image enhancement project.
"""

import yaml
import json
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict
import logging

logger = logging.getLogger(__name__)


@dataclass
class AppConfig:
    """Application configuration class."""
    
    # Model settings
    model_device: str = "auto"  # auto, cpu, cuda
    
    # Data settings
    data_dir: str = "data"
    output_dir: str = "output"
    max_image_size: int = 1024
    
    # Enhancement settings
    default_clahe_clip_limit: float = 2.0
    default_clahe_tile_size: int = 8
    default_contrast_alpha: float = 1.5
    default_brightness_beta: int = 30
    default_gamma: float = 1.2
    default_sharpen_strength: float = 1.0
    default_denoise_strength: float = 10.0
    
    # UI settings
    ui_theme: str = "light"
    ui_sidebar_width: int = 300
    ui_max_image_display_size: int = 512
    
    # Logging settings
    log_level: str = "INFO"
    log_file: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'AppConfig':
        """Create configuration from dictionary."""
        return cls(**config_dict)


class ConfigManager:
    """Configuration manager for loading and saving settings."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration manager.
        
        Args:
            config_path: Path to configuration file. If None, uses default.
        """
        self.config_path = config_path or "config/app_config.yaml"
        self.config = AppConfig()
    
    def load_config(self, file_path: Optional[str] = None) -> AppConfig:
        """
        Load configuration from file.
        
        Args:
            file_path: Path to configuration file.
            
        Returns:
            Loaded configuration.
        """
        file_path = file_path or self.config_path
        
        if not Path(file_path).exists():
            logger.warning(f"Config file {file_path} not found, using defaults")
            return self.config
        
        try:
            with open(file_path, 'r') as f:
                if file_path.endswith('.yaml') or file_path.endswith('.yml'):
                    config_dict = yaml.safe_load(f)
                elif file_path.endswith('.json'):
                    config_dict = json.load(f)
                else:
                    raise ValueError(f"Unsupported config file format: {file_path}")
            
            self.config = AppConfig.from_dict(config_dict)
            logger.info(f"Configuration loaded from {file_path}")
            
        except Exception as e:
            logger.error(f"Error loading config from {file_path}: {str(e)}")
            logger.info("Using default configuration")
        
        return self.config
    
    def save_config(self, config: AppConfig, file_path: Optional[str] = None) -> None:
        """
        Save configuration to file.
        
        Args:
            config: Configuration to save.
            file_path: Path to save configuration file.
        """
        file_path = file_path or self.config_path
        
        # Ensure directory exists
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        
        try:
            config_dict = config.to_dict()
            
            with open(file_path, 'w') as f:
                if file_path.endswith('.yaml') or file_path.endswith('.yml'):
                    yaml.dump(config_dict, f, default_flow_style=False, indent=2)
                elif file_path.endswith('.json'):
                    json.dump(config_dict, f, indent=2)
                else:
                    raise ValueError(f"Unsupported config file format: {file_path}")
            
            logger.info(f"Configuration saved to {file_path}")
            
        except Exception as e:
            logger.error(f"Error saving config to {file_path}: {str(e)}")
    
    def get_config(self) -> AppConfig:
        """Get current configuration."""
        return self.config
    
    def update_config(self, **kwargs) -> None:
        """Update configuration with new values."""
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
            else:
                logger.warning(f"Unknown configuration key: {key}")


def create_default_config_file(file_path: str = "config/app_config.yaml") -> None:
    """Create a default configuration file."""
    config_manager = ConfigManager()
    config_manager.save_config(config_manager.config, file_path)
    logger.info(f"Default configuration file created at {file_path}")
