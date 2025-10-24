"""
Core image enhancement module with traditional and modern techniques.
"""

import logging
from typing import Tuple, Optional, Union, List
import numpy as np
import cv2
from PIL import Image, ImageEnhance
import torch
import torchvision.transforms as transforms
from skimage import exposure, filters, restoration
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt
from dataclasses import dataclass

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class EnhancementConfig:
    """Configuration class for image enhancement parameters."""
    
    # Histogram equalization
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: Tuple[int, int] = (8, 8)
    
    # Brightness and contrast
    contrast_alpha: float = 1.5
    brightness_beta: int = 30
    
    # Sharpening
    sharpen_strength: float = 1.0
    
    # Denoising
    denoise_strength: float = 10.0
    
    # Gamma correction
    gamma_value: float = 1.2


class ImageEnhancer:
    """
    A comprehensive image enhancement class supporting multiple techniques.
    
    This class provides both traditional computer vision methods and modern
    deep learning approaches for image enhancement.
    """
    
    def __init__(self, config: Optional[EnhancementConfig] = None):
        """
        Initialize the ImageEnhancer.
        
        Args:
            config: Enhancement configuration parameters. If None, uses defaults.
        """
        self.config = config or EnhancementConfig()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"ImageEnhancer initialized with device: {self.device}")
    
    def load_image(self, image_path: str) -> np.ndarray:
        """
        Load an image from file path.
        
        Args:
            image_path: Path to the image file.
            
        Returns:
            Loaded image as numpy array in RGB format.
            
        Raises:
            FileNotFoundError: If image file doesn't exist.
            ValueError: If image cannot be loaded.
        """
        try:
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image from {image_path}")
            
            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            logger.info(f"Successfully loaded image: {image_path}")
            return image_rgb
        except Exception as e:
            logger.error(f"Error loading image {image_path}: {str(e)}")
            raise
    
    def histogram_equalization(self, image: np.ndarray) -> np.ndarray:
        """
        Apply histogram equalization to improve image contrast.
        
        Args:
            image: Input image as numpy array.
            
        Returns:
            Histogram equalized image.
        """
        if len(image.shape) == 3:
            # Convert to grayscale for histogram equalization
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            hist_eq = cv2.equalizeHist(gray)
            return hist_eq
        else:
            return cv2.equalizeHist(image)
    
    def clahe_enhancement(self, image: np.ndarray) -> np.ndarray:
        """
        Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).
        
        Args:
            image: Input image as numpy array.
            
        Returns:
            CLAHE enhanced image.
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        clahe = cv2.createCLAHE(
            clipLimit=self.config.clahe_clip_limit,
            tileGridSize=self.config.clahe_tile_grid_size
        )
        return clahe.apply(gray)
    
    def sharpen_image(self, image: np.ndarray, strength: Optional[float] = None) -> np.ndarray:
        """
        Apply image sharpening using kernel convolution.
        
        Args:
            image: Input image as numpy array.
            strength: Sharpening strength multiplier.
            
        Returns:
            Sharpened image.
        """
        strength = strength or self.config.sharpen_strength
        
        # Create sharpening kernel
        kernel = np.array([
            [0, -strength, 0],
            [-strength, 1 + 4 * strength, -strength],
            [0, -strength, 0]
        ])
        
        return cv2.filter2D(image, -1, kernel)
    
    def adjust_brightness_contrast(
        self, 
        image: np.ndarray, 
        alpha: Optional[float] = None, 
        beta: Optional[int] = None
    ) -> np.ndarray:
        """
        Adjust image brightness and contrast.
        
        Args:
            image: Input image as numpy array.
            alpha: Contrast control (1.0-3.0).
            beta: Brightness control (0-100).
            
        Returns:
            Brightness and contrast adjusted image.
        """
        alpha = alpha or self.config.contrast_alpha
        beta = beta or self.config.brightness_beta
        
        return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    
    def gamma_correction(self, image: np.ndarray, gamma: Optional[float] = None) -> np.ndarray:
        """
        Apply gamma correction to adjust image brightness.
        
        Args:
            image: Input image as numpy array.
            gamma: Gamma value for correction.
            
        Returns:
            Gamma corrected image.
        """
        gamma = gamma or self.config.gamma_value
        
        # Build lookup table
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype("uint8")
        
        return cv2.LUT(image, table)
    
    def denoise_image(self, image: np.ndarray, strength: Optional[float] = None) -> np.ndarray:
        """
        Apply denoising to reduce image noise.
        
        Args:
            image: Input image as numpy array.
            strength: Denoising strength.
            
        Returns:
            Denoised image.
        """
        strength = strength or self.config.denoise_strength
        
        if len(image.shape) == 3:
            return cv2.fastNlMeansDenoisingColored(image, None, strength, strength, 7, 21)
        else:
            return cv2.fastNlMeansDenoising(image, None, strength, 7, 21)
    
    def enhance_with_skimage(self, image: np.ndarray) -> np.ndarray:
        """
        Apply advanced enhancement techniques using scikit-image.
        
        Args:
            image: Input image as numpy array.
            
        Returns:
            Enhanced image using scikit-image methods.
        """
        # Apply adaptive histogram equalization
        enhanced = exposure.equalize_adapthist(image, clip_limit=0.03)
        
        # Apply unsharp masking
        enhanced = filters.unsharp_mask(enhanced, radius=1, amount=1)
        
        return (enhanced * 255).astype(np.uint8)
    
    def apply_all_enhancements(self, image: np.ndarray) -> dict:
        """
        Apply all enhancement techniques to an image.
        
        Args:
            image: Input image as numpy array.
            
        Returns:
            Dictionary containing all enhanced versions of the image.
        """
        enhancements = {
            'original': image,
            'histogram_eq': self.histogram_equalization(image),
            'clahe': self.clahe_enhancement(image),
            'sharpened': self.sharpen_image(image),
            'brightness_contrast': self.adjust_brightness_contrast(image),
            'gamma_corrected': self.gamma_correction(image),
            'denoised': self.denoise_image(image),
            'skimage_enhanced': self.enhance_with_skimage(image)
        }
        
        logger.info(f"Applied {len(enhancements)} enhancement techniques")
        return enhancements
    
    def calculate_metrics(self, original: np.ndarray, enhanced: np.ndarray) -> dict:
        """
        Calculate image quality metrics.
        
        Args:
            original: Original image.
            enhanced: Enhanced image.
            
        Returns:
            Dictionary containing quality metrics.
        """
        # Convert to grayscale for SSIM calculation
        if len(original.shape) == 3:
            orig_gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
            enh_gray = cv2.cvtColor(enhanced, cv2.COLOR_RGB2GRAY)
        else:
            orig_gray = original
            enh_gray = enhanced
        
        # Calculate SSIM
        ssim_score = ssim(orig_gray, enh_gray, data_range=255)
        
        # Calculate PSNR
        mse = np.mean((orig_gray.astype(float) - enh_gray.astype(float)) ** 2)
        psnr = 20 * np.log10(255.0 / np.sqrt(mse)) if mse > 0 else float('inf')
        
        return {
            'ssim': ssim_score,
            'psnr': psnr,
            'mse': mse
        }
    
    def visualize_results(self, enhancements: dict, save_path: Optional[str] = None) -> None:
        """
        Visualize all enhancement results in a grid layout.
        
        Args:
            enhancements: Dictionary of enhanced images.
            save_path: Optional path to save the visualization.
        """
        n_images = len(enhancements)
        cols = 3
        rows = (n_images + cols - 1) // cols
        
        plt.figure(figsize=(15, 5 * rows))
        
        for i, (name, image) in enumerate(enhancements.items(), 1):
            plt.subplot(rows, cols, i)
            
            if len(image.shape) == 2:  # Grayscale
                plt.imshow(image, cmap='gray')
            else:  # Color
                plt.imshow(image)
            
            plt.title(name.replace('_', ' ').title())
            plt.axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Visualization saved to {save_path}")
        
        plt.show()


def create_synthetic_image(size: Tuple[int, int] = (256, 256)) -> np.ndarray:
    """
    Create a synthetic low-quality image for demonstration purposes.
    
    Args:
        size: Image dimensions (height, width).
        
    Returns:
        Synthetic image with various quality issues.
    """
    # Create base image with gradients
    y, x = np.ogrid[:size[0], :size[1]]
    
    # Create multiple gradients
    gradient1 = (x / size[1]) * 255
    gradient2 = (y / size[0]) * 255
    gradient3 = np.sin(x * 0.1) * np.cos(y * 0.1) * 50 + 128
    
    # Combine gradients
    base_image = (gradient1 * 0.4 + gradient2 * 0.3 + gradient3 * 0.3).astype(np.uint8)
    
    # Add noise
    noise = np.random.normal(0, 20, size).astype(np.int16)
    noisy_image = np.clip(base_image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    # Reduce contrast and brightness
    low_contrast = cv2.convertScaleAbs(noisy_image, alpha=0.6, beta=-30)
    
    # Add some blur
    blurred = cv2.GaussianBlur(low_contrast, (5, 5), 0)
    
    # Convert to 3-channel RGB
    rgb_image = cv2.cvtColor(blurred, cv2.COLOR_GRAY2RGB)
    
    return rgb_image
