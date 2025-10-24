"""
Synthetic data generation for image enhancement demonstration.
"""

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from typing import Tuple, List, Optional
import os
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class SyntheticDataGenerator:
    """Generate synthetic images with various quality issues for testing enhancement techniques."""
    
    def __init__(self, output_dir: str = "data/synthetic"):
        """
        Initialize the synthetic data generator.
        
        Args:
            output_dir: Directory to save generated images.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Synthetic data generator initialized. Output directory: {self.output_dir}")
    
    def create_gradient_image(self, size: Tuple[int, int] = (256, 256)) -> np.ndarray:
        """
        Create a gradient-based synthetic image.
        
        Args:
            size: Image dimensions (height, width).
            
        Returns:
            Synthetic gradient image.
        """
        y, x = np.ogrid[:size[0], :size[1]]
        
        # Create multiple gradients
        gradient1 = (x / size[1]) * 255
        gradient2 = (y / size[0]) * 255
        gradient3 = np.sin(x * 0.1) * np.cos(y * 0.1) * 50 + 128
        
        # Combine gradients
        base_image = (gradient1 * 0.4 + gradient2 * 0.3 + gradient3 * 0.3).astype(np.uint8)
        
        # Convert to RGB
        rgb_image = cv2.cvtColor(base_image, cv2.COLOR_GRAY2RGB)
        return rgb_image
    
    def create_text_image(self, size: Tuple[int, int] = (256, 256), text: str = "Sample Text") -> np.ndarray:
        """
        Create an image with text for testing enhancement.
        
        Args:
            size: Image dimensions (height, width).
            text: Text to render in the image.
            
        Returns:
            Image with rendered text.
        """
        # Create white background
        image = Image.new('RGB', size, color='white')
        draw = ImageDraw.Draw(image)
        
        try:
            # Try to use a default font
            font = ImageFont.load_default()
        except:
            font = None
        
        # Get text bounding box
        if font:
            bbox = draw.textbbox((0, 0), text, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
        else:
            text_width, text_height = 100, 20  # Fallback dimensions
        
        # Center the text
        x = (size[0] - text_width) // 2
        y = (size[1] - text_height) // 2
        
        # Draw text
        draw.text((x, y), text, fill='black', font=font)
        
        # Convert to numpy array
        return np.array(image)
    
    def create_pattern_image(self, size: Tuple[int, int] = (256, 256)) -> np.ndarray:
        """
        Create a pattern-based synthetic image.
        
        Args:
            size: Image dimensions (height, width).
            
        Returns:
            Synthetic pattern image.
        """
        image = np.zeros(size, dtype=np.uint8)
        
        # Create checkerboard pattern
        square_size = 32
        for i in range(0, size[0], square_size):
            for j in range(0, size[1], square_size):
                if (i // square_size + j // square_size) % 2 == 0:
                    image[i:i+square_size, j:j+square_size] = 255
        
        # Convert to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        return rgb_image
    
    def add_noise(self, image: np.ndarray, noise_type: str = "gaussian", intensity: float = 0.1) -> np.ndarray:
        """
        Add noise to an image.
        
        Args:
            image: Input image.
            noise_type: Type of noise ('gaussian', 'salt_pepper', 'poisson').
            intensity: Noise intensity.
            
        Returns:
            Image with added noise.
        """
        if noise_type == "gaussian":
            noise = np.random.normal(0, intensity * 255, image.shape).astype(np.int16)
            noisy_image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        elif noise_type == "salt_pepper":
            noisy_image = image.copy()
            # Add salt noise
            salt_mask = np.random.random(image.shape[:2]) < intensity / 2
            noisy_image[salt_mask] = 255
            # Add pepper noise
            pepper_mask = np.random.random(image.shape[:2]) < intensity / 2
            noisy_image[pepper_mask] = 0
        
        elif noise_type == "poisson":
            noisy_image = np.random.poisson(image * intensity) / intensity
            noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)
        
        else:
            raise ValueError(f"Unknown noise type: {noise_type}")
        
        return noisy_image
    
    def add_blur(self, image: np.ndarray, blur_type: str = "gaussian", kernel_size: int = 5) -> np.ndarray:
        """
        Add blur to an image.
        
        Args:
            image: Input image.
            blur_type: Type of blur ('gaussian', 'motion', 'box').
            kernel_size: Size of the blur kernel.
            
        Returns:
            Blurred image.
        """
        if blur_type == "gaussian":
            return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
        elif blur_type == "motion":
            kernel = np.zeros((kernel_size, kernel_size))
            kernel[int((kernel_size-1)/2), :] = np.ones(kernel_size)
            kernel = kernel / kernel_size
            return cv2.filter2D(image, -1, kernel)
        elif blur_type == "box":
            return cv2.boxFilter(image, -1, (kernel_size, kernel_size))
        else:
            raise ValueError(f"Unknown blur type: {blur_type}")
    
    def reduce_contrast_brightness(self, image: np.ndarray, alpha: float = 0.6, beta: int = -30) -> np.ndarray:
        """
        Reduce image contrast and brightness.
        
        Args:
            image: Input image.
            alpha: Contrast multiplier.
            beta: Brightness offset.
            
        Returns:
            Image with reduced contrast and brightness.
        """
        return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    
    def create_low_quality_image(self, base_image: np.ndarray, quality_level: str = "medium") -> np.ndarray:
        """
        Create a low-quality version of an image by applying various degradations.
        
        Args:
            base_image: Original image.
            quality_level: Quality level ('low', 'medium', 'high').
            
        Returns:
            Degraded image.
        """
        degraded = base_image.copy()
        
        if quality_level == "low":
            # Heavy degradation
            degraded = self.add_noise(degraded, "gaussian", 0.15)
            degraded = self.add_blur(degraded, "gaussian", 7)
            degraded = self.reduce_contrast_brightness(degraded, 0.5, -40)
        
        elif quality_level == "medium":
            # Moderate degradation
            degraded = self.add_noise(degraded, "gaussian", 0.08)
            degraded = self.add_blur(degraded, "gaussian", 5)
            degraded = self.reduce_contrast_brightness(degraded, 0.7, -20)
        
        elif quality_level == "high":
            # Light degradation
            degraded = self.add_noise(degraded, "gaussian", 0.03)
            degraded = self.add_blur(degraded, "gaussian", 3)
            degraded = self.reduce_contrast_brightness(degraded, 0.8, -10)
        
        else:
            raise ValueError(f"Unknown quality level: {quality_level}")
        
        return degraded
    
    def generate_dataset(self, num_images: int = 10, image_size: Tuple[int, int] = (256, 256)) -> List[str]:
        """
        Generate a complete synthetic dataset.
        
        Args:
            num_images: Number of images to generate.
            image_size: Size of generated images.
            
        Returns:
            List of generated image file paths.
        """
        generated_files = []
        
        for i in range(num_images):
            # Create different types of base images
            if i % 3 == 0:
                base_image = self.create_gradient_image(image_size)
                image_type = "gradient"
            elif i % 3 == 1:
                base_image = self.create_text_image(image_size, f"Sample {i}")
                image_type = "text"
            else:
                base_image = self.create_pattern_image(image_size)
                image_type = "pattern"
            
            # Create different quality levels
            quality_levels = ["low", "medium", "high"]
            quality = quality_levels[i % len(quality_levels)]
            
            # Generate degraded version
            degraded_image = self.create_low_quality_image(base_image, quality)
            
            # Save both original and degraded versions
            original_path = self.output_dir / f"original_{image_type}_{i:03d}.png"
            degraded_path = self.output_dir / f"degraded_{image_type}_{quality}_{i:03d}.png"
            
            # Save images
            cv2.imwrite(str(original_path), cv2.cvtColor(base_image, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(degraded_path), cv2.cvtColor(degraded_image, cv2.COLOR_RGB2BGR))
            
            generated_files.extend([str(original_path), str(degraded_path)])
            
            logger.info(f"Generated image pair {i+1}/{num_images}: {image_type} ({quality} quality)")
        
        logger.info(f"Dataset generation complete. Generated {len(generated_files)} images.")
        return generated_files
    
    def create_sample_image(self) -> str:
        """
        Create a single sample image for quick testing.
        
        Returns:
            Path to the created sample image.
        """
        # Create a complex synthetic image
        base_image = self.create_gradient_image((512, 512))
        
        # Add some text
        text_image = self.create_text_image((512, 512), "Enhancement Demo")
        
        # Combine images
        combined = cv2.addWeighted(base_image, 0.7, text_image, 0.3, 0)
        
        # Add degradations
        degraded = self.create_low_quality_image(combined, "medium")
        
        # Save sample image
        sample_path = self.output_dir / "sample_image.png"
        cv2.imwrite(str(sample_path), cv2.cvtColor(degraded, cv2.COLOR_RGB2BGR))
        
        logger.info(f"Sample image created: {sample_path}")
        return str(sample_path)


def generate_sample_data(output_dir: str = "data/synthetic") -> str:
    """
    Generate sample synthetic data for demonstration.
    
    Args:
        output_dir: Directory to save generated data.
        
    Returns:
        Path to the generated sample image.
    """
    generator = SyntheticDataGenerator(output_dir)
    return generator.create_sample_image()
