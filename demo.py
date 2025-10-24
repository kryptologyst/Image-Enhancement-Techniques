#!/usr/bin/env python3
"""
Demo script for Image Enhancement Techniques.
"""

import sys
from pathlib import Path
import logging

# Add src directory to path
sys.path.append(str(Path(__file__).parent / "src"))

from enhancer import ImageEnhancer, EnhancementConfig, create_synthetic_image
from advanced_enhancer import AdvancedEnhancer
from data_generator import generate_sample_data
from visualizer import EnhancementVisualizer
import cv2
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def demo_basic_enhancement():
    """Demonstrate basic enhancement techniques."""
    logger.info("=== Basic Enhancement Demo ===")
    
    # Create synthetic image
    logger.info("Creating synthetic test image...")
    synthetic_image = create_synthetic_image((512, 512))
    
    # Initialize enhancer
    config = EnhancementConfig(
        clahe_clip_limit=2.5,
        contrast_alpha=1.8,
        brightness_beta=40,
        gamma_value=1.3
    )
    enhancer = ImageEnhancer(config)
    
    # Apply enhancements
    logger.info("Applying enhancement techniques...")
    enhancements = enhancer.apply_all_enhancements(synthetic_image)
    
    # Create visualizations
    logger.info("Creating visualizations...")
    visualizer = EnhancementVisualizer()
    visualizer.plot_enhancement_grid(enhancements, "demo_basic_enhancement.png")
    
    logger.info("Basic enhancement demo completed!")
    return enhancements


def demo_advanced_enhancement():
    """Demonstrate advanced enhancement techniques."""
    logger.info("=== Advanced Enhancement Demo ===")
    
    # Generate sample data
    logger.info("Generating sample data...")
    sample_path = generate_sample_data("data/demo")
    
    # Load image
    image = cv2.imread(sample_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Initialize advanced enhancer
    advanced_enhancer = AdvancedEnhancer()
    
    # Apply advanced enhancements
    logger.info("Applying advanced enhancement techniques...")
    enhancements = advanced_enhancer.apply_all_advanced_enhancements(image_rgb)
    
    # Create comprehensive report
    logger.info("Creating enhancement report...")
    visualizer = EnhancementVisualizer()
    visualizer.create_enhancement_report(
        image_rgb, 
        enhancements, 
        save_dir="demo_advanced_report"
    )
    
    logger.info("Advanced enhancement demo completed!")
    return enhancements


def demo_comparison():
    """Demonstrate comparison between different techniques."""
    logger.info("=== Enhancement Comparison Demo ===")
    
    # Create test image
    test_image = create_synthetic_image((256, 256))
    
    # Initialize enhancers
    basic_enhancer = ImageEnhancer()
    advanced_enhancer = AdvancedEnhancer()
    
    # Apply different techniques
    basic_result = basic_enhancer.clahe_enhancement(test_image)
    advanced_result = advanced_enhancer.multi_scale_enhancement(test_image)
    
    # Create comparison
    comparison_images = {
        'original': test_image,
        'basic_clahe': basic_result,
        'advanced_multi_scale': advanced_result
    }
    
    # Visualize comparison
    visualizer = EnhancementVisualizer()
    visualizer.plot_histogram_comparison(comparison_images, "demo_comparison.png")
    
    logger.info("Enhancement comparison demo completed!")
    return comparison_images


def demo_metrics():
    """Demonstrate quality metrics calculation."""
    logger.info("=== Quality Metrics Demo ===")
    
    # Create test image
    original = create_synthetic_image((256, 256))
    
    # Initialize enhancer
    enhancer = ImageEnhancer()
    
    # Apply different enhancements
    enhancements = {
        'clahe': enhancer.clahe_enhancement(original),
        'sharpened': enhancer.sharpen_image(original),
        'brightness_contrast': enhancer.adjust_brightness_contrast(original),
        'gamma_corrected': enhancer.gamma_correction(original)
    }
    
    # Calculate metrics
    metrics = {}
    for name, enhanced in enhancements.items():
        metrics[name] = enhancer.calculate_metrics(original, enhanced)
        logger.info(f"{name}: SSIM={metrics[name]['ssim']:.3f}, PSNR={metrics[name]['psnr']:.2f}dB")
    
    # Visualize metrics
    visualizer = EnhancementVisualizer()
    visualizer.plot_metrics_comparison(metrics, "demo_metrics.png")
    
    logger.info("Quality metrics demo completed!")
    return metrics


def main():
    """Main demo function."""
    logger.info("🚀 Starting Image Enhancement Techniques Demo")
    
    try:
        # Run demos
        demo_basic_enhancement()
        demo_advanced_enhancement()
        demo_comparison()
        demo_metrics()
        
        logger.info("✅ All demos completed successfully!")
        logger.info("Check the generated files for results:")
        logger.info("- demo_basic_enhancement.png")
        logger.info("- demo_advanced_report/")
        logger.info("- demo_comparison.png")
        logger.info("- demo_metrics.png")
        
    except Exception as e:
        logger.error(f"❌ Demo failed: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
