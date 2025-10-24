#!/usr/bin/env python3
"""
Command Line Interface for Image Enhancement Techniques.
"""

import argparse
import sys
import os
from pathlib import Path
import logging
import cv2
import numpy as np
from typing import List, Optional

# Add src directory to path
sys.path.append(str(Path(__file__).parent / "src"))

from enhancer import ImageEnhancer, EnhancementConfig
from advanced_enhancer import AdvancedEnhancer, DeepLearningEnhancer
from data_generator import SyntheticDataGenerator, generate_sample_data
from config import ConfigManager

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def setup_args() -> argparse.ArgumentParser:
    """Set up command line arguments."""
    parser = argparse.ArgumentParser(
        description="Image Enhancement Techniques CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Enhance a single image
  python cli.py enhance --input image.jpg --output enhanced.jpg --technique clahe
  
  # Apply multiple techniques
  python cli.py enhance --input image.jpg --output enhanced.jpg --technique all
  
  # Generate synthetic data
  python cli.py generate --output data/synthetic --count 10
  
  # Batch process directory
  python cli.py batch --input-dir images/ --output-dir enhanced/ --technique multi_scale
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Enhance command
    enhance_parser = subparsers.add_parser('enhance', help='Enhance a single image')
    enhance_parser.add_argument('--input', '-i', required=True, help='Input image path')
    enhance_parser.add_argument('--output', '-o', required=True, help='Output image path')
    enhance_parser.add_argument('--technique', '-t', default='all', 
                               choices=['all', 'histogram_eq', 'clahe', 'sharpen', 'brightness_contrast', 
                                       'gamma', 'denoise', 'retinex', 'lab_enhancement', 'bilateral',
                                       'morphological', 'adaptive_histogram', 'wavelet_denoise',
                                       'edge_enhance', 'multi_scale', 'zero_dce', 'style_transfer'],
                               help='Enhancement technique to apply')
    enhance_parser.add_argument('--config', '-c', help='Configuration file path')
    enhance_parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'], help='Device to use')
    enhance_parser.add_argument('--save-individual', action='store_true', 
                               help='Save individual enhancement results')
    
    # Generate command
    generate_parser = subparsers.add_parser('generate', help='Generate synthetic data')
    generate_parser.add_argument('--output', '-o', default='data/synthetic', help='Output directory')
    generate_parser.add_argument('--count', '-c', type=int, default=5, help='Number of images to generate')
    generate_parser.add_argument('--size', '-s', default='512x512', help='Image size (WIDTHxHEIGHT)')
    generate_parser.add_argument('--sample-only', action='store_true', help='Generate only a single sample image')
    
    # Batch command
    batch_parser = subparsers.add_parser('batch', help='Batch process images')
    batch_parser.add_argument('--input-dir', '-i', required=True, help='Input directory')
    batch_parser.add_argument('--output-dir', '-o', required=True, help='Output directory')
    batch_parser.add_argument('--technique', '-t', default='clahe', help='Enhancement technique')
    batch_parser.add_argument('--recursive', '-r', action='store_true', help='Process subdirectories recursively')
    batch_parser.add_argument('--extensions', default='jpg,jpeg,png,bmp,tiff', 
                             help='File extensions to process (comma-separated)')
    
    # Analyze command
    analyze_parser = subparsers.add_parser('analyze', help='Analyze image quality')
    analyze_parser.add_argument('--input', '-i', required=True, help='Input image path')
    analyze_parser.add_argument('--reference', help='Reference image path for comparison')
    analyze_parser.add_argument('--output', '-o', help='Output metrics file (JSON)')
    
    # Test command
    test_parser = subparsers.add_parser('test', help='Run tests')
    test_parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    test_parser.add_argument('--coverage', action='store_true', help='Run with coverage')
    
    return parser


def enhance_image(args) -> None:
    """Enhance a single image."""
    # Load configuration
    config_manager = ConfigManager()
    if args.config:
        config_manager.load_config(args.config)
    config = config_manager.get_config()
    
    # Create enhancement config
    enhancement_config = EnhancementConfig(
        clahe_clip_limit=config.default_clahe_clip_limit,
        clahe_tile_grid_size=(config.default_clahe_tile_size, config.default_clahe_tile_size),
        contrast_alpha=config.default_contrast_alpha,
        brightness_beta=config.default_brightness_beta,
        gamma_value=config.default_gamma,
        sharpen_strength=config.default_sharpen_strength,
        denoise_strength=config.default_denoise_strength
    )
    
    # Load image
    if not os.path.exists(args.input):
        logger.error(f"Input image not found: {args.input}")
        return
    
    image = cv2.imread(args.input)
    if image is None:
        logger.error(f"Could not load image: {args.input}")
        return
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    logger.info(f"Loaded image: {args.input} ({image_rgb.shape})")
    
    # Initialize enhancers
    enhancer = ImageEnhancer(enhancement_config)
    advanced_enhancer = AdvancedEnhancer(args.device)
    dl_enhancer = DeepLearningEnhancer(args.device)
    
    # Apply enhancement
    if args.technique == 'all':
        # Apply all traditional enhancements
        enhancements = enhancer.apply_all_enhancements(image_rgb)
        
        # Add advanced enhancements
        advanced_enhancements = advanced_enhancer.apply_all_advanced_enhancements(image_rgb)
        enhancements.update(advanced_enhancements)
        
        # Add deep learning enhancements
        dl_enhancements = dl_enhancer.apply_all_advanced_enhancements(image_rgb)
        enhancements.update(dl_enhancements)
        
        # Save individual results if requested
        if args.save_individual:
            output_dir = Path(args.output).parent / "individual_results"
            output_dir.mkdir(exist_ok=True)
            
            for name, enhanced_image in enhancements.items():
                if name != 'original':
                    output_path = output_dir / f"{name}_{Path(args.input).stem}.jpg"
                    cv2.imwrite(str(output_path), cv2.cvtColor(enhanced_image, cv2.COLOR_RGB2BGR))
                    logger.info(f"Saved: {output_path}")
        
        # Save the best result (multi_scale)
        if 'multi_scale' in enhancements:
            result = enhancements['multi_scale']
        else:
            result = enhancements['clahe']
    else:
        # Apply specific technique
        if args.technique in ['histogram_eq', 'clahe', 'sharpen', 'brightness_contrast', 'gamma', 'denoise']:
            if args.technique == 'histogram_eq':
                result = enhancer.histogram_equalization(image_rgb)
            elif args.technique == 'clahe':
                result = enhancer.clahe_enhancement(image_rgb)
            elif args.technique == 'sharpen':
                result = enhancer.sharpen_image(image_rgb)
            elif args.technique == 'brightness_contrast':
                result = enhancer.adjust_brightness_contrast(image_rgb)
            elif args.technique == 'gamma':
                result = enhancer.gamma_correction(image_rgb)
            elif args.technique == 'denoise':
                result = enhancer.denoise_image(image_rgb)
        
        elif args.technique in ['retinex', 'lab_enhancement', 'bilateral', 'morphological', 
                               'adaptive_histogram', 'wavelet_denoise', 'edge_enhance', 'multi_scale']:
            if args.technique == 'retinex':
                result = advanced_enhancer.retinex_enhancement(image_rgb)
            elif args.technique == 'lab_enhancement':
                result = advanced_enhancer.lab_color_enhancement(image_rgb)
            elif args.technique == 'bilateral':
                result = advanced_enhancer.bilateral_filtering(image_rgb)
            elif args.technique == 'morphological':
                result = advanced_enhancer.morphological_enhancement(image_rgb)
            elif args.technique == 'adaptive_histogram':
                result = advanced_enhancer.adaptive_histogram_equalization_color(image_rgb)
            elif args.technique == 'wavelet_denoise':
                result = advanced_enhancer.wavelet_denoising(image_rgb)
            elif args.technique == 'edge_enhance':
                result = advanced_enhancer.edge_enhancement(image_rgb)
            elif args.technique == 'multi_scale':
                result = advanced_enhancer.multi_scale_enhancement(image_rgb)
        
        elif args.technique in ['zero_dce', 'style_transfer']:
            if args.technique == 'zero_dce':
                result = dl_enhancer.zero_dce_enhancement(image_rgb)
            elif args.technique == 'style_transfer':
                result = dl_enhancer.style_transfer_enhancement(image_rgb)
    
    # Save result
    cv2.imwrite(args.output, cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
    logger.info(f"Enhanced image saved: {args.output}")


def generate_data(args) -> None:
    """Generate synthetic data."""
    if args.sample_only:
        # Generate single sample
        sample_path = generate_sample_data(args.output)
        logger.info(f"Sample image generated: {sample_path}")
    else:
        # Parse size
        try:
            width, height = map(int, args.size.split('x'))
            size = (height, width)  # OpenCV uses (height, width)
        except ValueError:
            logger.error(f"Invalid size format: {args.size}. Use WIDTHxHEIGHT (e.g., 512x512)")
            return
        
        # Generate dataset
        generator = SyntheticDataGenerator(args.output)
        generated_files = generator.generate_dataset(args.count, size)
        logger.info(f"Generated {len(generated_files)} images in {args.output}")


def batch_process(args) -> None:
    """Batch process images."""
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    extensions = args.extensions.split(',')
    extensions = [ext.strip().lower() for ext in extensions]
    
    # Find image files
    image_files = []
    if args.recursive:
        for ext in extensions:
            image_files.extend(input_dir.rglob(f"*.{ext}"))
            image_files.extend(input_dir.rglob(f"*.{ext.upper()}"))
    else:
        for ext in extensions:
            image_files.extend(input_dir.glob(f"*.{ext}"))
            image_files.extend(input_dir.glob(f"*.{ext.upper()}"))
    
    if not image_files:
        logger.warning(f"No image files found in {input_dir}")
        return
    
    logger.info(f"Found {len(image_files)} images to process")
    
    # Initialize enhancer
    enhancer = ImageEnhancer()
    advanced_enhancer = AdvancedEnhancer(args.device)
    
    # Process each image
    for i, image_file in enumerate(image_files, 1):
        logger.info(f"Processing {i}/{len(image_files)}: {image_file.name}")
        
        try:
            # Load image
            image = cv2.imread(str(image_file))
            if image is None:
                logger.warning(f"Could not load: {image_file}")
                continue
            
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Apply enhancement
            if args.technique == 'multi_scale':
                enhanced = advanced_enhancer.multi_scale_enhancement(image_rgb)
            elif args.technique == 'clahe':
                enhanced = enhancer.clahe_enhancement(image_rgb)
            else:
                enhanced = enhancer.adjust_brightness_contrast(image_rgb)
            
            # Save result
            output_file = output_dir / f"enhanced_{image_file.name}"
            cv2.imwrite(str(output_file), cv2.cvtColor(enhanced, cv2.COLOR_RGB2BGR))
            
        except Exception as e:
            logger.error(f"Error processing {image_file}: {str(e)}")
    
    logger.info(f"Batch processing complete. Results saved to {output_dir}")


def analyze_image(args) -> None:
    """Analyze image quality."""
    # Load image
    image = cv2.imread(args.input)
    if image is None:
        logger.error(f"Could not load image: {args.input}")
        return
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Calculate basic metrics
    if len(image_rgb.shape) == 3:
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    else:
        gray = image_rgb
    
    mean_brightness = np.mean(gray)
    std_contrast = np.std(gray)
    
    metrics = {
        'image_path': args.input,
        'mean_brightness': float(mean_brightness),
        'contrast_std': float(std_contrast),
        'image_size': image_rgb.shape
    }
    
    # Compare with reference if provided
    if args.reference:
        ref_image = cv2.imread(args.reference)
        if ref_image is not None:
            ref_rgb = cv2.cvtColor(ref_image, cv2.COLOR_BGR2RGB)
            
            # Calculate SSIM and PSNR
            enhancer = ImageEnhancer()
            comparison_metrics = enhancer.calculate_metrics(image_rgb, ref_rgb)
            metrics.update({
                'reference_path': args.reference,
                'ssim': float(comparison_metrics['ssim']),
                'psnr': float(comparison_metrics['psnr']),
                'mse': float(comparison_metrics['mse'])
            })
    
    # Print metrics
    print("\nImage Quality Metrics:")
    print("-" * 30)
    for key, value in metrics.items():
        print(f"{key}: {value}")
    
    # Save to file if requested
    if args.output:
        import json
        with open(args.output, 'w') as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"Metrics saved to: {args.output}")


def run_tests(args) -> None:
    """Run tests."""
    import subprocess
    
    cmd = ['python', '-m', 'pytest', 'tests/']
    
    if args.verbose:
        cmd.append('-v')
    
    if args.coverage:
        cmd.extend(['--cov=src', '--cov-report=html'])
    
    try:
        subprocess.run(cmd, check=True)
        logger.info("All tests passed!")
    except subprocess.CalledProcessError as e:
        logger.error(f"Tests failed with exit code {e.returncode}")
        sys.exit(1)


def main():
    """Main CLI function."""
    parser = setup_args()
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    try:
        if args.command == 'enhance':
            enhance_image(args)
        elif args.command == 'generate':
            generate_data(args)
        elif args.command == 'batch':
            batch_process(args)
        elif args.command == 'analyze':
            analyze_image(args)
        elif args.command == 'test':
            run_tests(args)
        else:
            parser.print_help()
    
    except KeyboardInterrupt:
        logger.info("Operation cancelled by user")
    except Exception as e:
        logger.error(f"Error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
