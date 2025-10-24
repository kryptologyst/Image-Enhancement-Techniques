"""
Unit tests for image enhancement functionality.
"""

import unittest
import numpy as np
import cv2
import tempfile
import os
from pathlib import Path
import sys

# Add src directory to path for imports
sys.path.append(str(Path(__file__).parent.parent / "src"))

from enhancer import ImageEnhancer, EnhancementConfig, create_synthetic_image
from data_generator import SyntheticDataGenerator
from config import ConfigManager, AppConfig


class TestImageEnhancer(unittest.TestCase):
    """Test cases for ImageEnhancer class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = EnhancementConfig()
        self.enhancer = ImageEnhancer(self.config)
        
        # Create a test image
        self.test_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        self.test_gray_image = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    
    def test_enhancer_initialization(self):
        """Test ImageEnhancer initialization."""
        self.assertIsInstance(self.enhancer, ImageEnhancer)
        self.assertIsInstance(self.enhancer.config, EnhancementConfig)
    
    def test_histogram_equalization(self):
        """Test histogram equalization."""
        result = self.enhancer.histogram_equalization(self.test_image)
        
        # Check output properties
        self.assertEqual(result.shape, (100, 100))
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(np.all(result >= 0))
        self.assertTrue(np.all(result <= 255))
    
    def test_clahe_enhancement(self):
        """Test CLAHE enhancement."""
        result = self.enhancer.clahe_enhancement(self.test_image)
        
        # Check output properties
        self.assertEqual(result.shape, (100, 100))
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(np.all(result >= 0))
        self.assertTrue(np.all(result <= 255))
    
    def test_sharpen_image(self):
        """Test image sharpening."""
        result = self.enhancer.sharpen_image(self.test_image)
        
        # Check output properties
        self.assertEqual(result.shape, self.test_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(np.all(result >= 0))
        self.assertTrue(np.all(result <= 255))
    
    def test_adjust_brightness_contrast(self):
        """Test brightness and contrast adjustment."""
        result = self.enhancer.adjust_brightness_contrast(self.test_image)
        
        # Check output properties
        self.assertEqual(result.shape, self.test_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(np.all(result >= 0))
        self.assertTrue(np.all(result <= 255))
    
    def test_gamma_correction(self):
        """Test gamma correction."""
        result = self.enhancer.gamma_correction(self.test_image)
        
        # Check output properties
        self.assertEqual(result.shape, self.test_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(np.all(result >= 0))
        self.assertTrue(np.all(result <= 255))
    
    def test_denoise_image(self):
        """Test image denoising."""
        result = self.enhancer.denoise_image(self.test_image)
        
        # Check output properties
        self.assertEqual(result.shape, self.test_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(np.all(result >= 0))
        self.assertTrue(np.all(result <= 255))
    
    def test_enhance_with_skimage(self):
        """Test scikit-image enhancement."""
        result = self.enhancer.enhance_with_skimage(self.test_image)
        
        # Check output properties
        self.assertEqual(result.shape, self.test_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(np.all(result >= 0))
        self.assertTrue(np.all(result <= 255))
    
    def test_apply_all_enhancements(self):
        """Test applying all enhancement techniques."""
        enhancements = self.enhancer.apply_all_enhancements(self.test_image)
        
        # Check that all expected enhancements are present
        expected_keys = [
            'original', 'histogram_eq', 'clahe', 'sharpened',
            'brightness_contrast', 'gamma_corrected', 'denoised', 'skimage_enhanced'
        ]
        
        for key in expected_keys:
            self.assertIn(key, enhancements)
            self.assertIsInstance(enhancements[key], np.ndarray)
    
    def test_calculate_metrics(self):
        """Test metric calculation."""
        enhanced_image = self.enhancer.adjust_brightness_contrast(self.test_image)
        metrics = self.enhancer.calculate_metrics(self.test_image, enhanced_image)
        
        # Check that metrics are calculated
        self.assertIn('ssim', metrics)
        self.assertIn('psnr', metrics)
        self.assertIn('mse', metrics)
        
        # Check metric types and ranges
        self.assertIsInstance(metrics['ssim'], float)
        self.assertIsInstance(metrics['psnr'], float)
        self.assertIsInstance(metrics['mse'], float)
        
        self.assertTrue(0 <= metrics['ssim'] <= 1)
        self.assertTrue(metrics['psnr'] >= 0)
        self.assertTrue(metrics['mse'] >= 0)


class TestSyntheticDataGenerator(unittest.TestCase):
    """Test cases for SyntheticDataGenerator class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.generator = SyntheticDataGenerator(self.temp_dir)
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_generator_initialization(self):
        """Test SyntheticDataGenerator initialization."""
        self.assertIsInstance(self.generator, SyntheticDataGenerator)
        self.assertTrue(os.path.exists(self.generator.output_dir))
    
    def test_create_gradient_image(self):
        """Test gradient image creation."""
        image = self.generator.create_gradient_image((64, 64))
        
        # Check output properties
        self.assertEqual(image.shape, (64, 64, 3))
        self.assertEqual(image.dtype, np.uint8)
        self.assertTrue(np.all(image >= 0))
        self.assertTrue(np.all(image <= 255))
    
    def test_create_text_image(self):
        """Test text image creation."""
        image = self.generator.create_text_image((64, 64), "Test")
        
        # Check output properties
        self.assertEqual(image.shape, (64, 64, 3))
        self.assertEqual(image.dtype, np.uint8)
        self.assertTrue(np.all(image >= 0))
        self.assertTrue(np.all(image <= 255))
    
    def test_create_pattern_image(self):
        """Test pattern image creation."""
        image = self.generator.create_pattern_image((64, 64))
        
        # Check output properties
        self.assertEqual(image.shape, (64, 64, 3))
        self.assertEqual(image.dtype, np.uint8)
        self.assertTrue(np.all(image >= 0))
        self.assertTrue(np.all(image <= 255))
    
    def test_add_noise(self):
        """Test noise addition."""
        base_image = np.ones((64, 64, 3), dtype=np.uint8) * 128
        
        # Test different noise types
        for noise_type in ["gaussian", "salt_pepper", "poisson"]:
            noisy_image = self.generator.add_noise(base_image, noise_type, 0.1)
            
            # Check output properties
            self.assertEqual(noisy_image.shape, base_image.shape)
            self.assertEqual(noisy_image.dtype, np.uint8)
            self.assertTrue(np.all(noisy_image >= 0))
            self.assertTrue(np.all(noisy_image <= 255))
    
    def test_add_blur(self):
        """Test blur addition."""
        base_image = np.ones((64, 64, 3), dtype=np.uint8) * 128
        
        # Test different blur types
        for blur_type in ["gaussian", "motion", "box"]:
            blurred_image = self.generator.add_blur(base_image, blur_type, 5)
            
            # Check output properties
            self.assertEqual(blurred_image.shape, base_image.shape)
            self.assertEqual(blurred_image.dtype, np.uint8)
            self.assertTrue(np.all(blurred_image >= 0))
            self.assertTrue(np.all(blurred_image <= 255))
    
    def test_reduce_contrast_brightness(self):
        """Test contrast and brightness reduction."""
        base_image = np.ones((64, 64, 3), dtype=np.uint8) * 128
        reduced_image = self.generator.reduce_contrast_brightness(base_image, 0.5, -30)
        
        # Check output properties
        self.assertEqual(reduced_image.shape, base_image.shape)
        self.assertEqual(reduced_image.dtype, np.uint8)
        self.assertTrue(np.all(reduced_image >= 0))
        self.assertTrue(np.all(reduced_image <= 255))
    
    def test_create_low_quality_image(self):
        """Test low quality image creation."""
        base_image = np.ones((64, 64, 3), dtype=np.uint8) * 128
        
        # Test different quality levels
        for quality_level in ["low", "medium", "high"]:
            degraded_image = self.generator.create_low_quality_image(base_image, quality_level)
            
            # Check output properties
            self.assertEqual(degraded_image.shape, base_image.shape)
            self.assertEqual(degraded_image.dtype, np.uint8)
            self.assertTrue(np.all(degraded_image >= 0))
            self.assertTrue(np.all(degraded_image <= 255))
    
    def test_create_sample_image(self):
        """Test sample image creation."""
        sample_path = self.generator.create_sample_image()
        
        # Check that file was created
        self.assertTrue(os.path.exists(sample_path))
        
        # Check that it's a valid image
        image = cv2.imread(sample_path)
        self.assertIsNotNone(image)
        self.assertEqual(len(image.shape), 3)  # Should be color image


class TestConfigManager(unittest.TestCase):
    """Test cases for ConfigManager class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.config_path = os.path.join(self.temp_dir, "test_config.yaml")
        self.config_manager = ConfigManager(self.config_path)
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_config_manager_initialization(self):
        """Test ConfigManager initialization."""
        self.assertIsInstance(self.config_manager, ConfigManager)
        self.assertIsInstance(self.config_manager.config, AppConfig)
    
    def test_save_and_load_config(self):
        """Test saving and loading configuration."""
        # Create a custom config
        custom_config = AppConfig(
            model_device="cpu",
            data_dir="custom_data",
            default_contrast_alpha=2.0
        )
        
        # Save config
        self.config_manager.save_config(custom_config)
        
        # Load config
        loaded_config = self.config_manager.load_config()
        
        # Check that loaded config matches saved config
        self.assertEqual(loaded_config.model_device, "cpu")
        self.assertEqual(loaded_config.data_dir, "custom_data")
        self.assertEqual(loaded_config.default_contrast_alpha, 2.0)
    
    def test_update_config(self):
        """Test configuration updates."""
        # Update some values
        self.config_manager.update_config(
            model_device="cuda",
            default_contrast_alpha=3.0
        )
        
        # Check that values were updated
        self.assertEqual(self.config_manager.config.model_device, "cuda")
        self.assertEqual(self.config_manager.config.default_contrast_alpha, 3.0)


class TestUtilityFunctions(unittest.TestCase):
    """Test cases for utility functions."""
    
    def test_create_synthetic_image(self):
        """Test create_synthetic_image function."""
        image = create_synthetic_image((64, 64))
        
        # Check output properties
        self.assertEqual(image.shape, (64, 64, 3))
        self.assertEqual(image.dtype, np.uint8)
        self.assertTrue(np.all(image >= 0))
        self.assertTrue(np.all(image <= 255))


def run_tests():
    """Run all tests."""
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test cases
    test_suite.addTest(unittest.makeSuite(TestImageEnhancer))
    test_suite.addTest(unittest.makeSuite(TestSyntheticDataGenerator))
    test_suite.addTest(unittest.makeSuite(TestConfigManager))
    test_suite.addTest(unittest.makeSuite(TestUtilityFunctions))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    if success:
        print("\n✅ All tests passed!")
    else:
        print("\n❌ Some tests failed!")
        exit(1)
