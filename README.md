# Image Enhancement Techniques

A modern Python package for image enhancement using traditional computer vision and state-of-the-art deep learning techniques. This project demonstrates various image enhancement methods including histogram equalization, CLAHE, sharpening, brightness/contrast adjustment, gamma correction, and denoising.

## Features

- **Multiple Enhancement Techniques**: Histogram equalization, CLAHE, sharpening, brightness/contrast adjustment, gamma correction, and denoising
- **Modern Architecture**: Clean, modular code with type hints and comprehensive documentation
- **Web Interface**: Interactive Streamlit app for easy demonstration and experimentation
- **Synthetic Data Generation**: Built-in tools for creating test images with various quality issues
- **Quality Metrics**: SSIM, PSNR, and MSE calculation for objective evaluation
- **Configuration Management**: YAML-based configuration system
- **Comprehensive Testing**: Unit tests for all core functionality
- **Extensible Design**: Easy to add new enhancement techniques

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Optional: GPU Support

For GPU acceleration (optional):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## Quick Start

### 1. Web Interface (Recommended)

Launch the interactive Streamlit web app:

```bash
streamlit run web_app/app.py
```

This will open a web interface where you can:
- Upload your own images
- Adjust enhancement parameters in real-time
- Generate synthetic test data
- View quality metrics and comparisons

### 2. Command Line Usage

```python
from src.enhancer import ImageEnhancer, EnhancementConfig
from src.data_generator import generate_sample_data
import cv2

# Generate sample data
sample_path = generate_sample_data()

# Load image
image = cv2.imread(sample_path)
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Initialize enhancer
config = EnhancementConfig(
    clahe_clip_limit=2.0,
    contrast_alpha=1.5,
    brightness_beta=30,
    gamma_value=1.2
)
enhancer = ImageEnhancer(config)

# Apply all enhancements
enhancements = enhancer.apply_all_enhancements(image_rgb)

# Visualize results
enhancer.visualize_results(enhancements, save_path="enhanced_results.png")
```

### 3. Individual Enhancement Techniques

```python
from src.enhancer import ImageEnhancer
import cv2

enhancer = ImageEnhancer()

# Load your image
image = cv2.imread("your_image.jpg")
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Apply specific enhancements
histogram_eq = enhancer.histogram_equalization(image_rgb)
clahe_enhanced = enhancer.clahe_enhancement(image_rgb)
sharpened = enhancer.sharpen_image(image_rgb)
brightness_adjusted = enhancer.adjust_brightness_contrast(image_rgb)
gamma_corrected = enhancer.gamma_correction(image_rgb)
denoised = enhancer.denoise_image(image_rgb)
```

## 📁 Project Structure

```
0232_Image_enhancement_techniques/
├── src/                          # Source code
│   ├── __init__.py
│   ├── enhancer.py              # Core enhancement algorithms
│   ├── config.py                # Configuration management
│   └── data_generator.py        # Synthetic data generation
├── web_app/                     # Streamlit web interface
│   └── app.py
├── tests/                       # Unit tests
│   └── test_enhancer.py
├── data/                        # Data directory
│   └── synthetic/              # Generated synthetic images
├── config/                     # Configuration files
│   └── app_config.yaml
├── models/                     # Model files (if using deep learning)
├── output/                     # Output directory
├── requirements.txt            # Python dependencies
├── .gitignore                 # Git ignore file
└── README.md                  # This file
```

## 🔧 Configuration

The project uses YAML-based configuration. Create a `config/app_config.yaml` file:

```yaml
# Model settings
model_device: "auto"  # auto, cpu, cuda

# Data settings
data_dir: "data"
output_dir: "output"
max_image_size: 1024

# Enhancement settings
default_clahe_clip_limit: 2.0
default_clahe_tile_size: 8
default_contrast_alpha: 1.5
default_brightness_beta: 30
default_gamma: 1.2
default_sharpen_strength: 1.0
default_denoise_strength: 10.0

# UI settings
ui_theme: "light"
ui_sidebar_width: 300
ui_max_image_display_size: 512

# Logging settings
log_level: "INFO"
log_file: null
```

## Testing

Run the test suite:

```bash
# Run all tests
python -m pytest tests/

# Run with coverage
python -m pytest tests/ --cov=src --cov-report=html

# Run specific test file
python tests/test_enhancer.py
```

## Enhancement Techniques

### 1. Histogram Equalization
Improves image contrast by redistributing pixel intensities across the full range.

### 2. CLAHE (Contrast Limited Adaptive Histogram Equalization)
Adaptive histogram equalization that prevents over-amplification of noise.

### 3. Image Sharpening
Enhances image details using convolution kernels.

### 4. Brightness and Contrast Adjustment
Linear transformation of pixel values: `new_pixel = alpha * pixel + beta`

### 5. Gamma Correction
Non-linear transformation: `new_pixel = 255 * (pixel/255)^(1/gamma)`

### 6. Denoising
Reduces image noise using various filtering techniques.

### 7. Scikit-image Enhancement
Advanced techniques using scikit-image library including adaptive histogram equalization and unsharp masking.

## Quality Metrics

The package includes several objective quality metrics:

- **SSIM (Structural Similarity Index)**: Measures structural similarity between images
- **PSNR (Peak Signal-to-Noise Ratio)**: Measures signal quality
- **MSE (Mean Squared Error)**: Measures pixel-wise differences

## Synthetic Data Generation

Generate test images with various quality issues:

```python
from src.data_generator import SyntheticDataGenerator

generator = SyntheticDataGenerator("data/synthetic")

# Generate a single sample
sample_path = generator.create_sample_image()

# Generate a full dataset
generated_files = generator.generate_dataset(num_images=10, image_size=(512, 512))
```

## Examples

### Example 1: Basic Enhancement Pipeline

```python
from src.enhancer import ImageEnhancer, EnhancementConfig
import cv2

# Load image
image = cv2.imread("low_quality_image.jpg")
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Configure enhancement parameters
config = EnhancementConfig(
    clahe_clip_limit=3.0,
    contrast_alpha=1.8,
    brightness_beta=40,
    gamma_value=1.3
)

# Apply enhancements
enhancer = ImageEnhancer(config)
enhancements = enhancer.apply_all_enhancements(image_rgb)

# Calculate quality metrics
original = enhancements['original']
enhanced = enhancements['clahe']
metrics = enhancer.calculate_metrics(original, enhanced)

print(f"SSIM: {metrics['ssim']:.3f}")
print(f"PSNR: {metrics['psnr']:.2f} dB")
```

### Example 2: Batch Processing

```python
import os
from pathlib import Path

def enhance_directory(input_dir, output_dir):
    enhancer = ImageEnhancer()
    
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    for image_file in input_path.glob("*.jpg"):
        # Load image
        image = cv2.imread(str(image_file))
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply enhancements
        enhanced = enhancer.clahe_enhancement(image_rgb)
        
        # Save result
        output_file = output_path / f"enhanced_{image_file.name}"
        cv2.imwrite(str(output_file), cv2.cvtColor(enhanced, cv2.COLOR_RGB2BGR))

# Usage
enhance_directory("input_images", "enhanced_images")
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- OpenCV community for excellent computer vision tools
- Scikit-image team for advanced image processing algorithms
- Streamlit team for the amazing web framework
- The Python community for continuous improvements

## Future Enhancements

- [ ] Deep learning-based enhancement (RetinexNet, Zero-DCE)
- [ ] Real-time video enhancement
- [ ] Mobile app interface
- [ ] Cloud deployment options
- [ ] Advanced noise models
- [ ] Perceptual quality metrics
- [ ] Batch processing optimization
- [ ] GPU acceleration for large images


# Image-Enhancement-Techniques
