"""
Streamlit web interface for image enhancement demonstration.
"""

import streamlit as st
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import io
import sys
from pathlib import Path
import logging

# Add src directory to path for imports
sys.path.append(str(Path(__file__).parent.parent / "src"))

from enhancer import ImageEnhancer, EnhancementConfig, create_synthetic_image
from data_generator import SyntheticDataGenerator, generate_sample_data
from config import ConfigManager, AppConfig

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Image Enhancement Techniques",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .stButton > button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

def load_image_from_upload(uploaded_file) -> np.ndarray:
    """Load image from Streamlit file uploader."""
    try:
        # Convert to PIL Image
        pil_image = Image.open(uploaded_file)
        
        # Convert to numpy array
        image_array = np.array(pil_image)
        
        # Convert RGB to BGR for OpenCV compatibility
        if len(image_array.shape) == 3:
            image_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
        
        return image_array
    except Exception as e:
        st.error(f"Error loading image: {str(e)}")
        return None

def display_image_with_metrics(image: np.ndarray, title: str, col) -> None:
    """Display image with quality metrics."""
    with col:
        st.subheader(title)
        
        # Convert BGR to RGB for display
        if len(image.shape) == 3:
            display_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            display_image = image
        
        st.image(display_image, use_column_width=True)
        
        # Calculate basic metrics
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Calculate metrics
        mean_brightness = np.mean(gray)
        std_contrast = np.std(gray)
        
        # Display metrics
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Mean Brightness", f"{mean_brightness:.1f}")
        with col2:
            st.metric("Contrast (Std)", f"{std_contrast:.1f}")

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">🖼️ Image Enhancement Techniques</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Enhancement parameters
        st.subheader("Enhancement Parameters")
        
        clahe_clip_limit = st.slider("CLAHE Clip Limit", 1.0, 5.0, 2.0, 0.1)
        clahe_tile_size = st.slider("CLAHE Tile Size", 4, 16, 8, 2)
        
        contrast_alpha = st.slider("Contrast Alpha", 0.5, 3.0, 1.5, 0.1)
        brightness_beta = st.slider("Brightness Beta", -100, 100, 30, 5)
        
        gamma_value = st.slider("Gamma Value", 0.5, 2.5, 1.2, 0.1)
        sharpen_strength = st.slider("Sharpen Strength", 0.0, 3.0, 1.0, 0.1)
        denoise_strength = st.slider("Denoise Strength", 1.0, 30.0, 10.0, 1.0)
        
        # Create enhancement config
        config = EnhancementConfig(
            clahe_clip_limit=clahe_clip_limit,
            clahe_tile_grid_size=(clahe_tile_size, clahe_tile_size),
            contrast_alpha=contrast_alpha,
            brightness_beta=brightness_beta,
            gamma_value=gamma_value,
            sharpen_strength=sharpen_strength,
            denoise_strength=denoise_strength
        )
    
    # Main content area
    tab1, tab2, tab3 = st.tabs(["📁 Upload Image", "🎲 Synthetic Data", "📊 Analysis"])
    
    with tab1:
        st.header("Upload Your Image")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Choose an image file",
            type=['png', 'jpg', 'jpeg', 'bmp', 'tiff'],
            help="Upload an image to enhance using various techniques"
        )
        
        if uploaded_file is not None:
            # Load image
            image = load_image_from_upload(uploaded_file)
            
            if image is not None:
                # Initialize enhancer
                enhancer = ImageEnhancer(config)
                
                # Apply enhancements
                with st.spinner("Applying enhancements..."):
                    enhancements = enhancer.apply_all_enhancements(image)
                
                # Display results
                st.success("Enhancement complete! View results below:")
                
                # Create columns for display
                cols = st.columns(3)
                enhancement_names = list(enhancements.keys())
                
                for i, (name, enhanced_image) in enumerate(enhancements.items()):
                    col_idx = i % 3
                    display_image_with_metrics(enhanced_image, name.replace('_', ' ').title(), cols[col_idx])
    
    with tab2:
        st.header("Synthetic Data Generation")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Generate Sample Data")
            
            if st.button("Generate Sample Image"):
                with st.spinner("Generating sample image..."):
                    sample_path = generate_sample_data()
                    st.success(f"Sample image generated: {sample_path}")
                    
                    # Load and display the generated image
                    sample_image = cv2.imread(sample_path)
                    if sample_image is not None:
                        st.image(cv2.cvtColor(sample_image, cv2.COLOR_BGR2RGB), 
                               caption="Generated Sample Image", use_column_width=True)
        
        with col2:
            st.subheader("Generate Dataset")
            
            num_images = st.number_input("Number of images", min_value=1, max_value=50, value=5)
            image_size = st.selectbox("Image size", [(256, 256), (512, 512), (1024, 1024)])
            
            if st.button("Generate Dataset"):
                with st.spinner("Generating dataset..."):
                    generator = SyntheticDataGenerator()
                    generated_files = generator.generate_dataset(num_images, image_size)
                    st.success(f"Generated {len(generated_files)} images!")
                    
                    # Show some sample images
                    st.subheader("Sample Generated Images")
                    sample_files = generated_files[:6]  # Show first 6 images
                    
                    cols = st.columns(3)
                    for i, file_path in enumerate(sample_files):
                        col_idx = i % 3
                        with cols[col_idx]:
                            image = cv2.imread(file_path)
                            if image is not None:
                                st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), 
                                       caption=Path(file_path).name, use_column_width=True)
    
    with tab3:
        st.header("Image Analysis & Metrics")
        
        st.subheader("Quality Metrics Comparison")
        
        # Create synthetic image for analysis
        if st.button("Generate Analysis Image"):
            synthetic_image = create_synthetic_image((512, 512))
            
            # Initialize enhancer
            enhancer = ImageEnhancer(config)
            
            # Apply enhancements
            enhancements = enhancer.apply_all_enhancements(synthetic_image)
            
            # Calculate metrics for each enhancement
            metrics_data = []
            
            for name, enhanced_image in enhancements.items():
                if name != 'original':
                    metrics = enhancer.calculate_metrics(synthetic_image, enhanced_image)
                    metrics_data.append({
                        'Enhancement': name.replace('_', ' ').title(),
                        'SSIM': metrics['ssim'],
                        'PSNR': metrics['psnr'],
                        'MSE': metrics['mse']
                    })
            
            # Display metrics table
            if metrics_data:
                st.subheader("Quality Metrics")
                metrics_df = st.dataframe(metrics_data, use_container_width=True)
                
                # Create visualization
                st.subheader("Metrics Visualization")
                
                fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                
                enhancements = [d['Enhancement'] for d in metrics_data]
                ssim_values = [d['SSIM'] for d in metrics_data]
                psnr_values = [d['PSNR'] for d in metrics_data]
                mse_values = [d['MSE'] for d in metrics_data]
                
                axes[0].bar(enhancements, ssim_values)
                axes[0].set_title('SSIM Scores')
                axes[0].set_ylabel('SSIM')
                axes[0].tick_params(axis='x', rotation=45)
                
                axes[1].bar(enhancements, psnr_values)
                axes[1].set_title('PSNR Scores')
                axes[1].set_ylabel('PSNR (dB)')
                axes[1].tick_params(axis='x', rotation=45)
                
                axes[2].bar(enhancements, mse_values)
                axes[2].set_title('MSE Scores')
                axes[2].set_ylabel('MSE')
                axes[2].tick_params(axis='x', rotation=45)
                
                plt.tight_layout()
                st.pyplot(fig)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>Image Enhancement Techniques Demo | Built with Streamlit</p>
        <p>Supports: Histogram Equalization, CLAHE, Sharpening, Brightness/Contrast, Gamma Correction, Denoising</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
