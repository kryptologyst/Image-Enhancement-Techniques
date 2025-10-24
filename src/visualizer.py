"""
Visualization and explainability features for image enhancement.
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path
from skimage import exposure
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

logger = logging.getLogger(__name__)


class EnhancementVisualizer:
    """
    Visualization and explainability tools for image enhancement.
    """
    
    def __init__(self, style: str = "seaborn-v0_8"):
        """
        Initialize the visualizer.
        
        Args:
            style: Matplotlib style to use.
        """
        plt.style.use(style)
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                      '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
    
    def plot_histogram_comparison(self, images: Dict[str, np.ndarray], save_path: Optional[str] = None) -> None:
        """
        Plot histogram comparison for multiple images.
        
        Args:
            images: Dictionary of image names and numpy arrays.
            save_path: Optional path to save the plot.
        """
        n_images = len(images)
        fig, axes = plt.subplots(2, n_images, figsize=(4 * n_images, 8))
        
        if n_images == 1:
            axes = axes.reshape(2, 1)
        
        for i, (name, image) in enumerate(images.items()):
            # Convert to grayscale if needed
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                gray = image
            
            # Plot image
            axes[0, i].imshow(gray, cmap='gray')
            axes[0, i].set_title(f'{name.replace("_", " ").title()}')
            axes[0, i].axis('off')
            
            # Plot histogram
            axes[1, i].hist(gray.ravel(), bins=256, range=[0, 256], 
                           color=self.colors[i % len(self.colors)], alpha=0.7)
            axes[1, i].set_xlabel('Pixel Intensity')
            axes[1, i].set_ylabel('Frequency')
            axes[1, i].set_title(f'Histogram - {name.replace("_", " ").title()}')
            axes[1, i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Histogram comparison saved to {save_path}")
        
        plt.show()
    
    def plot_enhancement_grid(self, images: Dict[str, np.ndarray], save_path: Optional[str] = None) -> None:
        """
        Plot enhancement results in a grid layout.
        
        Args:
            images: Dictionary of image names and numpy arrays.
            save_path: Optional path to save the plot.
        """
        n_images = len(images)
        cols = 3
        rows = (n_images + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))
        
        if rows == 1:
            axes = axes.reshape(1, -1)
        
        for i, (name, image) in enumerate(images.items()):
            row = i // cols
            col = i % cols
            
            if len(image.shape) == 2:  # Grayscale
                axes[row, col].imshow(image, cmap='gray')
            else:  # Color
                axes[row, col].imshow(image)
            
            axes[row, col].set_title(name.replace('_', ' ').title(), fontsize=12)
            axes[row, col].axis('off')
        
        # Hide empty subplots
        for i in range(n_images, rows * cols):
            row = i // cols
            col = i % cols
            axes[row, col].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Enhancement grid saved to {save_path}")
        
        plt.show()
    
    def plot_metrics_comparison(self, metrics: Dict[str, Dict[str, float]], save_path: Optional[str] = None) -> None:
        """
        Plot quality metrics comparison.
        
        Args:
            metrics: Dictionary of enhancement names and their metrics.
            save_path: Optional path to save the plot.
        """
        enhancements = list(metrics.keys())
        metric_names = list(metrics[enhancements[0]].keys())
        
        fig, axes = plt.subplots(1, len(metric_names), figsize=(5 * len(metric_names), 5))
        
        if len(metric_names) == 1:
            axes = [axes]
        
        for i, metric_name in enumerate(metric_names):
            values = [metrics[enh][metric_name] for enh in enhancements]
            
            bars = axes[i].bar(enhancements, values, color=self.colors[:len(enhancements)])
            axes[i].set_title(f'{metric_name.upper()} Comparison')
            axes[i].set_ylabel(metric_name.upper())
            axes[i].tick_params(axis='x', rotation=45)
            axes[i].grid(True, alpha=0.3)
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Metrics comparison saved to {save_path}")
        
        plt.show()
    
    def plot_enhancement_workflow(self, original: np.ndarray, enhanced: np.ndarray, 
                                 intermediate_steps: Optional[List[np.ndarray]] = None,
                                 step_names: Optional[List[str]] = None,
                                 save_path: Optional[str] = None) -> None:
        """
        Plot enhancement workflow showing intermediate steps.
        
        Args:
            original: Original image.
            enhanced: Final enhanced image.
            intermediate_steps: List of intermediate enhancement steps.
            step_names: Names for intermediate steps.
            save_path: Optional path to save the plot.
        """
        n_steps = 2 + (len(intermediate_steps) if intermediate_steps else 0)
        
        fig, axes = plt.subplots(1, n_steps, figsize=(4 * n_steps, 4))
        
        if n_steps == 1:
            axes = [axes]
        
        # Plot original
        if len(original.shape) == 2:
            axes[0].imshow(original, cmap='gray')
        else:
            axes[0].imshow(original)
        axes[0].set_title('Original')
        axes[0].axis('off')
        
        # Plot intermediate steps
        if intermediate_steps:
            for i, (step, name) in enumerate(zip(intermediate_steps, step_names or [])):
                if len(step.shape) == 2:
                    axes[i + 1].imshow(step, cmap='gray')
                else:
                    axes[i + 1].imshow(step)
                axes[i + 1].set_title(name or f'Step {i + 1}')
                axes[i + 1].axis('off')
        
        # Plot final result
        if len(enhanced.shape) == 2:
            axes[-1].imshow(enhanced, cmap='gray')
        else:
            axes[-1].imshow(enhanced)
        axes[-1].set_title('Enhanced')
        axes[-1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Enhancement workflow saved to {save_path}")
        
        plt.show()
    
    def create_interactive_comparison(self, images: Dict[str, np.ndarray]) -> go.Figure:
        """
        Create an interactive comparison plot using Plotly.
        
        Args:
            images: Dictionary of image names and numpy arrays.
            
        Returns:
            Plotly figure object.
        """
        n_images = len(images)
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=n_images,
            subplot_titles=list(images.keys()),
            specs=[[{"type": "image"} for _ in range(n_images)],
                   [{"type": "bar"} for _ in range(n_images)]]
        )
        
        for i, (name, image) in enumerate(images.items()):
            # Convert to grayscale for histogram
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                gray = image
            
            # Add image
            fig.add_trace(
                go.Image(z=gray, name=name),
                row=1, col=i+1
            )
            
            # Add histogram
            hist, bins = np.histogram(gray.ravel(), bins=256, range=[0, 256])
            fig.add_trace(
                go.Bar(x=bins[:-1], y=hist, name=f'{name} histogram'),
                row=2, col=i+1
            )
        
        fig.update_layout(
            title="Interactive Image Enhancement Comparison",
            height=800,
            showlegend=False
        )
        
        return fig
    
    def plot_enhancement_metrics_radar(self, metrics: Dict[str, Dict[str, float]], 
                                      save_path: Optional[str] = None) -> None:
        """
        Create a radar chart for enhancement metrics.
        
        Args:
            metrics: Dictionary of enhancement names and their metrics.
            save_path: Optional path to save the plot.
        """
        enhancements = list(metrics.keys())
        metric_names = list(metrics[enhancements[0]].keys())
        
        # Normalize metrics to 0-1 range
        normalized_metrics = {}
        for enh in enhancements:
            normalized_metrics[enh] = {}
            for metric in metric_names:
                # Normalize based on metric type
                if metric == 'ssim':
                    normalized_metrics[enh][metric] = metrics[enh][metric]
                elif metric == 'psnr':
                    normalized_metrics[enh][metric] = min(metrics[enh][metric] / 50, 1.0)
                elif metric == 'mse':
                    normalized_metrics[enh][metric] = max(0, 1 - metrics[enh][metric] / 1000)
        
        # Create radar chart
        angles = np.linspace(0, 2 * np.pi, len(metric_names), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
        
        for i, enh in enumerate(enhancements):
            values = [normalized_metrics[enh][metric] for metric in metric_names]
            values += values[:1]  # Complete the circle
            
            ax.plot(angles, values, 'o-', linewidth=2, label=enh.replace('_', ' ').title(),
                   color=self.colors[i % len(self.colors)])
            ax.fill(angles, values, alpha=0.25, color=self.colors[i % len(self.colors)])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([name.upper() for name in metric_names])
        ax.set_ylim(0, 1)
        ax.set_title('Enhancement Quality Metrics Radar Chart', size=16, pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax.grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Radar chart saved to {save_path}")
        
        plt.show()
    
    def create_enhancement_report(self, original: np.ndarray, enhancements: Dict[str, np.ndarray],
                                 metrics: Optional[Dict[str, Dict[str, float]]] = None,
                                 save_dir: str = "enhancement_report") -> None:
        """
        Create a comprehensive enhancement report.
        
        Args:
            original: Original image.
            enhancements: Dictionary of enhanced images.
            metrics: Optional quality metrics.
            save_dir: Directory to save the report.
        """
        save_path = Path(save_dir)
        save_path.mkdir(exist_ok=True)
        
        logger.info(f"Creating enhancement report in {save_path}")
        
        # Save individual images
        images_dir = save_path / "images"
        images_dir.mkdir(exist_ok=True)
        
        cv2.imwrite(str(images_dir / "original.jpg"), cv2.cvtColor(original, cv2.COLOR_RGB2BGR))
        
        for name, image in enhancements.items():
            if len(image.shape) == 2:
                cv2.imwrite(str(images_dir / f"{name}.jpg"), image)
            else:
                cv2.imwrite(str(images_dir / f"{name}.jpg"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        
        # Create visualizations
        viz_dir = save_path / "visualizations"
        viz_dir.mkdir(exist_ok=True)
        
        # Histogram comparison
        self.plot_histogram_comparison(enhancements, str(viz_dir / "histogram_comparison.png"))
        
        # Enhancement grid
        self.plot_enhancement_grid(enhancements, str(viz_dir / "enhancement_grid.png"))
        
        # Metrics comparison
        if metrics:
            self.plot_metrics_comparison(metrics, str(viz_dir / "metrics_comparison.png"))
            self.plot_enhancement_metrics_radar(metrics, str(viz_dir / "metrics_radar.png"))
        
        # Create HTML report
        self.create_html_report(original, enhancements, metrics, save_path)
        
        logger.info(f"Enhancement report created in {save_path}")
    
    def create_html_report(self, original: np.ndarray, enhancements: Dict[str, np.ndarray],
                          metrics: Optional[Dict[str, Dict[str, float]]] = None,
                          save_path: Path = Path("enhancement_report")) -> None:
        """
        Create an HTML report for the enhancement results.
        
        Args:
            original: Original image.
            enhancements: Dictionary of enhanced images.
            metrics: Optional quality metrics.
            save_path: Path to save the HTML report.
        """
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Image Enhancement Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .header {{ text-align: center; color: #1f77b4; }}
                .section {{ margin: 20px 0; }}
                .image-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px; }}
                .image-item {{ text-align: center; }}
                .image-item img {{ max-width: 100%; height: auto; border: 1px solid #ddd; }}
                .metrics-table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
                .metrics-table th, .metrics-table td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                .metrics-table th {{ background-color: #f2f2f2; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>🖼️ Image Enhancement Report</h1>
                <p>Generated on {np.datetime64('now')}</p>
            </div>
            
            <div class="section">
                <h2>Original Image</h2>
                <div class="image-item">
                    <img src="images/original.jpg" alt="Original Image">
                </div>
            </div>
            
            <div class="section">
                <h2>Enhanced Images</h2>
                <div class="image-grid">
        """
        
        for name, image in enhancements.items():
            html_content += f"""
                    <div class="image-item">
                        <h3>{name.replace('_', ' ').title()}</h3>
                        <img src="images/{name}.jpg" alt="{name}">
                    </div>
            """
        
        html_content += """
                </div>
            </div>
        """
        
        if metrics:
            html_content += """
            <div class="section">
                <h2>Quality Metrics</h2>
                <table class="metrics-table">
                    <tr>
                        <th>Enhancement</th>
                        <th>SSIM</th>
                        <th>PSNR (dB)</th>
                        <th>MSE</th>
                    </tr>
            """
            
            for name, metric_values in metrics.items():
                html_content += f"""
                    <tr>
                        <td>{name.replace('_', ' ').title()}</td>
                        <td>{metric_values.get('ssim', 'N/A'):.3f}</td>
                        <td>{metric_values.get('psnr', 'N/A'):.2f}</td>
                        <td>{metric_values.get('mse', 'N/A'):.2f}</td>
                    </tr>
                """
            
            html_content += """
                </table>
            </div>
            """
        
        html_content += """
            <div class="section">
                <h2>Visualizations</h2>
                <p>Check the visualizations/ directory for detailed charts and comparisons.</p>
            </div>
        </body>
        </html>
        """
        
        with open(save_path / "report.html", 'w') as f:
            f.write(html_content)
        
        logger.info(f"HTML report created: {save_path / 'report.html'}")


def create_enhancement_visualization(original: np.ndarray, enhancements: Dict[str, np.ndarray],
                                    metrics: Optional[Dict[str, Dict[str, float]]] = None,
                                    save_path: Optional[str] = None) -> None:
    """
    Create a comprehensive enhancement visualization.
    
    Args:
        original: Original image.
        enhancements: Dictionary of enhanced images.
        metrics: Optional quality metrics.
        save_path: Optional path to save visualizations.
    """
    visualizer = EnhancementVisualizer()
    
    # Create enhancement grid
    visualizer.plot_enhancement_grid(enhancements, save_path)
    
    # Create histogram comparison
    if save_path:
        hist_path = Path(save_path).parent / "histogram_comparison.png"
        visualizer.plot_histogram_comparison(enhancements, str(hist_path))
    
    # Create metrics comparison if available
    if metrics:
        if save_path:
            metrics_path = Path(save_path).parent / "metrics_comparison.png"
            visualizer.plot_metrics_comparison(metrics, str(metrics_path))
        else:
            visualizer.plot_metrics_comparison(metrics)
