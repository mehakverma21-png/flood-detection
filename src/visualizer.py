import os
import logging
import numpy as np
import matplotlib.pyplot as plt

# Import our custom discovery, preprocessing, and prediction tools
from dataset_inspector import DatasetInspector
from preprocessor import ImagePreprocessor
from predict import FloodPredictor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("Visualizer")

class FloodVisualizer:
    """
    Generates comparative visualization matrices highlighting original image bands,
    ground truth boundaries, and machine learning predictions.
    """
    def __init__(self):
        self.preprocessor = ImagePreprocessor()
        self.predictor = FloodPredictor()

    def generate_comparison_plot(self, img_path: str, mask_path: str, output_dir: str = "app/static/results"):
        """
        Creates an extensive side-by-side visualization plot and saves it as an image asset.
        """
        # Ensure target directory structure exists for assets
        os.makedirs(output_dir, exist_ok=True)
        
        # Load and process arrays from our modular pipelines
        img = self.preprocessor.preprocess_image(img_path)
        ground_truth = self.preprocessor.preprocess_mask(mask_path)
        predicted_mask = self.predictor.predict_image(img_path)
        
        # Extract the first channel (VV polarisation) to use as a gray background
        vv_channel = img[:, :, 0]
        
        # Create an RGB overlay image where predicted water pixels are highlighted in bright blue
        overlay = np.zeros((*vv_channel.shape, 3), dtype=np.uint8)
        bg_gray = (vv_channel * 255).astype(np.uint8)
        overlay[:, :, 0] = bg_gray
        overlay[:, :, 1] = bg_gray
        overlay[:, :, 2] = np.where(predicted_mask == 1, 255, bg_gray)

        # Build a matplotlib plotting grid canvas (1 row, 4 side-by-side panels)
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        
        # Panel 1: The Raw Satellite Radar backscatter view
        axes[0].imshow(vv_channel, cmap='gray')
        axes[0].set_title("Sentinel-1 SAR (VV Band)")
        axes[0].axis('off')
        
        # Panel 2: The actual real flood boundary (Label)
        axes[1].imshow(ground_truth, cmap='Blues', interpolation='nearest')
        axes[1].set_title("Ground Truth Flood Mask")
        axes[1].axis('off')
        
        # Panel 3: What our AI model calculated
        axes[2].imshow(predicted_mask, cmap='Blues', interpolation='nearest')
        axes[2].set_title("Predicted Flood Mask")
        axes[2].axis('off')
        
        # Panel 4: Grayscale backdrop with predicted water highlighted in blue
        axes[3].imshow(overlay)
        axes[3].set_title("Prediction Blueprint Overlay")
        axes[3].axis('off')
        
        plt.tight_layout()
        
        # Construct path strings dynamically to avoid hardcoded file mismatches
        save_filename = os.path.basename(img_path).replace(".tif", "_comparison.png").replace(".tiff", "_comparison.png")
        save_path = os.path.join(output_dir, save_filename)
        
        # Save plot to storage
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"Visual validation plot cleanly saved to: {save_path}")
        return save_filename

if __name__ == "__main__":
    visualizer = FloodVisualizer()
    
    # Run rapid dataset lookups to pick an instance to visualize
    inspector = DatasetInspector("data/raw/floodData")
    inspector.scan_dataset()
    pairs = inspector.align_pairs()
    
    if pairs:
        # Generate plot from the very first pair to test runtime logic
        visualizer.generate_comparison_plot(str(pairs[0][0]), str(pairs[0][1]))
        logger.info("Visualizer module dry test completed smoothly.")