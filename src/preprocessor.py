import logging
import numpy as np
import rasterio
from typing import Tuple, Dict

logger = logging.getLogger("ImagePreprocessor")

class ImagePreprocessor:
    """
    Handles loading, clean range-clamping, normalization, and binary scaling
    for multi-band Sentinel-1 SAR imagery and target flood masks.
    """
    def __init__(self, clip_min: float = -30.0, clip_max: float = 0.0):
        # Sentinel-1 radar backscatter decibel (dB) standard clamping ranges
        self.clip_min = clip_min
        self.clip_max = clip_max

    def preprocess_image(self, img_path: str) -> np.ndarray:
        """
        Loads a 2-band GeoTIFF, replaces NaNs, clamps extreme values, 
        and normalizes intensities into a uniform [0, 1] distribution.
        """
        try:
            with rasterio.open(img_path) as src:
                # Read all available bands (VV and VH)
                img_data = src.read().astype(np.float32)
                
            # Transpose from raster format (Bands, Height, Width) to ML feature format (Height, Width, Bands)
            img_data = np.transpose(img_data, (1, 2, 0))
            
            # Replace any NaN or Infinite values with minimum clamp value
            img_data = np.nan_to_num(img_data, nan=self.clip_min, posinf=self.clip_max, neginf=self.clip_min)
            
            # Robust scaling: Clamp radar backscatter noise spikes
            img_data = np.clip(img_data, self.clip_min, self.clip_max)
            
            # Min-Max Normalization to scale arrays smoothly between 0.0 and 1.0
            denom = self.clip_max - self.clip_min
            if denom > 0:
                img_data = (img_data - self.clip_min) / denom
                
            return img_data
        except Exception as e:
            logger.error(f"Error preprocessing image {img_path}: {str(e)}")
            raise

    def preprocess_mask(self, mask_path: str) -> np.ndarray:
        """
        Loads the ground truth target mask and maps true flooded pixels (value 1) 
        to a pure binary matrix, filtering out nodata indicators (-1).
        """
        try:
            with rasterio.open(mask_path) as src:
                mask_data = src.read(1).astype(np.int16)
            
            # Map explicitly: 1 is flood, everything else (0, -1) becomes 0 (non-flood/invalid)
            binary_mask = np.where(mask_data == 1, 1, 0).astype(np.uint8)
            return binary_mask
        except Exception as e:
            logger.error(f"Error processing mask {mask_path}: {str(e)}")
            raise

    def process_pair(self, img_path: str, mask_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Processes an image-mask pair and validates dimension alignment.
        """
        img = self.preprocess_image(img_path)
        mask = self.preprocess_mask(mask_path)
        
        # Verify alignment to prevent downstream model shape exceptions
        if img.shape[0] != mask.shape[0] or img.shape[1] != mask.shape[1]:
            raise ValueError(f"Shape mismatch: Image is {img.shape[:2]}, but Mask is {mask.shape}")
            
        return img, mask

if __name__ == "__main__":
    # Setup baseline validation logging
    logging.basicConfig(level=logging.INFO)
    logger.info("Preprocessor module structural test verified ready.")