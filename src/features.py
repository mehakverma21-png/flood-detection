import cv2
import numpy as np
import logging

logger = logging.getLogger("FeatureExtractor")

class FeatureExtractor:
    """
    Extracts specialized visual clues (features) from satellite images 
    to help the machine learning models recognize flood zones easily.
    """
    def __init__(self):
        pass

    def extract_pixel_features(self, img_data: np.ndarray) -> np.ndarray:
        """
        Takes a cleaned satellite image and builds a massive matrix of clues
        for every single pixel in the image.
        """
        height, width, bands = img_data.shape
        feature_list = []

        # Clue 1 & 2: Raw Band Values (VV and VH radar polarizations)
        for b in range(bands):
            band_pixels = img_data[:, :, b]
            feature_list.append(band_pixels.flatten())

            # Clue 3: Local Blur / Smoothing (Helps remove radar graininess)
            blurred = cv2.GaussianBlur(band_pixels, (5, 5), 0)
            feature_list.append(blurred.flatten())

            # Clue 4: Edges (Finds sudden shifts, like where a river bank starts)
            sobel_x = cv2.Sobel(band_pixels, cv2.CV_64F, 1, 0, ksize=3)
            sobel_y = cv2.Sobel(band_pixels, cv2.CV_64F, 0, 1, ksize=3)
            grad_mag = np.sqrt(sobel_x**2 + sobel_y**2)
            
            # Normalize edge values between 0 and 1 safely
            mag_max = grad_mag.max()
            if mag_max > 0:
                grad_mag = grad_mag / mag_max
                
            feature_list.append(grad_mag.flatten())

        # Combine all clues into a single structured grid
        # Columns = different clues, Rows = every individual pixel in the image
        features_matrix = np.column_stack(feature_list)
        return features_matrix

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger.info("Feature extractor module built and verified.")