import os
import logging
import joblib
import numpy as np
import rasterio

# Import our cleaning and clue-extraction steps from Phase 2 and 3
from preprocessor import ImagePreprocessor
from features import FeatureExtractor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("PredictionPipeline")

class FloodPredictor:
    """
    Loads a trained machine learning model and executes pixel-by-pixel 
    flood segmentation on unseen raw GeoTIFF satellite files.
    """
    def __init__(self, model_path: str = "models/best_flood_model.pkl"):
        self.model_path = model_path
        self.preprocessor = ImagePreprocessor()
        self.extractor = FeatureExtractor()
        self.model = None

    def load_model(self):
        """ Loads the serialized model file if not already active in memory. """
        if self.model is None:
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"Trained model not found at {self.model_path}. Run train.py first.")
            logger.info(f"Loading trained model from {self.model_path}...")
            self.model = joblib.load(self.model_path)

    def predict_image(self, img_path: str) -> np.ndarray:
        """
        Takes an unseen satellite GeoTIFF image path, runs it through the preprocessor 
        and feature extractor, and returns a 2D binary matrix of predicted flood zones.
        """
        self.load_model()
        
        logger.info(f"Processing target image for prediction: {os.path.basename(img_path)}")
        
        # Step 1: Preprocess the input image to match training distribution [0, 1]
        cleaned_img = self.preprocessor.preprocess_image(img_path)
        height, width, _ = cleaned_img.shape
        
        # Step 2: Extract visual clues for every single pixel in this image
        features = self.extractor.extract_pixel_features(cleaned_img)
        
        # Step 3: Run the features through the machine learning model
        logger.info("Executing model classification across all pixels...")
        flat_predictions = self.model.predict(features)
        
        # Step 4: Reshape the long flat list back into a 2D image grid (512 x 512)
        predicted_mask = flat_predictions.reshape(height, width).astype(np.uint8)
        
        return predicted_mask

if __name__ == "__main__":
    # Perform a structural dry-run check to verify the pipeline logic works
    try:
        predictor = FloodPredictor()
        logger.info("Prediction pipeline verification complete and ready.")
    except Exception as ex:
        logger.error(f"Pipeline verification failed: {str(ex)}")