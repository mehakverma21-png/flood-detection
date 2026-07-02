import os
import logging
import joblib
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from dataset_inspector import DatasetInspector
from preprocessor import ImagePreprocessor
from features import FeatureExtractor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("ModelTrainer")

class ModelTrainer:
    """
    Manages loading, balanced data assembly, training execution, 
    and performance benchmarking for flood detection classifiers.
    """
    def __init__(self, sample_limit: int = 60):
        # Doubled the dataset sample size to give the model more real patterns
        self.sample_limit = sample_limit
        self.preprocessor = ImagePreprocessor()
        self.extractor = FeatureExtractor()
        
        # Hyper-parameter Tuning: Increased estimators, removed strict depth restrictions,
        # and introduced balanced class weighting to maximize F1 and IoU scores.
        self.models = {
            "Decision_Tree": DecisionTreeClassifier(max_depth=20, min_samples_split=5, random_state=42),
            "Random_Forest": RandomForestClassifier(n_estimators=100, max_depth=20, class_weight="balanced", random_state=42, n_jobs=-1)
        }

    def prepare_training_data(self, matched_pairs: list) -> tuple:
        """
        Extracts features and builds a balanced dataset with an equal distribution 
        of flood (1) and non-flood (0) pixels to prevent class bias.
        """
        logger.info(f"Extracting features and balancing classes from {self.sample_limit} images...")
        
        X_flood_list = []
        X_dry_list = []
        
        for img_path, mask_path in matched_pairs[:self.sample_limit]:
            try:
                img, mask = self.preprocessor.process_pair(str(img_path), str(mask_path))
                features = self.extractor.extract_pixel_features(img)
                flat_mask = mask.flatten()
                
                flood_indices = np.where(flat_mask == 1)[0]
                dry_indices = np.where(flat_mask == 0)[0]
                
                if len(flood_indices) == 0:
                    continue
                    
                X_flood_list.append(features[flood_indices])
                
                np.random.seed(42)
                sampled_dry_indices = np.random.choice(dry_indices, size=min(len(flood_indices), len(dry_indices)), replace=False)
                X_dry_list.append(features[sampled_dry_indices])
                
            except Exception as e:
                logger.warning(f"Skipping pair due to processing error: {str(e)}")
                continue

        if not X_flood_list or not X_dry_list:
            raise ValueError("Insufficient flood data found in the processed image sample subset.")

        X_flood = np.vstack(X_flood_list)
        X_dry = np.vstack(X_dry_list)
        
        y_flood = np.ones(len(X_flood), dtype=np.uint8)
        y_dry = np.zeros(len(X_dry), dtype=np.uint8)
        
        X = np.vstack([X_flood, X_dry])
        y = np.concatenate([y_flood, y_dry])
        
        shuffle_idx = np.random.permutation(len(X))
        X, y = X[shuffle_idx], y[shuffle_idx]
        
        logger.info(f"Balanced Dataset Ready! Total Samples: {X.shape[0]} ({len(y_flood)} Flood, {len(y_dry)} Dry)")
        return X, y

    def compute_iou(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """ Calculates Intersection over Union (IoU) for the flood class (1). """
        intersection = np.sum((y_true == 1) & (y_pred == 1))
        union = np.sum((y_true == 1) | (y_pred == 1))
        return float(intersection / union) if union > 0 else 0.0

    def run_training_pipeline(self, data_dir: str, save_dir: str):
        """ Runs training, prints balanced validation statistics, and exports model file. """
        inspector = DatasetInspector(data_dir)
        inspector.scan_dataset()
        pairs = inspector.align_pairs()
        
        if not pairs:
            raise ValueError("No matching image-mask pairs found.")

        X, y = self.prepare_training_data(pairs)
        
        split_idx = int(len(X) * 0.8)
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]

        best_score = -1.0
        best_model = None
        best_model_name = ""
        
        os.makedirs(save_dir, exist_ok=True)
        print("\n" + "="*50 + "\n TUNED BALANCED MODEL BENCHMARKING RESULTS \n" + "="*50)

        for name, model in self.models.items():
            logger.info(f"Training model: {name}...")
            model.fit(X_train, y_train)
            
            preds = model.predict(X_val)
            
            acc = accuracy_score(y_val, preds)
            prec = precision_score(y_val, preds, zero_division=0)
            rec = recall_score(y_val, preds, zero_division=0)
            f1 = f1_score(y_val, preds, zero_division=0)
            iou = self.compute_iou(y_val, preds)

            print(f"\n[{name}] metrics:")
            print(f"  - Accuracy : {acc:.4f}")
            print(f"  - Precision: {prec:.4f}")
            print(f"  - Recall   : {rec:.4f}")
            print(f"  - F1-Score : {f1:.4f}")
            print(f"  - IoU Score: {iou:.4f}")

            if iou > best_score:
                best_score = iou
                best_model = model
                best_model_name = name

        if best_model is not None:
            model_save_path = os.path.join(save_dir, "best_flood_model.pkl")
            joblib.dump(best_model, model_save_path)
            print("\n" + "="*50)
            logger.info(f"🏆 Best model chosen: {best_model_name} (IoU: {best_score:.4f})")
            logger.info(f"💾 Model file saved successfully at: {model_save_path}")
            print("="*50 + "\n")

if __name__ == "__main__":
    trainer = ModelTrainer(sample_limit=60)
    trainer.run_training_pipeline(data_dir="data/raw/floodData", save_dir="models")