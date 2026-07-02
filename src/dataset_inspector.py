import os
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import rasterio

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("DatasetInspector")

class DatasetInspector:
    """
    Handles discovery, pair-validation, and metadata inspection of the 
    Sen1Floods11 dataset within the target directory structure.
    """
    def __init__(self, base_dir: str):
        self.base_dir = Path(base_dir)
        self.image_paths: List[Path] = []
        self.mask_paths: List[Path] = []
        self.matched_pairs: List[Tuple[Path, Path]] = []

    def scan_dataset(self) -> Dict[str, int]:
        """
        Scans the base directory for GeoTIFF files and sorts them into 
        images and masks based on directory naming or filename patterns.
        """
        logger.info(f"Scanning directory: {self.base_dir.resolve()}")
        if not self.base_dir.exists():
            raise FileNotFoundError(f"The specified base directory does not exist: {self.base_dir}")

        all_tifs = list(self.base_dir.rglob("*.tif")) + list(self.base_dir.rglob("*.tiff"))
        logger.info(f"Found {len(all_tifs)} total GeoTIFF files.")

        if all_tifs:
            logger.info("--- DIAGNOSTIC: Printing first 5 file paths to check structure ---")
            for i, path in enumerate(all_tifs[:5]):
                logger.info(f"Sample {i+1}: {path.relative_to(self.base_dir)}")
            logger.info("-----------------------------------------------------------------")

        for tif in all_tifs:
            path_str = str(tif.resolve())
            
            # Refined criteria: target files containing specific label markers in the immediate file name
            # or in specific subdirectories, avoiding false positives from parent folders.
            filename_lower = tif.name.lower()
            parent_lower = tif.parent.name.lower()
            
            if "label" in filename_lower or "mask" in filename_lower or "label" in parent_lower:
                self.mask_paths.append(tif)
            elif "source" in filename_lower or "s1hand" in filename_lower or "source" in parent_lower:
                self.image_paths.append(tif)
            else:
                # Fallback: if ambiguous, separate by standard Sen1Floods11 folder split keywords
                if "source" in path_str.lower():
                    self.image_paths.append(tif)
                else:
                    self.mask_paths.append(tif)

        self.image_paths.sort()
        self.mask_paths.sort()

        stats = {
            "total_images": len(self.image_paths),
            "total_masks": len(self.mask_paths)
        }
        logger.info(f"Categorization complete: {stats['total_images']} images, {stats['total_masks']} masks.")
        return stats

    def align_pairs(self) -> List[Tuple[Path, Path]]:
        """
        Matches source satellite images with their corresponding ground truth masks.
        """
        self.matched_pairs = []
        mask_dict: Dict[str, Path] = {}
        
        for mask_path in self.mask_paths:
            # Normalize key by stripping known Sen1Floods11 suffixes
            key = mask_path.name.replace("_LabelHand3D", "").replace("_label", "").replace("_mask", "").replace(".tif", "").replace(".tiff", "")
            mask_dict[key] = mask_path

        for img_path in self.image_paths:
            key = img_path.name.replace("_S1Hand", "").replace("_source", "").replace(".tif", "").replace(".tiff", "")
            if key in mask_dict:
                self.matched_pairs.append((img_path, mask_dict[key]))
            else:
                # Substring matching fallback
                for mask_key, mask_path in mask_dict.items():
                    if mask_key in img_path.name or img_path.name.split('_')[0] in mask_key:
                        self.matched_pairs.append((img_path, mask_path))
                        break

        logger.info(f"Successfully matched {len(self.matched_pairs)} image-mask pairs.")
        return self.matched_pairs

    def inspect_metadata(self, file_path: Path) -> Optional[Dict]:
        """
        Opens a single GeoTIFF file using Rasterio to parse full geospatial metadata profile.
        """
        logger.info(f"Inspecting metadata for: {file_path.name}")
        try:
            with rasterio.open(file_path) as src:
                metadata = {
                    "filename": file_path.name,
                    "crs": str(src.crs) if src.crs else "None",
                    "width": src.width,
                    "height": src.height,
                    "bands": src.count,
                    "resolution": src.res,
                    "transform": [val for val in src.transform][:6],
                    "data_types": [src.dtypes[i] for i in range(src.count)],
                    "nodata": src.nodata
                }
                logger.info(f"  - Dimensions: {metadata['width']}x{metadata['height']}")
                logger.info(f"  - Coordinate Reference System: {metadata['crs']}")
                logger.info(f"  - Count of Bands: {metadata['bands']} | Dtypes: {metadata['data_types']}")
                logger.info(f"  - Resolution (x, y): {metadata['resolution']}")
                return metadata
        except Exception as e:
            logger.error(f"Failed reading metadata from {file_path}: {str(e)}", exc_info=True)
            return None

if __name__ == "__main__":
    target_data_dir = "data/raw/floodData"
    inspector = DatasetInspector(base_dir=target_data_dir)
    
    try:
        counts = inspector.scan_dataset()
        pairs = inspector.align_pairs()
        
        if pairs:
            print("\n=== SAMPLE IMAGE METADATA ===")
            inspector.inspect_metadata(pairs[0][0])
            print("\n=== SAMPLE MASK METADATA ===")
            inspector.inspect_metadata(pairs[0][1])
    except Exception as ex:
        logger.error(f"Execution halted during runtime inspection: {str(ex)}")