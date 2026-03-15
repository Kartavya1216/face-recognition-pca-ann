import os
from typing import List, Tuple

import cv2
import numpy as np


def _is_image_file(filename: str) -> bool:
    ext = os.path.splitext(filename)[1].lower()
    return ext in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".pgm"}


def _dir_contains_class_folders_with_images(dataset_dir: str) -> bool:
    if not os.path.isdir(dataset_dir):
        return False
    subdirs = [d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))]
    if not subdirs:
        return False
    for d in subdirs:
        p = os.path.join(dataset_dir, d)
        try:
            files = os.listdir(p)
        except OSError:
            continue
        if any(_is_image_file(f) for f in files):
            return True
    return False


def load_dataset(
    dataset_dir: str,
    img_size: Tuple[int, int] = (100, 100),
    auto_descend: bool = True,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    """
    Load a face dataset organized as:
      dataset/person_name/img1.jpg
      dataset/person_name/img2.jpg

    Returns:
      faces_matrix: np.ndarray of shape (pixels, n_images)
      labels: np.ndarray of shape (n_images,) with string class labels (folder names)
      class_names: sorted list of class (folder) names
      image_paths: list of file paths aligned with columns of faces_matrix
    """
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    class_names = sorted(
        d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))
    )
    if not class_names:
        raise ValueError(
            f"No class subfolders found in dataset directory: {dataset_dir}"
        )

    faces: List[np.ndarray] = []
    labels: List[str] = []
    image_paths: List[str] = []

    for cls in class_names:
        cls_dir = os.path.join(dataset_dir, cls)
        filenames = sorted(f for f in os.listdir(cls_dir) if _is_image_file(f))
        for fname in filenames:
            path = os.path.join(cls_dir, fname)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                # Skip unreadable files rather than crashing.
                continue

            img = cv2.resize(img, img_size, interpolation=cv2.INTER_AREA)
            vec = img.astype(np.float32).reshape(-1) / 255.0
            faces.append(vec)
            labels.append(cls)
            image_paths.append(path)

    if not faces:
        # Some users keep an extra container folder under dataset/ (e.g., dataset/faces/person/img.jpg).
        # If this directory has no readable images, try to auto-descend one level when unambiguous.
        if auto_descend:
            candidates = []
            for child in sorted(os.listdir(dataset_dir)):
                child_path = os.path.join(dataset_dir, child)
                if _dir_contains_class_folders_with_images(child_path):
                    candidates.append(child_path)
            if len(candidates) == 1:
                return load_dataset(candidates[0], img_size=img_size, auto_descend=False)

        raise ValueError(
            "No readable images found under dataset directory: "
            f"{dataset_dir}. Ensure images are inside per-person folders (dataset/person/img.jpg), "
            "or pass the correct --dataset_dir (e.g., dataset/faces)."
        )

    X = np.stack(faces, axis=0)  # (n_images, pixels)
    faces_matrix = X.T  # (pixels, n_images) as required
    labels_arr = np.array(labels, dtype=object)
    return faces_matrix, labels_arr, class_names, image_paths

