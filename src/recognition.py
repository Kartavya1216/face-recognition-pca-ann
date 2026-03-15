import argparse
import os
import pickle
from typing import Tuple

import cv2
import numpy as np


def preprocess_image(image_path: str, img_size: Tuple[int, int] = (100, 100)):

    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    img = cv2.resize(img, img_size)

    vec = img.astype(np.float32).reshape(-1, 1) / 255.0

    return vec


def recognize_face(image_path: str, model_path: str):

    if not os.path.isfile(model_path):
        raise FileNotFoundError("Model not found")

    with open(model_path, "rb") as f:
        bundle = pickle.load(f)

    pca = bundle["pca"]
    ann = bundle["ann"]
    le = bundle["label_encoder"]
    train_features = bundle["train_features"]
    threshold = bundle["distance_threshold"]
    img_size = tuple(bundle.get("img_size", (100, 100)))

    face_vec = preprocess_image(image_path, img_size)

    features = pca.transform(face_vec)

    # DISTANCE CHECK (IMPORTANT PART)
    distances = np.linalg.norm(train_features - features, axis=1)

    min_distance = float(np.min(distances))

    if min_distance > threshold:
        return "Unknown Person", min_distance

    probs = ann.predict_proba(features)

    conf = float(np.max(probs))

    pred_class = int(np.argmax(probs))

    label = str(le.inverse_transform([pred_class])[0])

    return label, conf


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--image", required=True)

    parser.add_argument(
        "--model",
        default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results", "model_k30.pkl")),
    )

    args = parser.parse_args()

    label, score = recognize_face(args.image, args.model)

    print("Prediction:", label)
    print("Score:", score)


if __name__ == "__main__":
    main()