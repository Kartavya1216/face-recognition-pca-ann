# Face Recognition using PCA (Eigenfaces) + ANN

This project implements an end-to-end **face recognition** pipeline using:

- **PCA (Eigenfaces)** implemented manually in NumPy (dimensionality reduction)
- **ANN classifier** using `sklearn.neural_network.MLPClassifier`

It supports:

- Loading a dataset organized by **person folders**
- Train/test split (**60% train / 40% test**)
- Training PCA + ANN
- Evaluating accuracy for multiple PCA component values \(k\)
- **Imposter detection**: if confidence < 0.6 → `"Unknown Person"`
- Plotting **accuracy vs k** to `results/accuracy_vs_k.png`

## Dataset format

Place your dataset in `dataset/` like this:

```
dataset/
  person1/
    img1.jpg
    img2.jpg
  person2/
    img1.jpg
    img2.jpg
  person3/
    img1.jpg
```

Each folder name is treated as the **class label**.

If your dataset has an extra container folder (for example `dataset/faces/person/img.jpg`), run with:

```bash
python src/train.py --dataset_dir dataset/faces
```

(`src/dataset_loader.py` also attempts to auto-detect this case when it’s unambiguous.)

## How PCA Eigenfaces works (high level)

Each face image is:

1. converted to grayscale
2. resized to **100×100**
3. flattened into a vector of length 10,000

PCA computes:

- the **mean face**
- a set of top eigenvectors (principal components) called **eigenfaces**

Each face is projected onto the top \(k\) eigenfaces, producing a \(k\)-dimensional feature vector used for classification.

## ANN classifier

We train an MLP (ANN) on PCA features:

- `hidden_layer_sizes=(100,)`
- `activation="relu"`
- `max_iter=500`

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run training (single k)

This trains PCA+ANN for one chosen `k` (default: 30) and saves a model bundle to `results/model_k{k}.pkl`.

```bash
python src/train.py
```

Custom k:

```bash
python src/train.py --k 20
```

Example console output:

```
Training PCA with k = 10
Accuracy = 0.8200
```

## Run evaluation (accuracy vs k plot)

This runs the full experiment for k values `10,20,30,40,50` and saves the plot:

- `results/accuracy_vs_k.png`

```bash
python src/evaluate.py
```

## Recognize a new face image (with imposter detection)

After training, run:

```bash
python src/recognition.py --image path/to/test.jpg --model results/model_k30.pkl
```

If the max predicted probability is below the threshold (default 0.6), it returns:

- `"Unknown Person"`

You can change the threshold:

```bash
python src/recognition.py --image path/to/test.jpg --model results/model_k30.pkl --threshold 0.7
```

## Project structure

```
face_recognition_pca_ann/
  dataset/
  src/
    dataset_loader.py
    pca_model.py
    ann_model.py
    train.py
    evaluate.py
    recognition.py
  results/
  requirements.txt
  README.md
```

