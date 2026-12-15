# AI vs. Real: A Hybrid Image Detection System

A deep learning and machine learning project for detecting whether an image is AI-generated or real. The project combines classical feature-based classifiers with modern deep learning models, transfer learning, and explainability techniques to compare model performance on a binary image classification task.

## Project Overview

This project explores the problem of distinguishing real photographs from AI-generated images. The workflow in the notebook includes:

- Dataset loading and image inspection
- Train/validation/test splitting
- Classical feature extraction using color histograms, LBP, and edge statistics
- Traditional models such as SVM, Random Forest, and MLP
- Deep CNN training as a baseline
- Transfer learning using EfficientNet
- Ensemble voting across model outputs
- Grad-CAM visual explanations for interpretability

## Objective

To build and compare multiple image classification approaches for the binary task:

- Real image = 0
- AI-generated image = 1

## Project Structure

- `ai_vs_real_hybrid_project.ipynb` — main notebook containing all preprocessing, training, evaluation, and visualization steps
- `README.md` — project documentation

## Dataset

The notebook expects a local dataset directory containing two folders:

- `AI/` — AI-generated images
- `Real/` — real images

The project reads the dataset from a custom local path configured in the notebook:

- `BASE_DIR = '/Users/.../My Drive'`
- `DATA_ROOT = os.path.join(BASE_DIR, 'datasetfull')`
- `AI_DIR = os.path.join(DATA_ROOT, 'AI')`
- `REAL_DIR = os.path.join(DATA_ROOT, 'Real')`

You can update these paths to match your own local environment.

## Methodology

### 1. Data Preparation

- Image files are collected recursively from the `AI` and `Real` folders
- Labels are assigned as:
  - AI = 1
  - Real = 0
- A train/test split is created with stratification to preserve class balance
- Optional validation split is used when configured

### 2. Classical Machine Learning Pipeline

Feature vectors are built using:

- Color histogram features across RGB channels
- Local Binary Pattern (LBP)
- Edge density measures

These features are normalized and reduced using PCA before training models such as:

- SVM
- Random Forest
- MLP Classifier

### 3. Deep Learning Baseline

A custom CNN is trained with:

- Convolution + BatchNorm + ReLU blocks
- Max pooling layers
- Global average pooling
- Binary classification output layer

### 4. Transfer Learning

The project uses EfficientNet (`timm.create_model('efficientnet_b0', pretrained=True, num_classes=2)`) and freezes parts of the network before fine-tuning the classifier head.

### 5. Ensemble Learning

An ensemble combines predictions from:

- the simple CNN
- the transfer learning model
- the MLP classical classifier

by averaging predicted probabilities.

### 6. Explainability

Grad-CAM is used to visualize which regions of an image influenced the model prediction.

## Technologies Used

- Python
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- PyTorch
- Torchvision
- Albumentations
- timm
- torchinfo
- tqdm

## Requirements

Install the required Python packages:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn opencv-python tqdm
pip install torch torchvision timm torchinfo albumentations
```

## How to Run

1. Open the notebook in Jupyter or VS Code.
2. Ensure your dataset folder structure matches the expected `AI` and `Real` directories.
3. Update the dataset root path in the notebook if necessary.
4. Run the cells in order.
5. Review the training metrics, confusion matrices, ROC curve, and Grad-CAM output.

## Example Workflow

```python
# Example: check the dataset folders
BASE_DIR = '/your/path/to/dataset'
DATA_ROOT = os.path.join(BASE_DIR, 'datasetfull')
AI_DIR = os.path.join(DATA_ROOT, 'AI')
REAL_DIR = os.path.join(DATA_ROOT, 'Real')
```

## Evaluation Metrics

The notebook tracks and visualizes:

- Accuracy
- Confusion matrix
- Classification report
- ROC curve
- AUC score

## Expected Outcome

This project compares lightweight feature-based methods with deep learning models to assess which approach works best for AI-generated image detection. It is useful for research, experimentation, and benchmarking image authenticity detection pipelines.

## Results

- **98.72% accuracy** detecting AI-generated images with EfficientNet-B0 transfer learning
- Grad-CAM heatmaps show which image regions drove each prediction, so the model's decisions can be checked and trusted
- Compared against classical feature-based models (SVM, Random Forest, MLP), a custom CNN baseline and an ensemble

## Notes

- The notebook is written to work on a local machine and uses a custom dataset path.
- For macOS, the project sets `NUM_WORKERS = 0` to avoid multiprocessing issues in some notebook environments.
- The notebook supports both validation-based training and full-data training depending on configuration.

## License

This project is provided for educational and research purposes.

## Author

**Srikanth Nenta**, AI Engineer · MSc Artificial Intelligence, University of East London · [LinkedIn](https://www.linkedin.com/in/srikanthnenta) · [GitHub](https://github.com/SRIKANTHNENTA)
