# Vision-Based GPS & Orientation Predictor

## Project Overview

Vision-Based GPS & Orientation Predictor is an advanced computer vision project designed to predict the precise geographic location (latitude and longitude), camera orientation (angle), and campus region ID (1–15) of images captured within the IIIT Hyderabad campus. The system leverages a manually annotated dataset consisting of 400 images per region, collected across 15 color-coded campus regions. Each image is accompanied by comprehensive metadata including GPS coordinates, capture timestamp, and orientation angle.

**Project Phases:**
- **Phase 1**: Data collection and annotation across 15 campus regions
- **Phase 2**: Model development, training, and comprehensive evaluation

## Exceptional Performance Achievements

- **Direction Prediction**: Achieved <18° angular error
- **Region Classification**: Achieved >97% classification accuracy  
- **Geo-coordinate Prediction**: Achieved lowest MSE in coordinate prediction


## Dataset Description

- **Total Images**: 6000 images (400 per region)
- **Regions**: 15 color-coded campus areas at IIIT Hyderabad
- **Annotations**: GPS coordinates (latitude/longitude), capture angle, timestamp
- **Data Split**: Training and validation sets for model development

## Project Structure

```
Vision-Based-GPS-Orientation-Predictor/
├── .gitignore                    # Git ignore file
├── README.md                     # Master documentation
├── requirements.txt              # Python dependencies
├── data/                         # Placeholder for dataset files
├── docs/                         # Module-specific documentation
│   ├── direction_module.md       # Camera orientation docs
│   ├── latlong_module.md         # Geographic coordinates docs
│   └── region_module.md          # Region classification docs
├── notebooks/                    # Jupyter notebooks for training/inference
│   ├── 01_direction_prediction.ipynb
│   ├── 02_latlong_prediction.ipynb
│   └── 03_region_classification.ipynb
└── results/                      # Output predictions
    ├── final_angle.csv
    ├── final_latlong_test.csv
    └── final_region.csv
```

## Model Architecture Summary

### 1. Direction Prediction (Angle Estimation)
- **Model**: Fine-tuned DINOv2 ViT-B/14 with custom regression head
- **Output**: Camera orientation angle (0-360°)
- **Representation**: (cos, sin) coordinates for angle continuity
- **Performance**: Mean Absolute Error (MAE) in degrees

### 2. Geographic Coordinates (Lat/Long Prediction)
- **Model**: DINOv2 ViT-B/14 with coordinate regression head
- **Output**: Precise latitude and longitude coordinates
- **Normalization**: Statistical normalization for training stability
- **Performance**: Mean Squared Error (MSE) for coordinate accuracy

### 3. Region Classification (Campus Area ID)
- **Model**: Swin Transformer (swin_base_patch4_window7_224)
- **Output**: Region ID classification (1-15)
- **Techniques**: Advanced augmentation, focal loss, hard example mining
- **Performance**: Classification accuracy percentage

## Technical Innovations

### Advanced Training Techniques
- **Mixed Precision Training**: PyTorch AMP for memory efficiency
- **Transfer Learning**: Strategic layer freezing and gradual unfreezing
- **Data Augmentation**: RandAugment, MixUp, CutMix for robustness
- **Regularization**: Dropout, stochastic depth, weight decay
- **Optimization**: Specialized optimizers (RAdam + Lookahead, AdamW)

### Model-Specific Features
- **Direction**: Unit circle representation prevents angle discontinuity
- **Coordinates**: Statistical normalization improves convergence
- **Region**: Focal loss handles class imbalance effectively

## Results and Performance

| Task | Model | Best Performance | Metric |
|------|-------|------------------|--------|
| Direction | DINOv2 ViT-B/14 | <18° Angular Error | MAE (degrees) |
| Coordinates | DINOv2 ViT-B/14 | Lowest MSE | Geographic Distance |
| Region | Swin Transformer | >97% Accuracy | Classification % |


## Usage Instructions

### Environment Setup
```bash
# Install required packages
pip install torch torchvision timm torch-optimizer scikit-learn
pip install pandas numpy pillow matplotlib tqdm
```

### Running Individual Models

1. **Direction Prediction**:
   - Navigate to `notebooks/` folder
   - Open `01_direction_prediction.ipynb` in Jupyter
   - Update data paths and run cells

2. **Coordinate Prediction**:
   - Navigate to `notebooks/` folder
   - Open `02_latlong_prediction.ipynb` in Jupyter
   - Load pre-trained model and run inference

3. **Region Classification**:
   - Navigate to `notebooks/` folder
   - Open `03_region_classification.ipynb` in Jupyter
   - Configure environment and train model

### Data Requirements
- Place training images in `data/images_train/` directory
- Place validation images in `data/images_val/` directory
- Place label CSV files in `data/`: `labels_train_updated.csv`, `labels_val_updated.csv`

## Key Features

### Robust Architecture
- **Transformer-based**: Leverages attention mechanisms for spatial understanding
- **Multi-scale Processing**: Handles various image resolutions and crops
- **Transfer Learning**: Builds upon powerful pre-trained vision models

### Advanced Training
- **Gradient Accumulation**: Enables large effective batch sizes
- **Learning Rate Scheduling**: OneCycleLR and cosine annealing
- **Early Stopping**: Prevents overfitting with validation monitoring

### Production Ready
- **Model Checkpointing**: Automatic saving of best models
- **Inference Pipeline**: Efficient batch processing for predictions
- **Output Formatting**: Structured CSV outputs for submissions

## Technical Requirements

- **Hardware**: CUDA-capable GPU recommended
- **Software**: Python 3.7+, PyTorch 1.9+, torchvision
- **Memory**: 8GB+ GPU memory for optimal training
- **Storage**: 5GB+ for dataset and model checkpoints

## Dataset Links

[Dataset Link](https://drive.google.com/drive/folders/1wLcTK2bwtyHHZNzrOXBS681PRMwE4r3F?usp=sharing)

## Project Timeline

- **Phase 1**: Campus data collection and manual annotation
- **Phase 2**: Model development, training, and comprehensive evaluation
- **Evaluation**: Performance assessment on held-out test set


---
