# Cardiac MRI Segmentation (ResNet and FC-DenseNet)

Deep learning prototypes that segment heart structures in short-axis cardiac MRI: **right ventricle (RV), myocardium (Myo) and left ventricle (LV)**, on end-diastole (ED) and end-systole (ES) frames.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-FF6F00?logo=tensorflow&logoColor=white)

## Approach

| Part | What it does |
|---|---|
| `augmentation/` | Offline augmentation of images and masks together: flipping (horizontal and vertical), rotation and shear, so the labels stay aligned. |
| `train_resnet_segmenter.py` | PyTorch pipeline: custom `Dataset` that pairs images and masks by frame number, ResNet18 style residual encoder with a transposed-convolution decoder, training loop with Dice and IoU tracking, best-checkpoint saving. |
| `notebooks/resnet_segmentation_final.ipynb` | Final ResNet segmenter run with evaluation and plots. |
| `notebooks/resnet_segmentation.ipynb` | ResNet18 and ResNet34 encoder experiments. |
| `notebooks/fcdensenet_training_kaggle.ipynb` | FC-DenseNet trained on Kaggle with `segmentation_models` and a focal + Dice loss, evaluated per class with Dice and IoU. |

## Results

Validation curves of the ResNet segmenter over 100 epochs. Validation accuracy reaches **96.2%**, Dice settles around **0.89** and IoU around **0.80**.

<p align="center"><img src="docs/validation_performance.png" width="760" alt="Validation loss, accuracy, Dice and IoU per epoch"></p>

## Data

The MRI images and masks are not included. Place them as:

```
data/ed_training, data/ed_training_gt, data/ed_testing, data/ed_testing_gt
data/es_training, data/es_training_gt, data/es_testing, data/es_testing_gt
```

## Author

**Muhammad Nebiel Wareth**, AI engineer (deep learning coursework project) · [LinkedIn](https://www.linkedin.com/in/muhammadnebielwareth)
