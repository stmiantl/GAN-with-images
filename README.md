# Monet-Style Image Generation with DCGAN

## Overview
This project implements a Deep Convolutional Generative Adversarial Network (DCGAN) to generate Monet-style images using the Kaggle “GAN – Getting Started” dataset. The goal is to train a generator capable of producing original 256×256 RGB images that resemble Claude Monet’s artistic style and produce 7,000–10,000 images for MiFID evaluation.

## Dataset
The dataset contains:
- 300 Monet paintings
- 7,028 photos
All images are 256×256×3 and provided in JPEG and TFRecord formats.

## Model Architecture
### Generator
- 128‑dimensional noise → 256×256×3 image
- Dense projection → reshape → Conv2DTranspose blocks
- Batch Normalization + LeakyReLU
- Output activation: tanh

### Discriminator
- Convolutional classifier
- Conv2D downsampling layers
- LeakyReLU + Dropout
- Final sigmoid probability

## Training Strategy
- Normalize images to [−1, 1]
- Binary cross‑entropy loss
- Adam optimizer (lr=1e−4, β1=0.5)
- Real label smoothing
- Batch size 8
- 100 training epochs

## EDA Summary
- All images validated at correct 256×256 resolution
- Pixel histograms confirm full dynamic range
- Monet images show soft textures ideal for generative modeling
- No corrupted files detected

## Results & Analysis
- Generator produces visually Monet-like images after training
- Losses oscillate as expected in GAN training
- Final model stable enough to generate thousands of new samples
- Output prepared for MiFID scoring on Kaggle

## Image Generation
Generated images are saved as:
monet_00000.jpg … monet_06999.jpg
Then compressed as `images.zip` for submission.

## Project Structure
data/  
models/  
generated/  
images.zip  
train_dcgan.py  
generate_images.py  
README.md  

## Conclusion
The project demonstrates end‑to‑end GAN training for artistic style generation, producing Monet-like images from a small dataset. Future improvements could include CycleGAN, WGAN‑GP, attention layers, and data augmentation.

