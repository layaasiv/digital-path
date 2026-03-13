# Style Transfer for Batch Effect Correction in Digital Pathology

Applying neural style transfer to minimize staining batch effects in H&E histology images, using VGG16 feature-based optimization and CLIP embeddings for evaluation.

## Tools & Technologies
- **Framework:** PyTorch
- **Feature extraction:** VGG16 (torchvision)
- **Evaluation:** CLIP (OpenAI via HuggingFace)
- **Libraries:** NumPy, Matplotlib

## Overview
Batch effects such as variations in staining, scanning, or sample preparation are a common challenge in computational pathology. They can degrade model performance when training data comes from multiple sources. This project explores neural style transfer as a lightweight approach to harmonize the visual style of H&E images across batches.

A learnable image tensor is optimized directly using MSE loss against VGG16 intermediate features of a target image, transferring the target's staining style onto the input image while preserving its underlying tissue content.

## Method
```python
class TensorModel(nn.Module):
    def __init__(self, t):
        super().__init__()
        self.t = nn.Parameter(t.clone())  # optimized image tensor

    def forward(self, x=0):
        return self.t
```
- The model treats the output image itself as a learnable parameter
- VGG16 intermediate layer activations of the target image serve as style targets
- MSE loss between activations drives the optimization

## Evaluation
Results were evaluated using cosine similarity of CLIP embeddings between the generated image and the target image:

| Metric | Score |
|---|---|
| Content preservation (vs. input) | 0.967 |
| Style similarity (vs. target) | 0.917 |

High scores on both metrics indicate successful style transfer with minimal content degradation.

> **Note:** This is a proof-of-concept on n=1 image pair. Results demonstrate the feasibility of the approach but are not statistically generalizable.

## Limitations & Future Directions
- Scale to multiple image pairs for robust evaluation
- Compare against other harmonization methods (e.g. CycleGAN, StainNet)
- Evaluate downstream impact on a classification model trained across batches

## Setup
```bash
pip install torch torchvision transformers numpy matplotlib
```
Clone the repo and run `he_batch_effect.ipynb` in Jupyter or VS Code. No external datasets are required; substitute your own H&E image pair as the input and target images.
