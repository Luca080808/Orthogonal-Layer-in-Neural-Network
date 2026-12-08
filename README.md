# Orthogonal-Layer-in-Neural-Network

This repository accompanies the paper [*Differentiable Polynomial Polar Layers: Convergence, loss gradients, and an invertibility safeguard*](https://www.academia.edu/183153871/Differentiable_Polynomial_Polar_Layers_Convergence_loss_gradients_and_an_invertibility_safeguard).

The PyTorch notebook compares two implementations of an orthogonal layer in a Fashion-MNIST classifier. One computes the polar factor of a trainable matrix using singular value decomposition (SVD). The other approximates it with a quintic Newton–Schulz iteration. The notebook checks the loss gradients and profiles the forward and backward passes.

## Mean training time

With either setting of the invertibility safeguard, the quintic iteration trained faster on the NVIDIA L4 GPU and SVD trained faster on the 12-thread CPU.

| Device | Invertibility safeguard | SVD (s) | Quintic Newton–Schulz (s) |
| --- | --- | ---: | ---: |
| NVIDIA L4 GPU | Off | 19.96 | 4.97 |
| NVIDIA L4 GPU | On | 22.81 | 5.30 |
| 12-thread CPU | Off | 47.66 | 69.24 |
| 12-thread CPU | On | 54.47 | 69.55 |

[Experiment notebook](Newton_Schulz_vs_SVD.ipynb)
