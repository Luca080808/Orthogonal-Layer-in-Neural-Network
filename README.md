# Orthogonal-Layer-in-Neural-Network

This repository accompanies Marin Matei-Luca’s paper [*Differentiable Polynomial Polar Layers: Convergence, loss gradients, and an invertibility safeguard* (Academia.edu)](https://www.academia.edu/183153871/Differentiable_Polynomial_Polar_Layers_Convergence_loss_gradients_and_an_invertibility_safeguard).

The PyTorch notebook compares two implementations of an orthogonal layer in a Fashion-MNIST classifier. One computes the polar factor of a trainable matrix using singular value decomposition (SVD). The other approximates it with a quintic Newton–Schulz iteration. The notebook checks the loss gradients and profiles the forward and backward passes.

With the invertibility safeguard disabled, mean training time on an NVIDIA L4 GPU was 19.96 seconds for SVD and 4.97 seconds for the quintic iteration. SVD was faster on the 12-thread CPU.

[Experiment notebook](Newton_Schulz_vs_SVD.ipynb) · [Recorded minibatch timings (JSON)](polar_profile_saved_timings.json)
