Linear Regression Library with CPU / GPU Support
A high - performance C library for training and evaluating linear regression models on both CPU and GPU(CUDA).The library provides a unified API for matrix operations, gradient computation, and model updates, with seamless switching between execution modes.It includes a robust error - handling system and utilities for loading CSV datasets.

Features
Dual Execution Modes : Run on CPU(single - threaded) or GPU(massively parallel) by simply changing an execution_mode parameter.

Comprehensive Matrix Operations : Creation, copy, addition, subtraction, multiplication, transpose, element - wise operations, reduction(sum), and scalar operations.

Linear Regression Model :

Predict

MSE loss computation

Gradient computation(vectorized)

Weight update(gradient descent)

Training loop with periodic loss printing

Data Loading : CSV parser with batch iteration and min‑max scaling per feature / output.

Advanced Error Handling : Uniform error codes, detailed context capture, and helper macros(ERROR_CHECK, CHECK_CUDA, LR_TRY).

Extensive Testing : Unit tests for every operation and performance comparisons between CPU and GPU.

Portable Design : Only requires a C compiler and CUDA 12.6 + on Windows.

Requirements
Windows(tested on Windows 10 / 11)

CUDA 12.6 or higher(including compatible NVIDIA driver)

Microsoft Visual Studio(or any C compiler that supports C11 and CUDA integration)

Recommended: Visual Studio 2022 with “Desktop development with C++” workload

Git(optional, for cloning)