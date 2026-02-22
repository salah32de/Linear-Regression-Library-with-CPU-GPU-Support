#include "matrix.h"
#include "Header.h"
#include "error.h"

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include <string.h>
#include <assert.h>
#include <time.h>   // for clock()

// ----------------------------------------------------------------------------
// CPU timing using clock() from <time.h>
// ----------------------------------------------------------------------------
// Returns CPU time in milliseconds consumed by the process.
double get_time_ms() {
    return (double)clock() * 1000.0 / CLOCKS_PER_SEC;
}

// ----------------------------------------------------------------------------
// CUDA event based timing (for GPU kernels only)
// ----------------------------------------------------------------------------
void gpu_time_start(cudaEvent_t* start, cudaEvent_t* stop) {
    cudaEventCreate(start);
    cudaEventCreate(stop);
    cudaEventRecord(*start, 0);
}

double gpu_time_stop(cudaEvent_t start, cudaEvent_t stop) {
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms;
}

// ----------------------------------------------------------------------------
// Compute maximum absolute and relative error between two matrices
// ----------------------------------------------------------------------------
int compute_matrix_error(Matrix* a, Matrix* b, float* max_abs_err, float* max_rel_err) {
    if (a->row != b->row || a->col != b->col) return -1;
    *max_abs_err = 0.0f;
    *max_rel_err = 0.0f;
    for (u32 i = 0; i < a->row * a->col; i++) {
        float diff = fabsf(a->data[i] - b->data[i]);
        if (diff > *max_abs_err) *max_abs_err = diff;
        float denom = fmaxf(fabsf(a->data[i]), fabsf(b->data[i]));
        if (denom > 1e-6f) {
            float rel = diff / denom;
            if (rel > *max_rel_err) *max_rel_err = rel;
        }
    }
    return 0;
}

// ----------------------------------------------------------------------------
// Large scale performance test (CPU time from clock(), GPU time from CUDA events)
// ----------------------------------------------------------------------------
// This function tests matrix operations on large data, measures execution time
// on both CPU and GPU, and compares the results for correctness.
// Parameters:
//   rowsA, colsA : dimensions of matrix A
//   rowsB, colsB : dimensions of matrix B (for multiplication, colsA must equal rowsB)
//   repeat       : number of repetitions to get stable timings
void test_large_matrix_operations(u32 rowsA, u32 colsA, u32 rowsB, u32 colsB, u32 repeat) {
    printf("\n========== LARGE SCALE PERFORMANCE TEST ==========\n");
    printf("Matrix A: %u x %u\n", rowsA, colsA);
    printf("Matrix B: %u x %u\n", rowsB, colsB);
    printf("Repetitions: %u\n\n", repeat);

    lr_error_t err;
    double cpu_start, cpu_end, cpu_time;
    cudaEvent_t gpu_start, gpu_end;
    double gpu_time;

    // ------------------------------------------------------------------------
    // Create CPU matrices
    // ------------------------------------------------------------------------
    Matrix* A_cpu = NULL, * B_cpu = NULL, * C_cpu = NULL;   // C = A * B
    err = matrix_create(rowsA, colsA, EXECUTION_CPU, &A_cpu);
    assert(err == LR_SUCCESS);
    err = matrix_create(rowsB, colsB, EXECUTION_CPU, &B_cpu);
    assert(err == LR_SUCCESS);
    err = matrix_create(rowsA, colsB, EXECUTION_CPU, &C_cpu);
    assert(err == LR_SUCCESS);

    // Fill with random data (fixed seed for reproducibility)
    srand(12345);
    err = matrix_fill_randomize(A_cpu, EXECUTION_CPU);
    assert(err == LR_SUCCESS);
    err = matrix_fill_randomize(B_cpu, EXECUTION_CPU);
    assert(err == LR_SUCCESS);

    // ------------------------------------------------------------------------
    // Try to create GPU matrices (skip GPU tests if CUDA unavailable)
    // ------------------------------------------------------------------------
    Matrix* A_gpu = NULL, * B_gpu = NULL, * C_gpu = NULL;
    int gpu_available = 1;   // assume available, will be set to 0 if any creation fails

    err = copy_matrix_to_gpu(A_cpu, &A_gpu);
    if (err != LR_SUCCESS || A_gpu == NULL) {
        printf("Warning: Failed to copy A to GPU. Skipping GPU tests.\n");
        gpu_available = 0;
    }
    if (gpu_available) {
        err = copy_matrix_to_gpu(B_cpu, &B_gpu);
        if (err != LR_SUCCESS || B_gpu == NULL) {
            printf("Warning: Failed to copy B to GPU. Skipping GPU tests.\n");
            gpu_available = 0;
        }
    }
    if (gpu_available) {
        err = matrix_create(rowsA, colsB, EXECUTION_GPU, &C_gpu);
        if (err != LR_SUCCESS || C_gpu == NULL) {
            printf("Warning: Failed to create C on GPU. Skipping GPU tests.\n");
            gpu_available = 0;
        }
    }

    // ------------------------------------------------------------------------
    // 1. Test matrix multiplication (most compute intensive)
    // ------------------------------------------------------------------------
    printf("--- Matrix Multiplication (%u x %u) * (%u x %u) ---\n", rowsA, colsA, rowsB, colsB);

    // CPU timing using clock()
    cpu_start = get_time_ms();
    for (u32 r = 0; r < repeat; r++) {
        err = matrix_mult(A_cpu, B_cpu, C_cpu, EXECUTION_CPU);
        assert(err == LR_SUCCESS);
    }
    cpu_end = get_time_ms();
    cpu_time = (cpu_end - cpu_start) / repeat;
    printf("CPU time  : %.3f ms\n", cpu_time);

    if (gpu_available) {
        // GPU timing (kernel only) using CUDA events
        gpu_time_start(&gpu_start, &gpu_end);
        for (u32 r = 0; r < repeat; r++) {
            err = matrix_mult(A_gpu, B_gpu, C_gpu, EXECUTION_GPU);
            assert(err == LR_SUCCESS);
        }
        gpu_time = gpu_time_stop(gpu_start, gpu_end) / repeat;

        // Transfer result back for comparison
        Matrix* C_gpu_cpu = NULL;
        err = copy_matrix_to_cpu(C_gpu, &C_gpu_cpu);
        assert(err == LR_SUCCESS && C_gpu_cpu != NULL);

        float max_abs_err, max_rel_err;
        compute_matrix_error(C_cpu, C_gpu_cpu, &max_abs_err, &max_rel_err);

        printf("GPU time  : %.3f ms\n", gpu_time);
        printf("Speedup   : %.2fx\n", cpu_time / gpu_time);
        printf("Max abs err: %e\n", max_abs_err);
        printf("Max rel err: %e\n", max_rel_err);

        matrix_free(C_gpu_cpu, EXECUTION_CPU);
    }
    else {
        printf("GPU unavailable – skipping GPU multiplication\n");
    }
    printf("\n");

    // ------------------------------------------------------------------------
    // 2. Test matrix addition (elementwise)
    // ------------------------------------------------------------------------
    printf("--- Matrix Addition (%u x %u) ---\n", rowsA, colsA);

    Matrix* sum_cpu = NULL;
    err = matrix_create(rowsA, colsA, EXECUTION_CPU, &sum_cpu);
    assert(err == LR_SUCCESS);

    cpu_start = get_time_ms();
    for (u32 r = 0; r < repeat; r++) {
        err = matrix_add(A_cpu, A_cpu, sum_cpu, EXECUTION_CPU);
        assert(err == LR_SUCCESS);
    }
    cpu_end = get_time_ms();
    cpu_time = (cpu_end - cpu_start) / repeat;
    printf("CPU time  : %.3f ms\n", cpu_time);

    if (gpu_available) {
        Matrix* sum_gpu = NULL;
        err = matrix_create(rowsA, colsA, EXECUTION_GPU, &sum_gpu);
        assert(err == LR_SUCCESS && sum_gpu != NULL);

        gpu_time_start(&gpu_start, &gpu_end);
        for (u32 r = 0; r < repeat; r++) {
            err = matrix_add(A_gpu, A_gpu, sum_gpu, EXECUTION_GPU);
            assert(err == LR_SUCCESS);
        }
        gpu_time = gpu_time_stop(gpu_start, gpu_end) / repeat;

        Matrix* sum_gpu_cpu = NULL;
        err = copy_matrix_to_cpu(sum_gpu, &sum_gpu_cpu);
        assert(err == LR_SUCCESS && sum_gpu_cpu != NULL);

        float max_abs_err, max_rel_err;
        compute_matrix_error(sum_cpu, sum_gpu_cpu, &max_abs_err, &max_rel_err);

        printf("GPU time  : %.3f ms\n", gpu_time);
        printf("Speedup   : %.2fx\n", cpu_time / gpu_time);
        printf("Max abs err: %e\n", max_abs_err);
        printf("Max rel err: %e\n", max_rel_err);

        matrix_free(sum_gpu, EXECUTION_GPU);
        matrix_free(sum_gpu_cpu, EXECUTION_CPU);
    }
    else {
        printf("GPU unavailable – skipping GPU addition\n");
    }
    printf("\n");
    matrix_free(sum_cpu, EXECUTION_CPU);

    // ------------------------------------------------------------------------
    // 3. Test scalar multiplication
    // ------------------------------------------------------------------------
    printf("--- Scalar Multiplication (%u x %u) ---\n", rowsA, colsA);

    float scalar = 2.5f;
    Matrix* scale_cpu = NULL;
    err = matrix_create(rowsA, colsA, EXECUTION_CPU, &scale_cpu);
    assert(err == LR_SUCCESS);

    cpu_start = get_time_ms();
    for (u32 r = 0; r < repeat; r++) {
        err = matrix_mult_element(A_cpu, scalar, scale_cpu, EXECUTION_CPU);
        assert(err == LR_SUCCESS);
    }
    cpu_end = get_time_ms();
    cpu_time = (cpu_end - cpu_start) / repeat;
    printf("CPU time  : %.3f ms\n", cpu_time);

    if (gpu_available) {
        Matrix* scale_gpu = NULL;
        err = matrix_create(rowsA, colsA, EXECUTION_GPU, &scale_gpu);
        assert(err == LR_SUCCESS && scale_gpu != NULL);

        gpu_time_start(&gpu_start, &gpu_end);
        for (u32 r = 0; r < repeat; r++) {
            err = matrix_mult_element(A_gpu, scalar, scale_gpu, EXECUTION_GPU);
            assert(err == LR_SUCCESS);
        }
        gpu_time = gpu_time_stop(gpu_start, gpu_end) / repeat;

        Matrix* scale_gpu_cpu = NULL;
        err = copy_matrix_to_cpu(scale_gpu, &scale_gpu_cpu);
        assert(err == LR_SUCCESS && scale_gpu_cpu != NULL);

        float max_abs_err, max_rel_err;
        compute_matrix_error(scale_cpu, scale_gpu_cpu, &max_abs_err, &max_rel_err);

        printf("GPU time  : %.3f ms\n", gpu_time);
        printf("Speedup   : %.2fx\n", cpu_time / gpu_time);
        printf("Max abs err: %e\n", max_abs_err);
        printf("Max rel err: %e\n", max_rel_err);

        matrix_free(scale_gpu, EXECUTION_GPU);
        matrix_free(scale_gpu_cpu, EXECUTION_CPU);
    }
    else {
        printf("GPU unavailable – skipping GPU scalar multiplication\n");
    }
    printf("\n");
    matrix_free(scale_cpu, EXECUTION_CPU);

    // ------------------------------------------------------------------------
    // 4. Test transpose
    // ------------------------------------------------------------------------
    printf("--- Matrix Transpose (%u x %u) -> (%u x %u) ---\n", rowsA, colsA, colsA, rowsA);

    Matrix* trans_cpu = NULL;
    err = matrix_create(colsA, rowsA, EXECUTION_CPU, &trans_cpu);
    assert(err == LR_SUCCESS);

    cpu_start = get_time_ms();
    for (u32 r = 0; r < repeat; r++) {
        err = matrix_transpose(A_cpu, trans_cpu, EXECUTION_CPU);
        assert(err == LR_SUCCESS);
    }
    cpu_end = get_time_ms();
    cpu_time = (cpu_end - cpu_start) / repeat;
    printf("CPU time  : %.3f ms\n", cpu_time);

    if (gpu_available) {
        Matrix* trans_gpu = NULL;
        err = matrix_create(colsA, rowsA, EXECUTION_GPU, &trans_gpu);
        assert(err == LR_SUCCESS && trans_gpu != NULL);

        gpu_time_start(&gpu_start, &gpu_end);
        for (u32 r = 0; r < repeat; r++) {
            err = matrix_transpose(A_gpu, trans_gpu, EXECUTION_GPU);
            assert(err == LR_SUCCESS);
        }
        gpu_time = gpu_time_stop(gpu_start, gpu_end) / repeat;

        Matrix* trans_gpu_cpu = NULL;
        err = copy_matrix_to_cpu(trans_gpu, &trans_gpu_cpu);
        assert(err == LR_SUCCESS && trans_gpu_cpu != NULL);

        float max_abs_err, max_rel_err;
        compute_matrix_error(trans_cpu, trans_gpu_cpu, &max_abs_err, &max_rel_err);

        printf("GPU time  : %.3f ms\n", gpu_time);
        printf("Speedup   : %.2fx\n", cpu_time / gpu_time);
        printf("Max abs err: %e\n", max_abs_err);
        printf("Max rel err: %e\n", max_rel_err);

        matrix_free(trans_gpu, EXECUTION_GPU);
        matrix_free(trans_gpu_cpu, EXECUTION_CPU);
    }
    else {
        printf("GPU unavailable – skipping GPU transpose\n");
    }
    printf("\n");
    matrix_free(trans_cpu, EXECUTION_CPU);

    // ------------------------------------------------------------------------
    // 5. Test sum of elements (reduction)
    // ------------------------------------------------------------------------
    printf("--- Sum of Elements (%u x %u) ---\n", rowsA, colsA);

    float sum_cpu_val = 0.0f, sum_gpu_val = 0.0f;

    cpu_start = get_time_ms();
    for (u32 r = 0; r < repeat; r++) {
        err = matrix_sum_element(A_cpu, &sum_cpu_val, EXECUTION_CPU);
        assert(err == LR_SUCCESS);
    }
    cpu_end = get_time_ms();
    cpu_time = (cpu_end - cpu_start) / repeat;
    printf("CPU time  : %.3f ms\n", cpu_time);

    if (gpu_available) {
        gpu_time_start(&gpu_start, &gpu_end);
        for (u32 r = 0; r < repeat; r++) {
            err = matrix_sum_element(A_gpu, &sum_gpu_val, EXECUTION_GPU);
            assert(err == LR_SUCCESS);
        }
        gpu_time = gpu_time_stop(gpu_start, gpu_end) / repeat;

        float diff = fabsf(sum_cpu_val - sum_gpu_val);
        float rel = (fabsf(sum_cpu_val) > 1e-6) ? diff / fabsf(sum_cpu_val) : diff;

        printf("GPU time  : %.3f ms\n", gpu_time);
        printf("Speedup   : %.2fx\n", cpu_time / gpu_time);
        printf("Sum diff  : %e (rel: %e)\n", diff, rel);
    }
    else {
        printf("GPU unavailable – skipping GPU sum\n");
    }
    printf("\n");

    // ------------------------------------------------------------------------
    // Cleanup
    // ------------------------------------------------------------------------
    matrix_free(A_cpu, EXECUTION_CPU);
    matrix_free(B_cpu, EXECUTION_CPU);
    matrix_free(C_cpu, EXECUTION_CPU);
    if (gpu_available) {
        matrix_free(A_gpu, EXECUTION_GPU);
        matrix_free(B_gpu, EXECUTION_GPU);
        matrix_free(C_gpu, EXECUTION_GPU);
    }

    printf("Large scale test completed.\n");
}



// general test for matrix cpu and gpu file 

int matrices_are_equal(Matrix* a, Matrix* b, float tolerance) {
    if (a->row != b->row || a->col != b->col)
        return 0;
    for (u32 i = 0; i < a->row * a->col; i++) {
        if (fabsf(a->data[i] - b->data[i]) > tolerance)
            return 0;
    }
    return 1;
}

void print_matrix(Matrix* mat, const char* name) {
    printf("%s (%u x %u):\n", name, mat->row, mat->col);
    for (u32 i = 0; i < mat->row; i++) {
        for (u32 j = 0; j < mat->col; j++) {
            printf("%8.2f ", mat->data[i * mat->col + j]);
        }
        printf("\n");
    }
}

void test_matrix_operations(execution_mode mode) {
    printf("\n========== Testing in %s mode ==========\n",
        mode == EXECUTION_CPU ? "CPU" : "GPU");

    lr_error_t err;
    Matrix* A = NULL, * B = NULL, * C = NULL;
    Matrix* A_cpu = NULL, * B_cpu = NULL;

    err = matrix_create(2, 3, EXECUTION_CPU, &A_cpu);
    assert(err == LR_SUCCESS);
    err = matrix_create(3, 2, EXECUTION_CPU, &B_cpu);
    assert(err == LR_SUCCESS);
    err = matrix_create(2, 2, EXECUTION_CPU, &C);
    assert(err == LR_SUCCESS);

    float data_A[6] = { 1, 2, 3, 4, 5, 6 };
    memcpy(A_cpu->data, data_A, 6 * sizeof(float));
    srand(123);
    err = matrix_fill_randomize(B_cpu, EXECUTION_CPU);
    assert(err == LR_SUCCESS);

    printf("A_cpu:\n");
    print_matrix(A_cpu, "A_cpu");
    printf("B_cpu:\n");
    print_matrix(B_cpu, "B_cpu");

    Matrix* A_dev = NULL, * B_dev = NULL, * C_dev = NULL;
    if (mode == EXECUTION_GPU) {
        err = copy_matrix_to_gpu(A_cpu, &A_dev);
        assert(err == LR_SUCCESS);
        err = copy_matrix_to_gpu(B_cpu, &B_dev);
        assert(err == LR_SUCCESS);
        err = matrix_create(2, 2, EXECUTION_GPU, &C_dev);
        assert(err == LR_SUCCESS);
    }

    Matrix* result_cpu = NULL;

    Matrix* A_add = NULL;
    err = matrix_copy(A_cpu, EXECUTION_CPU, &A_add);
    assert(err == LR_SUCCESS);
    Matrix* sum_cpu = NULL;
    err = matrix_create(A_cpu->row, A_cpu->col, EXECUTION_CPU, &sum_cpu);
    assert(err == LR_SUCCESS);
    err = matrix_add(A_cpu, A_cpu, sum_cpu, EXECUTION_CPU);
    assert(err == LR_SUCCESS);

    for (u32 i = 0; i < A_cpu->row * A_cpu->col; i++) {
        assert(fabsf(sum_cpu->data[i] - 2 * A_cpu->data[i]) < 1e-5);
    }

    if (mode == EXECUTION_GPU) {
        Matrix* sum_gpu = NULL;
        err = matrix_create(A_dev->row, A_dev->col, EXECUTION_GPU, &sum_gpu);
        assert(err == LR_SUCCESS);
        err = matrix_add(A_dev, A_dev, sum_gpu, EXECUTION_GPU);
        assert(err == LR_SUCCESS);

        Matrix* sum_gpu_cpu = NULL;
        err = copy_matrix_to_cpu(sum_gpu, &sum_gpu_cpu);
        assert(err == LR_SUCCESS);

        assert(matrices_are_equal(sum_cpu, sum_gpu_cpu, 1e-5));

        matrix_free(sum_gpu, EXECUTION_GPU);
        matrix_free(sum_gpu_cpu, EXECUTION_CPU);
    }

    Matrix* mult_cpu = NULL;
    err = matrix_create(2, 2, EXECUTION_CPU, &mult_cpu);
    assert(err == LR_SUCCESS);
    err = matrix_mult(A_cpu, B_cpu, mult_cpu, EXECUTION_CPU);
    assert(err == LR_SUCCESS);

    float expected_mult[4] = { 0 };
    for (u32 i = 0; i < 2; i++) {
        for (u32 j = 0; j < 2; j++) {
            expected_mult[i * 2 + j] = 0;
            for (u32 k = 0; k < 3; k++) {
                expected_mult[i * 2 + j] += A_cpu->data[i * 3 + k] * B_cpu->data[k * 2 + j];
            }
        }
    }
    for (u32 i = 0; i < 4; i++) {
        assert(fabsf(mult_cpu->data[i] - expected_mult[i]) < 1e-5);
    }

    if (mode == EXECUTION_GPU) {
        Matrix* mult_gpu = NULL;
        err = matrix_create(2, 2, EXECUTION_GPU, &mult_gpu);
        assert(err == LR_SUCCESS);
        err = matrix_mult(A_dev, B_dev, mult_gpu, EXECUTION_GPU);
        assert(err == LR_SUCCESS);

        Matrix* mult_gpu_cpu = NULL;
        err = copy_matrix_to_cpu(mult_gpu, &mult_gpu_cpu);
        assert(err == LR_SUCCESS);

        assert(matrices_are_equal(mult_cpu, mult_gpu_cpu, 1e-5));

        matrix_free(mult_gpu, EXECUTION_GPU);
        matrix_free(mult_gpu_cpu, EXECUTION_CPU);
    }

    Matrix* minus_cpu = NULL;
    err = matrix_copy(A_cpu, EXECUTION_CPU, &minus_cpu);
    assert(err == LR_SUCCESS);
    err = matrix_minus(A_cpu, A_cpu, minus_cpu, EXECUTION_CPU);
    assert(err == LR_SUCCESS);
    for (u32 i = 0; i < A_cpu->row * A_cpu->col; i++) {
        assert(fabsf(minus_cpu->data[i]) < 1e-5);
    }

    if (mode == EXECUTION_GPU) {
        Matrix* minus_gpu = NULL;
        err = matrix_copy(A_dev, EXECUTION_GPU, &minus_gpu);
        assert(err == LR_SUCCESS);
        err = matrix_minus(A_dev, A_dev, minus_gpu, EXECUTION_GPU);
        assert(err == LR_SUCCESS);

        Matrix* minus_gpu_cpu = NULL;
        err = copy_matrix_to_cpu(minus_gpu, &minus_gpu_cpu);
        assert(err == LR_SUCCESS);

        for (u32 i = 0; i < A_cpu->row * A_cpu->col; i++) {
            assert(fabsf(minus_gpu_cpu->data[i]) < 1e-5);
        }

        matrix_free(minus_gpu, EXECUTION_GPU);
        matrix_free(minus_gpu_cpu, EXECUTION_CPU);
    }

    float scalar = 2.5f;
    Matrix* scale_cpu = NULL;
    err = matrix_create(A_cpu->row, A_cpu->col, EXECUTION_CPU, &scale_cpu);
    assert(err == LR_SUCCESS);
    err = matrix_mult_element(A_cpu, scalar, scale_cpu, EXECUTION_CPU);
    assert(err == LR_SUCCESS);

    for (u32 i = 0; i < A_cpu->row * A_cpu->col; i++) {
        assert(fabsf(scale_cpu->data[i] - scalar * A_cpu->data[i]) < 1e-5);
    }

    if (mode == EXECUTION_GPU) {
        Matrix* scale_gpu = NULL;
        err = matrix_create(A_dev->row, A_dev->col, EXECUTION_GPU, &scale_gpu);
        assert(err == LR_SUCCESS);
        err = matrix_mult_element(A_dev, scalar, scale_gpu, EXECUTION_GPU);
        assert(err == LR_SUCCESS);

        Matrix* scale_gpu_cpu = NULL;
        err = copy_matrix_to_cpu(scale_gpu, &scale_gpu_cpu);
        assert(err == LR_SUCCESS);

        assert(matrices_are_equal(scale_cpu, scale_gpu_cpu, 1e-5));

        matrix_free(scale_gpu, EXECUTION_GPU);
        matrix_free(scale_gpu_cpu, EXECUTION_CPU);
    }

    float add_val = 3.0f;
    Matrix* add_el_cpu = NULL;
    err = matrix_copy(A_cpu, EXECUTION_CPU, &add_el_cpu);
    assert(err == LR_SUCCESS);
    err = matrix_add_element_forMatrix(add_el_cpu, add_val, EXECUTION_CPU);
    assert(err == LR_SUCCESS);

    for (u32 i = 0; i < A_cpu->row * A_cpu->col; i++) {
        assert(fabsf(add_el_cpu->data[i] - (A_cpu->data[i] + add_val)) < 1e-5);
    }

    if (mode == EXECUTION_GPU) {
        Matrix* add_el_gpu = NULL;
        err = matrix_copy(A_dev, EXECUTION_GPU, &add_el_gpu);
        assert(err == LR_SUCCESS);
        err = matrix_add_element_forMatrix(add_el_gpu, add_val, EXECUTION_GPU);
        assert(err == LR_SUCCESS);

        Matrix* add_el_gpu_cpu = NULL;
        err = copy_matrix_to_cpu(add_el_gpu, &add_el_gpu_cpu);
        assert(err == LR_SUCCESS);

        for (u32 i = 0; i < A_cpu->row * A_cpu->col; i++) {
            assert(fabsf(add_el_gpu_cpu->data[i] - (A_cpu->data[i] + add_val)) < 1e-5);
        }

        matrix_free(add_el_gpu, EXECUTION_GPU);
        matrix_free(add_el_gpu_cpu, EXECUTION_CPU);
    }

    Matrix* trans_cpu = NULL;
    err = matrix_create(A_cpu->col, A_cpu->row, EXECUTION_CPU, &trans_cpu); // 3x2
    assert(err == LR_SUCCESS);
    err = matrix_transpose(A_cpu, trans_cpu, EXECUTION_CPU);
    assert(err == LR_SUCCESS);

    for (u32 i = 0; i < A_cpu->row; i++) {
        for (u32 j = 0; j < A_cpu->col; j++) {
            assert(fabsf(trans_cpu->data[j * A_cpu->row + i] - A_cpu->data[i * A_cpu->col + j]) < 1e-5);
        }
    }

    if (mode == EXECUTION_GPU) {
        Matrix* trans_gpu = NULL;
        err = matrix_create(A_dev->col, A_dev->row, EXECUTION_GPU, &trans_gpu);
        assert(err == LR_SUCCESS);
        err = matrix_transpose(A_dev, trans_gpu, EXECUTION_GPU);
        assert(err == LR_SUCCESS);

        Matrix* trans_gpu_cpu = NULL;
        err = copy_matrix_to_cpu(trans_gpu, &trans_gpu_cpu);
        assert(err == LR_SUCCESS);

        assert(matrices_are_equal(trans_cpu, trans_gpu_cpu, 1e-5));

        matrix_free(trans_gpu, EXECUTION_GPU);
        matrix_free(trans_gpu_cpu, EXECUTION_CPU);
    }

    float sum_cpu_val;
    err = matrix_sum_element(A_cpu, &sum_cpu_val, EXECUTION_CPU);
    assert(err == LR_SUCCESS);
    float expected_sum = 0;
    for (u32 i = 0; i < A_cpu->row * A_cpu->col; i++) expected_sum += A_cpu->data[i];
    assert(fabsf(sum_cpu_val - expected_sum) < 1e-5);

    if (mode == EXECUTION_GPU) {
        float sum_gpu_val;
        err = matrix_sum_element(A_dev, &sum_gpu_val, EXECUTION_GPU);
        assert(err == LR_SUCCESS);
        assert(fabsf(sum_gpu_val - expected_sum) < 1e-5);
    }

    float val;
    err = matrix_get_value(A_cpu, 1, 2, &val, EXECUTION_CPU);
    assert(err == LR_SUCCESS);
    assert(fabsf(val - A_cpu->data[1 * A_cpu->col + 2]) < 1e-5);

    if (mode == EXECUTION_GPU) {
        float val_gpu;
        err = matrix_get_value(A_dev, 1, 2, &val_gpu, EXECUTION_GPU);
        assert(err == LR_SUCCESS);
        assert(fabsf(val_gpu - A_cpu->data[1 * A_cpu->col + 2]) < 1e-5);
    }

    Matrix* copy_cpu = NULL;
    err = matrix_copy(A_cpu, EXECUTION_CPU, &copy_cpu);
    assert(err == LR_SUCCESS);
    assert(matrices_are_equal(A_cpu, copy_cpu, 1e-5));
    matrix_free(copy_cpu, EXECUTION_CPU);

    if (mode == EXECUTION_GPU) {
        Matrix* copy_gpu = NULL;
        err = matrix_copy(A_dev, EXECUTION_GPU, &copy_gpu);
        assert(err == LR_SUCCESS);
        Matrix* copy_gpu_cpu = NULL;
        err = copy_matrix_to_cpu(copy_gpu, &copy_gpu_cpu);
        assert(err == LR_SUCCESS);
        assert(matrices_are_equal(A_cpu, copy_gpu_cpu, 1e-5));
        matrix_free(copy_gpu, EXECUTION_GPU);
        matrix_free(copy_gpu_cpu, EXECUTION_CPU);
    }

    Matrix* dst_cpu = NULL;
    err = matrix_create(A_cpu->row, A_cpu->col, EXECUTION_CPU, &dst_cpu);
    assert(err == LR_SUCCESS);
    err = matrix_copy_matrix(A_cpu, dst_cpu, EXECUTION_CPU);
    assert(err == LR_SUCCESS);
    assert(matrices_are_equal(A_cpu, dst_cpu, 1e-5));
    matrix_free(dst_cpu, EXECUTION_CPU);

    if (mode == EXECUTION_GPU) {
        Matrix* dst_gpu = NULL;
        err = matrix_create(A_dev->row, A_dev->col, EXECUTION_GPU, &dst_gpu);
        assert(err == LR_SUCCESS);
        err = matrix_copy_matrix(A_dev, dst_gpu, EXECUTION_GPU);
        assert(err == LR_SUCCESS);
        Matrix* dst_gpu_cpu = NULL;
        err = copy_matrix_to_cpu(dst_gpu, &dst_gpu_cpu);
        assert(err == LR_SUCCESS);
        assert(matrices_are_equal(A_cpu, dst_gpu_cpu, 1e-5));
        matrix_free(dst_gpu, EXECUTION_GPU);
        matrix_free(dst_gpu_cpu, EXECUTION_CPU);
    }

    matrix_free(A_cpu, EXECUTION_CPU);
    matrix_free(B_cpu, EXECUTION_CPU);
    matrix_free(C, EXECUTION_CPU);
    matrix_free(A_add, EXECUTION_CPU);
    matrix_free(sum_cpu, EXECUTION_CPU);
    matrix_free(mult_cpu, EXECUTION_CPU);
    matrix_free(minus_cpu, EXECUTION_CPU);
    matrix_free(scale_cpu, EXECUTION_CPU);
    matrix_free(add_el_cpu, EXECUTION_CPU);
    matrix_free(trans_cpu, EXECUTION_CPU);

    if (mode == EXECUTION_GPU) {
        matrix_free(A_dev, EXECUTION_GPU);
        matrix_free(B_dev, EXECUTION_GPU);
        matrix_free(C_dev, EXECUTION_GPU);
    }

    printf("All tests passed in %s mode!\n", mode == EXECUTION_CPU ? "CPU" : "GPU");
}


void test_matrix() {
    printf("test matrix cpu\n");
    test_matrix_operations(EXECUTION_CPU);
    printf("\n\n\n\n");
    printf("test matrix gpu\n");
    test_matrix_operations(EXECUTION_GPU);

    // Run large scale performance test with appropriate sizes
    // Example: 1024 x 1024 matrices, repeat 10 times for stable measurement
    test_large_matrix_operations(1048, 1048, 1048, 1048, 10);
}