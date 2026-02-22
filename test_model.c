#include <stdio.h>
#include <time.h>
#include <math.h>

#include "Header.h"
#include "LR.h"


void test_cpu_vs_gpu()
{
    const u32 samples = 300000; 
    const u32 features = 32;
    const u32 iterations = 500;
    const f32 learning_rate = 0.001f;

    lr_error_t err = LR_SUCCESS;

    Matrix* X_cpu = NULL, * Y_cpu = NULL;
    Matrix* X_gpu = NULL, * Y_gpu = NULL;

    RegressionModel* model_cpu = NULL;
    RegressionModel* model_gpu = NULL;

    printf("Creating dataset...\n");

     err = matrix_create(samples, features, EXECUTION_CPU, &X_cpu);
    if (err != LR_SUCCESS) return;

    err = matrix_create(samples, 1, EXECUTION_CPU, &Y_cpu);
    if (err != LR_SUCCESS) goto cleanup;

     matrix_fill_randomize(X_cpu, EXECUTION_CPU);
    matrix_fill_randomize(Y_cpu, EXECUTION_CPU);

     err = copy_matrix_to_gpu(X_cpu, &X_gpu);
    if (err != LR_SUCCESS) goto cleanup;

    err = copy_matrix_to_gpu(Y_cpu, &Y_gpu);
    if (err != LR_SUCCESS) goto cleanup;

     err = lr_create(&model_cpu, features, EXECUTION_CPU);
    if (err != LR_SUCCESS) goto cleanup;

    err = lr_create(&model_gpu, features, EXECUTION_GPU);
    if (err != LR_SUCCESS) goto cleanup;

    printf("\n===== CPU Training =====\n");

    clock_t start_cpu = clock();
    err = lr_train(model_cpu, X_cpu, Y_cpu, iterations, learning_rate, EXECUTION_CPU);
    clock_t end_cpu = clock();

    double cpu_time = (double)(end_cpu - start_cpu) / CLOCKS_PER_SEC;
    printf("CPU Time: %.4f sec\n", cpu_time);

    printf("\n===== GPU Training =====\n");

    clock_t start_gpu = clock();
    err = lr_train(model_gpu, X_gpu, Y_gpu, iterations, learning_rate, EXECUTION_GPU);

    cudaDeviceSynchronize();  

    clock_t end_gpu = clock();

    double gpu_time = (double)(end_gpu - start_gpu) / CLOCKS_PER_SEC;
    printf("GPU Time: %.4f sec\n", gpu_time);

    printf("\n===== Compute Final Loss =====\n");

    Matrix* pred_cpu = NULL;
    Matrix* pred_gpu = NULL;

    f32 loss_cpu = 0.0f;
    f32 loss_gpu = 0.0f;

    matrix_create(samples, 1, EXECUTION_CPU, &pred_cpu);
    lr_predict(model_cpu, X_cpu, pred_cpu, EXECUTION_CPU);
    lr_mse_loss(Y_cpu, pred_cpu, &loss_cpu, EXECUTION_CPU);

    matrix_create(samples, 1, EXECUTION_GPU, &pred_gpu);
    lr_predict(model_gpu, X_gpu, pred_gpu, EXECUTION_GPU);
    lr_mse_loss(Y_gpu, pred_gpu, &loss_gpu, EXECUTION_GPU);

    printf("CPU Loss: %.8f\n", loss_cpu);
    printf("GPU Loss: %.8f\n", loss_gpu);
    printf("Loss Difference: %.8f\n", fabs(loss_cpu - loss_gpu));

    printf("\n===== Speedup =====\n");
    printf("Speedup (CPU/GPU): %.2f x\n", cpu_time / gpu_time);

cleanup:


    if (model_cpu) lr_free(model_cpu, EXECUTION_CPU);
    if (model_gpu) lr_free(model_gpu, EXECUTION_GPU);

    if (X_cpu) matrix_free(X_cpu, EXECUTION_CPU);
    if (Y_cpu) matrix_free(Y_cpu, EXECUTION_CPU);
    if (X_gpu) matrix_free(X_gpu, EXECUTION_GPU);
    if (Y_gpu) matrix_free(Y_gpu, EXECUTION_GPU);

    printf("\nTest Finished.\n");
}




void test_lr_operations_cpu_vs_gpu()
{
    const u32 samples = 200000;
    const u32 features = 64;
    const f32 learning_rate = 0.001f;

    lr_error_t err = LR_SUCCESS;

    Matrix* X_cpu = NULL, * Y_cpu = NULL;
    Matrix* X_gpu = NULL, * Y_gpu = NULL;

    RegressionModel* model_cpu = NULL;
    RegressionModel* model_gpu = NULL;
    RegressionModel* grad_cpu = NULL;
    RegressionModel* grad_gpu = NULL;

    printf("===== Creating Dataset =====\n");

     matrix_create(samples, features, EXECUTION_CPU, &X_cpu);
    matrix_create(samples, 1, EXECUTION_CPU, &Y_cpu);

    matrix_fill_randomize(X_cpu, EXECUTION_CPU);
    matrix_fill_randomize(Y_cpu, EXECUTION_CPU);

     copy_matrix_to_gpu(X_cpu, &X_gpu);
    copy_matrix_to_gpu(Y_cpu, &Y_gpu);

     lr_create(&model_cpu, features, EXECUTION_CPU);
    matrix_fill_randomize(model_cpu->mat, EXECUTION_CPU);
    model_cpu->bias = 0.5f;

     copy_lr_from_cpu_to_gpu(model_cpu, &model_gpu);

     lr_create(&grad_cpu, features, EXECUTION_CPU);
    lr_create(&grad_gpu, features, EXECUTION_GPU);

    printf("\n===== Testing lr_predict =====\n");

    Matrix* pred_cpu = NULL, * pred_gpu = NULL;
    matrix_create(samples, 1, EXECUTION_CPU, &pred_cpu);
    matrix_create(samples, 1, EXECUTION_GPU, &pred_gpu);

    clock_t start = clock();
    lr_predict(model_cpu, X_cpu, pred_cpu, EXECUTION_CPU);
    clock_t end = clock();
    double cpu_time = (double)(end - start) / CLOCKS_PER_SEC;

    start = clock();
    lr_predict(model_gpu, X_gpu, pred_gpu, EXECUTION_GPU);
    cudaDeviceSynchronize();
    end = clock();
    double gpu_time = (double)(end - start) / CLOCKS_PER_SEC;

    printf("Predict CPU: %.4f sec\n", cpu_time);
    printf("Predict GPU: %.4f sec\n", gpu_time);

    Matrix* pred_gpu_cpu = NULL;
    copy_matrix_to_cpu(pred_gpu, &pred_gpu_cpu);

    Matrix* diff = NULL;
    matrix_create(samples, 1, EXECUTION_CPU, &diff);
    matrix_minus(pred_cpu, pred_gpu_cpu, diff, EXECUTION_CPU);

    f32 diff_sum = 0.0f;
    matrix_sum_element(diff, &diff_sum, EXECUTION_CPU);
    printf("Prediction total difference: %f\n", fabs(diff_sum));

    printf("\n===== Testing lr_mse_loss =====\n");

    f32 loss_cpu = 0.0f, loss_gpu = 0.0f;

    start = clock();
    lr_mse_loss(Y_cpu, pred_cpu, &loss_cpu, EXECUTION_CPU);
    end = clock();
    cpu_time = (double)(end - start) / CLOCKS_PER_SEC;

    start = clock();
    lr_mse_loss(Y_gpu, pred_gpu, &loss_gpu, EXECUTION_GPU);
    cudaDeviceSynchronize();
    end = clock();
    gpu_time = (double)(end - start) / CLOCKS_PER_SEC;

    printf("Loss CPU: %.8f (%.4f sec)\n", loss_cpu, cpu_time);
    printf("Loss GPU: %.8f (%.4f sec)\n", loss_gpu, gpu_time);
    printf("Loss difference: %.8f\n", fabs(loss_cpu - loss_gpu));

    printf("\n===== Testing lr_compute_gradient =====\n");

    start = clock();
    lr_compute_gradient(X_cpu, Y_cpu, model_cpu, grad_cpu, EXECUTION_CPU);
    end = clock();
    cpu_time = (double)(end - start) / CLOCKS_PER_SEC;

    start = clock();
    lr_compute_gradient(X_gpu, Y_gpu, model_gpu, grad_gpu, EXECUTION_GPU);
    cudaDeviceSynchronize();
    end = clock();
    gpu_time = (double)(end - start) / CLOCKS_PER_SEC;

    printf("Gradient CPU: %.4f sec\n", cpu_time);
    printf("Gradient GPU: %.4f sec\n", gpu_time);

    RegressionModel* grad_gpu_cpu = NULL;
    copy_lr_from_gpu_to_cpu(&grad_gpu_cpu, grad_gpu);

    matrix_minus(grad_cpu->mat, grad_gpu_cpu->mat, diff, EXECUTION_CPU);
    matrix_sum_element(diff, &diff_sum, EXECUTION_CPU);

    printf("Gradient total difference: %f\n", fabs(diff_sum));
    printf("Bias difference: %f\n", fabs(grad_cpu->bias - grad_gpu_cpu->bias));

    printf("\n===== Testing lr_update_weight =====\n");

    lr_update_weight(model_cpu, grad_cpu, learning_rate, EXECUTION_CPU);
    lr_update_weight(model_gpu, grad_gpu, learning_rate, EXECUTION_GPU);
    cudaDeviceSynchronize();

    RegressionModel* model_gpu_cpu = NULL;
    copy_lr_from_gpu_to_cpu(&model_gpu_cpu, model_gpu);

    matrix_minus(model_cpu->mat, model_gpu_cpu->mat, diff, EXECUTION_CPU);
    matrix_sum_element(diff, &diff_sum, EXECUTION_CPU);

    printf("Weight difference after update: %f\n", fabs(diff_sum));
    printf("Bias difference after update: %f\n",
        fabs(model_cpu->bias - model_gpu_cpu->bias));

    printf("\n===== Test Finished =====\n");

    matrix_free(diff, EXECUTION_CPU);
    matrix_free(pred_cpu, EXECUTION_CPU);
    matrix_free(pred_gpu, EXECUTION_GPU);
    matrix_free(pred_gpu_cpu, EXECUTION_CPU);

    lr_free(model_cpu, EXECUTION_CPU);
    lr_free(model_gpu, EXECUTION_GPU);
    lr_free(grad_cpu, EXECUTION_CPU);
    lr_free(grad_gpu, EXECUTION_GPU);
    lr_free(grad_gpu_cpu, EXECUTION_CPU);
    lr_free(model_gpu_cpu, EXECUTION_CPU);

    matrix_free(X_cpu, EXECUTION_CPU);
    matrix_free(Y_cpu, EXECUTION_CPU);
    matrix_free(X_gpu, EXECUTION_GPU);
    matrix_free(Y_gpu, EXECUTION_GPU);
}

void test_model_linear_regression() {

    printf("\n\nTest function \n\n");
    test_lr_operations_cpu_vs_gpu();
    printf("\n\nTest train model with large datatrain  \n\n");
    test_cpu_vs_gpu();


}