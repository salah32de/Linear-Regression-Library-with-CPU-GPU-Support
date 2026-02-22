#include<cuda_runtime.h>
#include<stdio.h>
#include <device_launch_parameters.h>
#include <stdlib.h> 
#include "error.h"
#include "Header.h"
#include "matrix_cuda.h"


#define WIDTH_THREAD 16

// ------------------- Kernel Declarations -------------------

__global__ void matrix_fill_kernel(f32* data, u32 row, u32 col, f32 v) {
    u32 i = blockIdx.y * blockDim.y + threadIdx.y;
    u32 j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < row && j < col) {
        data[i * col + j] = v;
    }
}

__global__ void matrix_copy_kernel(f32* src, f32* dst, u32 row, u32 col) {
    u32 i = blockIdx.y * blockDim.y + threadIdx.y;
    u32 j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < row && j < col) {
        dst[i * col + j] = src[i * col + j];
    }
}

__global__ void matrix_add_kernel(f32* a, f32* b, f32* re, u32 row, u32 col) {
    u32 i = blockIdx.y * blockDim.y + threadIdx.y;
    u32 j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < row && j < col) {
        re[i * col + j] = a[i * col + j] + b[i * col + j];
    }
}

__global__ void matrix_minus_kernel(f32* a, f32* b, f32* re, u32 row, u32 col) {
    u32 i = blockIdx.y * blockDim.y + threadIdx.y;
    u32 j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < row && j < col) {
        re[i * col + j] = a[i * col + j] - b[i * col + j];
    }
}

__global__ void matrix_mult_kernel(f32* a, u32 a_row, u32 a_col,
    f32* b, u32 b_row, u32 b_col,
    f32* re, u32 re_row, u32 re_col) {
    u32 i = blockIdx.y * blockDim.y + threadIdx.y;
    u32 j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < re_row && j < re_col) {
        f32 sum = 0.0f;
        for (u32 k = 0; k < a_col; ++k) {
            sum += a[i * a_col + k] * b[k * b_col + j];
        }
        re[i * re_col + j] = sum;
    }
}

__global__ void matrix_mult_element_kernel(f32* a, f32* re, u32 row, u32 col, f32 v) {
    u32 i = blockIdx.y * blockDim.y + threadIdx.y;
    u32 j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < row && j < col) {
        re[i * col + j] = a[i * col + j] * v;
    }
}

__global__ void matrix_transpose_kernel(f32* mat, u32 mat_row, u32 mat_col,
    f32* re, u32 re_row, u32 re_col) {
    u32 i = blockIdx.y * blockDim.y + threadIdx.y;
    u32 j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < mat_row && j < mat_col) {
        re[j * mat_row + i] = mat[i * mat_col + j];
    }
}

// Reduction kernel: each block sums its assigned region and atomically adds to a global block-sum array.
__global__ void matrix_sum_reduction_kernel(f32* mat, u32 row, u32 col,
    f32* block_sum, u32 blocks_x, u32 blocks_y) {
    u32 i = blockIdx.y * blockDim.y + threadIdx.y;
    u32 j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < row && j < col) {
        u32 block_idx = blockIdx.y * blocks_x + blockIdx.x;
        atomicAdd(&block_sum[block_idx], mat[i * col + j]);
    }
}

// Print kernel (debug only)
__global__ void matrix_print_kernel(f32* data, u32 row, u32 col) {
    if (threadIdx.x == 0 && threadIdx.y == 0 && blockIdx.x == 0 && blockIdx.y == 0) {
        printf("Matrix dimensions: %u x %u\n", row, col);
        for (u32 i = 0; i < row; ++i) {
            for (u32 j = 0; j < col; ++j) {
                printf("mat[%u][%u] = %.4f\n", i, j, data[i * col + j]);
            }
        }
    }
}

__global__ void add_scalar_kernel(f32* data, u32 row, u32 col, f32 v) {
    u32 i = blockIdx.y * blockDim.y + threadIdx.y;
    u32 j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < row && j < col) {
        data[i * col + j] += v;
    }
}

// ------------------- Host Functions -------------------

lr_error_t matrix_create_cuda(u32 row, u32 col, Matrix** out_mat) {
    if (row == 0 || col == 0) {
        ERROR_CHECK(1, LR_ERROR_INVALID_PARAMETER, "Row or column is zero");
    }
    if (!out_mat) {
        ERROR_CHECK(1, LR_ERROR_NULL_POINTER, "Output pointer is null");
    }

    Matrix* h_mat = (Matrix*)malloc(sizeof(Matrix));
    if (!h_mat) {
        ERROR_CHECK(1, LR_ERROR_MEMORY_ALLOCATION, "Failed to allocate host Matrix structure");
    }

    f32* d_data ;
    CHECK_CUDA(cudaMalloc(&d_data, row * col * sizeof(f32)));

    h_mat->row = row;
    h_mat->col = col;
    h_mat->data = d_data;

    *out_mat = h_mat;
    return LR_SUCCESS;
}

lr_error_t matrix_free_cuda(Matrix* mat) {
    if (!mat) return LR_SUCCESS;

    if (mat->data) {
        CHECK_CUDA(cudaFree(mat->data));
    }
    free(mat);
    return LR_SUCCESS;
}

lr_error_t copy_matrix_to_gpu_(Matrix* h_mat, Matrix** d_mat) {
    if (!h_mat || !d_mat) {
        ERROR_CHECK(1, LR_ERROR_NULL_POINTER, "Null pointer provided");
    }
    if (!h_mat->data) {
        ERROR_CHECK(1, LR_ERROR_NULL_POINTER, "Source matrix data is null");
    }

    size_t size = h_mat->row * h_mat->col * sizeof(f32);
    f32* d_data ;
    CHECK_CUDA(cudaMalloc(&d_data, size));
    CHECK_CUDA(cudaMemcpy(d_data, h_mat->data, size, cudaMemcpyHostToDevice));

    Matrix* result = (Matrix*)malloc(sizeof(Matrix));
    if (!result) {
        cudaFree(d_data);
        ERROR_CHECK(1, LR_ERROR_MEMORY_ALLOCATION, "Failed to allocate host Matrix structure");
    }

    result->row = h_mat->row;
    result->col = h_mat->col;
    result->data = d_data;

    *d_mat = result;
    return LR_SUCCESS;
}

lr_error_t copy_matrix_to_cpu_(Matrix* d_mat, Matrix** h_mat) {
    if (!d_mat || !h_mat) {
        ERROR_CHECK(1, LR_ERROR_NULL_POINTER, "Null pointer provided");
    }
    if (!d_mat->data) {
        ERROR_CHECK(1, LR_ERROR_NULL_POINTER, "Source matrix data is null");
    }

    size_t size = d_mat->row * d_mat->col * sizeof(f32);
    f32* h_data = (f32*)malloc(size);
    if (!h_data) {
        ERROR_CHECK(1, LR_ERROR_MEMORY_ALLOCATION, "Failed to allocate host data");
    }

    CHECK_CUDA(cudaMemcpy(h_data, d_mat->data, size, cudaMemcpyDeviceToHost));

    Matrix* result = (Matrix*)malloc(sizeof(Matrix));
    if (!result) {
        free(h_data);
        ERROR_CHECK(1, LR_ERROR_MEMORY_ALLOCATION, "Failed to allocate host Matrix structure");
    }

    result->row = d_mat->row;
    result->col = d_mat->col;
    result->data = h_data;

    *h_mat = result;
    return LR_SUCCESS;
}

lr_error_t matrix_fill_value_cuda(Matrix* mat, f32 v) {
    if (!mat || !mat->data) {
        ERROR_CHECK(1, LR_ERROR_NULL_POINTER, "Matrix or its data is null");
    }

    dim3 block(WIDTH_THREAD, WIDTH_THREAD);
    dim3 grid((mat->col + WIDTH_THREAD - 1) / WIDTH_THREAD,
        (mat->row + WIDTH_THREAD - 1) / WIDTH_THREAD);

    matrix_fill_kernel << <grid, block >> > (mat->data, mat->row, mat->col, v);

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    return LR_SUCCESS;
}

lr_error_t matrix_fill_randomize_cuda(Matrix* mat) {
    // Not implemented
    ERROR_CHECK(1, LR_ERROR_NOT_IMPLEMENTED, "matrix_fill_randomize_cuda not implemented");
    return LR_ERROR_UNKNOWN;
}

lr_error_t matrix_copy_cuda(Matrix* src, Matrix* dst) {
    if (!src || !dst || !src->data || !dst->data) {
        ERROR_CHECK(1, LR_ERROR_NULL_POINTER, "Null matrix or data pointer");
    }
    if (src->row != dst->row || src->col != dst->col) {
        ERROR_CHECK(1, LR_ERROR_MATRIX_DIMENSION_MISMATCH, "Source and destination dimensions differ");
    }

    dim3 block(WIDTH_THREAD, WIDTH_THREAD);
    dim3 grid((src->col + WIDTH_THREAD - 1) / WIDTH_THREAD,
        (src->row + WIDTH_THREAD - 1) / WIDTH_THREAD);

    matrix_copy_kernel << <grid, block >> > (src->data, dst->data, src->row, src->col);

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    return LR_SUCCESS;
}

lr_error_t matrix_mult_cuda(Matrix* a, Matrix* b, Matrix* re) {
    if (!a || !b || !re || !a->data || !b->data || !re->data) {
        ERROR_CHECK(1, LR_ERROR_NULL_POINTER, "Null matrix or data pointer");
    }
    if (a->col != b->row) {
        ERROR_CHECK(1, LR_ERROR_MATRIX_DIMENSION_MISMATCH, "a->col must equal b->row");
    }
    if (re->row != a->row || re->col != b->col) {
        ERROR_CHECK(1, LR_ERROR_MATRIX_DIMENSION_MISMATCH, "re dimensions must be a->row x b->col");
    }

    dim3 block(WIDTH_THREAD, WIDTH_THREAD);
    dim3 grid((re->col + WIDTH_THREAD - 1) / WIDTH_THREAD,
        (re->row + WIDTH_THREAD - 1) / WIDTH_THREAD);

    matrix_mult_kernel << <grid, block >> > (a->data, a->row, a->col,
        b->data, b->row, b->col,
        re->data, re->row, re->col);

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    return LR_SUCCESS;
}

lr_error_t matrix_add_cuda(Matrix* a, Matrix* b, Matrix* re) {
    if (!a || !b || !re || !a->data || !b->data || !re->data) {
        ERROR_CHECK(1, LR_ERROR_NULL_POINTER, "Null matrix or data pointer");
    }
    if (a->row != b->row || a->col != b->col ||
        a->row != re->row || a->col != re->col) {
        ERROR_CHECK(1, LR_ERROR_MATRIX_DIMENSION_MISMATCH, "All matrices must have same dimensions");
    }

    dim3 block(WIDTH_THREAD, WIDTH_THREAD);
    dim3 grid((a->col + WIDTH_THREAD - 1) / WIDTH_THREAD,
        (a->row + WIDTH_THREAD - 1) / WIDTH_THREAD);

    matrix_add_kernel << <grid, block >> > (a->data, b->data, re->data, a->row, a->col);

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    return LR_SUCCESS;
}

lr_error_t matrix_minus_cuda(Matrix* a, Matrix* b, Matrix* re) {
    if (!a || !b || !re || !a->data || !b->data || !re->data) {
        ERROR_CHECK(1, LR_ERROR_NULL_POINTER, "Null matrix or data pointer");
    }
    if (a->row != b->row || a->col != b->col ||
        a->row != re->row || a->col != re->col) {
        ERROR_CHECK(1, LR_ERROR_MATRIX_DIMENSION_MISMATCH, "All matrices must have same dimensions");
    }

    dim3 block(WIDTH_THREAD, WIDTH_THREAD);
    dim3 grid((a->col + WIDTH_THREAD - 1) / WIDTH_THREAD,
        (a->row + WIDTH_THREAD - 1) / WIDTH_THREAD);

    matrix_minus_kernel << <grid, block >> > (a->data, b->data, re->data, a->row, a->col);

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    return LR_SUCCESS;
}

lr_error_t matrix_mult_element_cuda(Matrix* a, Matrix* re, f32 v) {
    if (!a || !re || !a->data || !re->data) {
        ERROR_CHECK(1, LR_ERROR_NULL_POINTER, "Null matrix or data pointer");
    }
    if (a->row != re->row || a->col != re->col) {
        ERROR_CHECK(1, LR_ERROR_MATRIX_DIMENSION_MISMATCH, "a and re must have same dimensions");
    }

    dim3 block(WIDTH_THREAD, WIDTH_THREAD);
    dim3 grid((a->col + WIDTH_THREAD - 1) / WIDTH_THREAD,
        (a->row + WIDTH_THREAD - 1) / WIDTH_THREAD);

    matrix_mult_element_kernel << <grid, block >> > (a->data, re->data, a->row, a->col, v);

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    return LR_SUCCESS;
}

lr_error_t matrix_transpose_cuda(Matrix* mat, Matrix* re) {
    if (!mat || !re || !mat->data || !re->data) {
        ERROR_CHECK(1, LR_ERROR_NULL_POINTER, "Null matrix or data pointer");
    }
    if (re->row != mat->col || re->col != mat->row) {
        ERROR_CHECK(1, LR_ERROR_MATRIX_DIMENSION_MISMATCH, "re dimensions must be mat->col x mat->row");
    }

    dim3 block(WIDTH_THREAD, WIDTH_THREAD);
    dim3 grid((mat->col + WIDTH_THREAD - 1) / WIDTH_THREAD,
        (mat->row + WIDTH_THREAD - 1) / WIDTH_THREAD);

    matrix_transpose_kernel << <grid, block >> > (mat->data, mat->row, mat->col,
        re->data, re->row, re->col);

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    return LR_SUCCESS;
}

lr_error_t matrix_print_cuda(Matrix* mat) {
    if (!mat || !mat->data) {
        ERROR_CHECK(1, LR_ERROR_NULL_POINTER, "Matrix or its data is null");
    }

    matrix_print_kernel << <1, 1 >> > (mat->data, mat->row, mat->col);

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    return LR_SUCCESS;
}

lr_error_t matrix_sum_element_cuda(Matrix* mat, f32* sum) {
    if (!mat || !mat->data || !sum) {
        ERROR_CHECK(1, LR_ERROR_NULL_POINTER, "Null pointer");
    }

    u32 row = mat->row;
    u32 col = mat->col;
    f32* current_data = mat->data;
    b32 first_iteration = true;
    Matrix* temp_mat ; // will point to the matrix at each level (host structure with device data)

    while (row > 1 || col > 1) {
        dim3 block(WIDTH_THREAD, WIDTH_THREAD);
        dim3 grid((col + WIDTH_THREAD - 1) / WIDTH_THREAD,
            (row + WIDTH_THREAD - 1) / WIDTH_THREAD);

        u32 blocks_x = grid.x;
        u32 blocks_y = grid.y;

        // Create a new matrix to hold block sums (host structure with device data)
        Matrix* block_mat ;
        LR_TRY(matrix_create_cuda(blocks_y, blocks_x, &block_mat), "Failed to create block sum matrix");

        // Zero the device memory
        CHECK_CUDA(cudaMemset(block_mat->data, 0, blocks_y * blocks_x * sizeof(f32)));

        // Launch reduction kernel
        matrix_sum_reduction_kernel << <grid, block >> > (current_data, row, col,
            block_mat->data, blocks_x, blocks_y);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());

        if (!first_iteration) {
            // Free previous level matrix (except the original input)
            matrix_free_cuda(temp_mat);
        }

        // Prepare for next iteration
        temp_mat = block_mat;
        current_data = block_mat->data;
        row = blocks_y;
        col = blocks_x;
        first_iteration = false;
    }

    // Now we have a 1x1 matrix (or empty) – copy the single value
    if (temp_mat) {
        CHECK_CUDA(cudaMemcpy(sum, temp_mat->data, sizeof(f32), cudaMemcpyDeviceToHost));
        matrix_free_cuda(temp_mat);
    }
    else {
        // The original matrix was 1x1
        CHECK_CUDA(cudaMemcpy(sum, mat->data, sizeof(f32), cudaMemcpyDeviceToHost));
    }

    return LR_SUCCESS;
}

lr_error_t matrix_add_element_forMatrix_cuda(Matrix* mat, f32 v) {
    if (!mat || !mat->data) {
        ERROR_CHECK(1, LR_ERROR_NULL_POINTER, "Matrix or its data is null");
    }

    dim3 block(WIDTH_THREAD, WIDTH_THREAD);
    dim3 grid((mat->col + WIDTH_THREAD - 1) / WIDTH_THREAD,
        (mat->row + WIDTH_THREAD - 1) / WIDTH_THREAD);



    add_scalar_kernel << <grid, block >> > (mat->data, mat->row, mat->col, v);

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    return LR_SUCCESS;
}

lr_error_t matrix_get_value_cuda(Matrix* mat, u32 row, u32 col, f32* value) {
    if (!mat || !mat->data || !value) {
        ERROR_CHECK(1, LR_ERROR_NULL_POINTER, "Null pointer");
    }
    if (row >= mat->row || col >= mat->col) {
        ERROR_CHECK(1, LR_ERROR_INVALID_PARAMETER, "Index out of bounds");
    }

    size_t offset = (row * mat->col + col) * sizeof(f32);
    CHECK_CUDA(cudaMemcpy(value, (char*)mat->data + offset, sizeof(f32), cudaMemcpyDeviceToHost));
    return LR_SUCCESS;
}













//
//
//
//
//
//
//
//
//extern "C" Matrix* matrix_create_cuda(u32 row, u32 col) {
//	if (row == 0 || col == 0)return NULL;
//	Matrix h_mat;
//	h_mat.row = row;
//	h_mat.col = col;
//	f32* d_data;
//
//	cudaError err;
//	err = cudaMalloc(&d_data, row * col * sizeof(f32));
//	if (err != cudaSuccess) {
//		fprintf(stderr, "file: matrix_cuda.cu, funciton: matrix_create_cuda, erroro: failed in create matrix in VRAM");
//		return NULL;
//	}
//	h_mat.data = d_data;
//
//	Matrix* d_mat;
//
//	err = cudaMalloc(&d_mat, sizeof(Matrix));
//
//	if (err != cudaSuccess) {
//
//		fprintf(stderr, "file: matrix_cuda.cu, funciton: matrix_create_cuda, erroro: failed in create matrix in VRAM");
//		cudaFree(h_mat.data);
//
//		return NULL;
//	}
//	cudaMemcpy(d_mat, &h_mat, sizeof(Matrix), cudaMemcpyHostToDevice);
//
//	return d_mat;
//}
//
//
//b32 matrix_free_cuda(Matrix* d_mat) {
//	Matrix h_mat;
//	cudaMemcpy(&h_mat, d_mat, sizeof(Matrix), cudaMemcpyDeviceToHost);
//	cudaFree(h_mat.data);
//	cudaFree(d_mat);
//
//	return TRUE;
//}
//
//
//
//extern "C" Matrix* copy_matrix_to_gpu_(Matrix* h_mat) {
//
//	size_t size = h_mat->row * h_mat->col * sizeof(f32);
//
//	f32* d_data;
//	cudaMalloc(&d_data, size);
//
//	cudaMemcpy(d_data, h_mat->data, size, cudaMemcpyHostToDevice);
//	Matrix* d_mat_temp = (Matrix*)malloc(sizeof(Matrix));
//
//	d_mat_temp->data = d_data;
//	d_mat_temp->col = h_mat->col;
//	d_mat_temp->row = h_mat->row;
//
//	Matrix* d_mat;
//	cudaMalloc(&d_mat, sizeof(Matrix));
//
//	cudaMemcpy(d_mat, d_mat_temp, sizeof(Matrix), cudaMemcpyHostToDevice);
//
//	return d_mat;
//
//}
//
//
//extern "C" Matrix* copy_matrix_to_cpu_(Matrix* d_mat) {
//
//	Matrix* h_mat = (Matrix*)malloc(sizeof(Matrix));
//
//	if (!h_mat) return NULL;
//
//	cudaMemcpy(h_mat, d_mat, sizeof(Matrix), cudaMemcpyDeviceToHost);
//
//	size_t size = h_mat->col * h_mat->row * sizeof(f32);
//
//	f32* h_data = (f32*)calloc(h_mat->col * h_mat->row, sizeof(f32));
//
//	cudaMemcpy(h_data, h_mat->data, size, cudaMemcpyDeviceToHost);
//
//	h_mat->data = h_data;
//
//
//	return h_mat;
//}
//
//
//
//
//
//__global__ void matrix_fill_value_cuda_kernel(Matrix* d_mat, f32 v) {
//
//	u32 i = blockIdx.y * blockDim.y + threadIdx.y;
//	u32 j = blockIdx.x * blockDim.x + threadIdx.x;
//
//	if (i < d_mat->row && j < d_mat->col) {
//		d_mat->data[i * d_mat->col + j] = v;
//	}
//}
//
//
//extern "C" void matrix_fill_value_cuda(Matrix* d_mat, f32 v) {
//
//	Matrix h_mat;
//	cudaMemcpy(&h_mat, d_mat, sizeof(Matrix), cudaMemcpyDeviceToHost);
//
//
//	dim3 threadPerBlock(WIDTH_THREAD, WIDTH_THREAD);
//	dim3 blockPerGrid(
//		(h_mat.col + WIDTH_THREAD - 1) / WIDTH_THREAD,
//		(h_mat.row + WIDTH_THREAD - 1) / WIDTH_THREAD
//	);
//
//
//
//	matrix_fill_value_cuda_kernel << <blockPerGrid, threadPerBlock >> > (d_mat, v);
//
//
//	cudaError_t err = cudaGetLastError();
//	if (err != cudaSuccess) {
//		fprintf(stderr, "file: matrix_cuda.cu ,function: matrix_fill_value_cuda, error: %s \n", cudaGetErrorString(err));
//	}
//
//	err = cudaDeviceSynchronize();
//
//	if (err != cudaSuccess) {
//		fprintf(stderr, "file: matrix_cuda.cu ,function: matrix_fill_value_cuda, error: %s \n", cudaGetErrorString(err));
//	}
//
//
//}
//
//b32 matrix_fill_randomize_cuda(Matrix* d_mat) {
//	return FALSE;
//}
//
//__global__ void matrix_copy_cuda_kernel(Matrix* d_mat, Matrix* d_copy) {
//	u32 i = blockIdx.y * blockDim.y + threadIdx.y;
//	u32 j = blockIdx.x * blockDim.x + threadIdx.x;
//
//	if (i < d_mat->row && j < d_mat->col) {
//		d_copy->data[i * d_mat->col + j] = d_mat->data[i * d_mat->col + j];
//	}
//}
//
//
//
//
//
//
//extern "C" void matrix_copy_cuda(Matrix* d_mat, Matrix* d_copy, u32 row, u32 col) {
//	dim3 threadPerBlock(WIDTH_THREAD, WIDTH_THREAD);
//	dim3 blockPerGrid((col + WIDTH_THREAD - 1) / WIDTH_THREAD, (row + WIDTH_THREAD - 1) / WIDTH_THREAD);
//
//	matrix_copy_cuda_kernel << <blockPerGrid, threadPerBlock >> > (d_mat, d_copy);
//	cudaError_t err = cudaGetLastError();
//	if (err != cudaSuccess) {
//		fprintf(stderr, "file: matrix_cuda.cu ,function: matrix_copy_cuda, error: %s \n", cudaGetErrorString(err));
//	}
//
//	err = cudaDeviceSynchronize();
//
//	if (err != cudaSuccess) {
//		fprintf(stderr, "file: matrix_cuda.cu ,function: matrix_copy_cuda, error: %s \n", cudaGetErrorString(err));
//	}
//}
//
//
//
//
//__global__ void matrix_mult_cuda_kernel(Matrix* a, Matrix* b, Matrix* re) {
//
//	u32 i = blockIdx.y * blockDim.y + threadIdx.y;
//	u32 j = blockIdx.x * blockDim.x + threadIdx.x;
//
//	if (i < re->row && j < re->col) {
//
//		f32 sum = 0.0f;
//		for (u32 k = 0; k < a->col; k++) {
//
//			sum += a->data[i * a->col + k] * b->data[k * b->col + j];
//
//		}
//		re->data[i * re->col + j] = sum;
//	}
//
//}
//
//
//extern "C" void matrix_mult_cuda(Matrix* a, Matrix* b, Matrix* re, u32 row_re, u32 col_re) {
//	dim3 threadPerBlock(WIDTH_THREAD, WIDTH_THREAD);
//	dim3 blockPerGrid((WIDTH_THREAD + col_re - 1) / WIDTH_THREAD, (WIDTH_THREAD + row_re - 1) / WIDTH_THREAD);
//
//	matrix_mult_cuda_kernel << <blockPerGrid, threadPerBlock >> > (a, b, re);
//
//	cudaError_t err = cudaGetLastError();
//	if (err != cudaSuccess) {
//		fprintf(stderr, "file: matrix_cuda.cu ,function: matrix_mult_cuda, error: %s \n", cudaGetErrorString(err));
//	}
//	err = cudaDeviceSynchronize();
//	if (err != cudaSuccess) {
//		fprintf(stderr, "file: matrix_cuda.cu ,function: matrix_mult_cuda, error: %s \n", cudaGetErrorString(err));
//	}
//
//}
//
//
//
//
//
//__global__ void matrix_add_cuda_kernel(Matrix* a, Matrix* b, Matrix* re) {
//
//	u32 i = blockIdx.y * blockDim.y + threadIdx.y;
//	u32 j = blockIdx.x * blockDim.x + threadIdx.x;
//
//	if (i < re->row && j < re->col) {
//		re->data[i * re->col + j] = a->data[i * re->col + j] + b->data[i * re->col + j];
//	}
//}
//
//
//
//extern "C" void matrix_add_cuda(Matrix* a, Matrix* b, Matrix* re, u32 row, u32 col) {
//
//	dim3 threadPerBlock(WIDTH_THREAD, WIDTH_THREAD);
//	dim3 blockPerGrid((WIDTH_THREAD + col - 1) / WIDTH_THREAD, (WIDTH_THREAD + row - 1) / WIDTH_THREAD);
//
//	matrix_add_cuda_kernel << <blockPerGrid, threadPerBlock >> > (a, b, re);
//
//
//	cudaError_t err = cudaGetLastError();
//	if (err != cudaSuccess) {
//		fprintf(stderr, "file: matrix_cuda.cu ,function: matrix_add_cuda, error: %s \n", cudaGetErrorString(err));
//	}
//	err = cudaDeviceSynchronize();
//
//	if (err != cudaSuccess) {
//		fprintf(stderr, "file: matrix_cuda.cu ,function: matrix_add_cuda, error: %s \n", cudaGetErrorString(err));
//	}
//
//}
//
//
//
//
//
//__global__ void matrix_minus_cuda_kernel(Matrix* a, Matrix* b, Matrix* re) {
//
//	u32 i = blockIdx.y * blockDim.y + threadIdx.y;
//	u32 j = blockIdx.x * blockDim.x + threadIdx.x;
//
//	if (i < re->row && j < re->col) {
//		re->data[i * re->col + j] = a->data[i * re->col + j] - b->data[i * re->col + j];
//	}
//}
//
//
//extern "C" void matrix_minus_cuda(Matrix* a, Matrix* b, Matrix* re, u32 row, u32 col) {
//
//	dim3 threadPerBlock(WIDTH_THREAD, WIDTH_THREAD);
//	dim3 blockPerGrid((WIDTH_THREAD + col - 1) / WIDTH_THREAD, (WIDTH_THREAD + row - 1) / WIDTH_THREAD);
//
//	matrix_minus_cuda_kernel << <blockPerGrid, threadPerBlock >> > (a, b, re);
//
//
//	cudaError_t err = cudaGetLastError();
//	if (err != cudaSuccess) {
//		fprintf(stderr, "file: matrix_cuda.cu ,function: matrix_minus_cuda, error: %s \n", cudaGetErrorString(err));
//	}
//	err = cudaDeviceSynchronize();
//
//	if (err != cudaSuccess) {
//		fprintf(stderr, "file: matrix_cuda.cu ,function: matrix_minus_cuda, error: %s \n", cudaGetErrorString(err));
//	}
//
//}
//
//
//
//
//__global__ void matrix_mult_element_cuda_kernel(Matrix* a, Matrix* re, f32 v) {
//	u32 i = blockIdx.y * blockDim.y + threadIdx.y;
//	u32 j = blockIdx.x * blockDim.x + threadIdx.x;
//
//	if (i < re->row && j < re->col) {
//		re->data[i * re->col + j] = a->data[i * re->col + j] * v;
//	}
//
//}
//
//
//
//extern "C" void matrix_mult_element_cuda(Matrix* a, Matrix* re, f32 v, u32 row, u32 col) {
//
//	dim3 threadPerBlock(WIDTH_THREAD, WIDTH_THREAD);
//	dim3 blockPerGrid((WIDTH_THREAD + col - 1) / WIDTH_THREAD, (WIDTH_THREAD + row - 1) / WIDTH_THREAD);
//
//	matrix_mult_element_cuda_kernel << <blockPerGrid, threadPerBlock >> > (a, re, v);
//
//
//	cudaError_t err = cudaGetLastError();
//	if (err != cudaSuccess) {
//		fprintf(stderr, "file: matrix_cuda.cu ,function: matrix_mult_element_cuda, error: %s \n", cudaGetErrorString(err));
//	}
//	err = cudaDeviceSynchronize();
//
//	if (err != cudaSuccess) {
//		fprintf(stderr, "file: matrix_cuda.cu ,function: matrix_mult_element_cuda, error: %s \n", cudaGetErrorString(err));
//	}
//}
//
//
//
//
//__global__ void  matrix_transpose_cuda_kernel(Matrix* mat, Matrix* re) {
//
//	u32 i = blockIdx.y * blockDim.y + threadIdx.y;
//	u32 j = blockIdx.x * blockDim.x + threadIdx.x;
//
//	if (i < mat->row && j < mat->col) {
//		re->data[j * mat->row + i] = mat->data[i * mat->col + j];
//	}
//}
//
//
//
//
//
//extern "C" void  matrix_transpose_cuda(Matrix* mat, Matrix* re, u32 row, u32 col) {
//	dim3 threadPerBlock(WIDTH_THREAD, WIDTH_THREAD);
//	dim3 blockPerGrid((WIDTH_THREAD + col - 1) / WIDTH_THREAD, (WIDTH_THREAD + row - 1) / WIDTH_THREAD);
//
//	matrix_transpose_cuda_kernel << <blockPerGrid, threadPerBlock >> > (mat, re);
//
//	cudaError_t err = cudaGetLastError();
//
//	if (err != cudaSuccess) {
//		fprintf(stderr, "file: matrix_cuda.cu, function: matrix_transpose_cuda, error: %s \n", cudaGetErrorString(err));
//	}
//
//	cudaDeviceSynchronize();
//}
//
//
//
//
//
//__global__ void matrix_sum_element_cuda_kernel(Matrix* mat, Matrix* block_sum) {
//
//
//	u32 i = blockIdx.y * blockDim.y + threadIdx.y;
//	u32 j = blockIdx.x * blockDim.x + threadIdx.x;
//
//	if (i < mat->row && j < mat->col) {
//		atomicAdd(&block_sum->data[blockIdx.y * gridDim.x + blockIdx.x], mat->data[i * mat->col + j]);
//
//	}
//
//}
//
//extern "C" void matrix_sum_element_cuda(Matrix* mat, f32* sum, u32 row, u32 col) {
//
//
//
//	b32 first_iteration = true;
//	Matrix* block_sum;
//	Matrix* h_block_sum;
//
//	h_block_sum = (Matrix*)malloc(sizeof(Matrix));
//
//	while (row > 1 || col > 1) {
//
//
//
//		dim3 threadPerBlock(WIDTH_THREAD, WIDTH_THREAD);
//		dim3 blockPerGrid((WIDTH_THREAD + col - 1) / WIDTH_THREAD, (WIDTH_THREAD + row - 1) / WIDTH_THREAD);
//
//		col = blockPerGrid.x;
//		row = blockPerGrid.y;
//
//
//
//		block_sum = matrix_create_cuda(row, col);
//
//		if (!block_sum) {
//			*sum = 0.0f;
//			fprintf(stderr, "file: matrix_cuda.cu, function: matrix_sum_element_cuda, error: failed in create matrix in gpu VRAM");
//			return;
//		}
//
//		free(h_block_sum);
//		h_block_sum = (Matrix*)malloc(sizeof(Matrix));
//		cudaMemcpy(h_block_sum, block_sum, sizeof(Matrix), cudaMemcpyDeviceToHost);
//
//
//		cudaMemset(h_block_sum->data, 0, row * col * sizeof(f32));
//
//
//		matrix_sum_element_cuda_kernel << <blockPerGrid, threadPerBlock >> > (mat, block_sum);
//
//		cudaError_t err = cudaGetLastError();
//
//		if (err != cudaSuccess) {
//			fprintf(stderr, "file: matrix_cuda.cu, function: matrix_sum_element, error: %s \n", cudaGetErrorString(err));
//		}
//
//		cudaDeviceSynchronize();
//
//
//		if (!first_iteration) {
//			matrix_free_cuda(mat);
//		}
//
//
//		first_iteration = false;
//
//		mat = block_sum;
//
//	}
//
//
//	cudaMemcpy(sum, h_block_sum->data, sizeof(f32), cudaMemcpyDeviceToHost);
//
//}
//
//
//
//__global__ void matrix_print_kernel(Matrix* mat) {
//	if (threadIdx.x == 0 && threadIdx.y == 0 && blockIdx.x == 0 && blockIdx.y == 0) {
//		printf("Matrix dimensions: %d x %d\n", mat->row, mat->col);
//
//		for (u32 i = 0; i < mat->row; i++) {
//			for (u32 j = 0; j < mat->col; j++) {
//				printf("mat[%u][%u] = %.4f\n", i, j, mat->data[i * mat->col + j]);
//			}
//		}
//	}
//
//}
//
//void matrix_print_cuda(Matrix* mat) {
//
//	matrix_print_kernel << <1, 1 >> > (mat);
//
//
//	cudaError_t err = cudaGetLastError();
//	if (err != cudaSuccess) {
//		LOG_ERROR("failed in print matrix error:%s", cudaGetErrorString(err));
//	}
//
//	cudaDeviceSynchronize();
//}
//
//
//__global__ void matrix_add_element_forMatrix_cuda_kernel(Matrix* d_mat, f32 v) {
//
//	u32 i = blockIdx.y * blockDim.y + threadIdx.y;
//	u32 j = blockIdx.x * blockDim.x + threadIdx.x;
//
//	if (i < d_mat->row && j < d_mat->col) {
//		d_mat->data[i * d_mat->col + j] += v;
//	}
//
//}
//
//extern "C" void matrix_add_element_forMatrix_cuda(Matrix* d_mat, u32 row, u32 col, f32 v) {
//
//
//
//	dim3 threadPerBlock(WIDTH_THREAD, WIDTH_THREAD);
//	dim3 blockPerGrid((col + WIDTH_THREAD - 1) / WIDTH_THREAD, (row + WIDTH_THREAD - 1) / WIDTH_THREAD);
//
//	matrix_add_element_forMatrix_cuda_kernel << <blockPerGrid, threadPerBlock >> > (d_mat, v);
//
//
//	cudaError_t err = cudaGetLastError();
//
//	if (err != cudaSuccess) {
//		LOG_ERROR("%s", cudaGetErrorString(err));
//	}
//
//	cudaDeviceSynchronize();
//}
//
//
//
//__global__ void matrix_get_value_cuda_kernel(Matrix* mat, u32 row_index, u32 col_index, f32* value) {
//
//	*value = mat->data[row_index * mat->col + col_index];
//
//
//}
//
//extern "C" void matrix_get_value_cuda(Matrix* mat, u32 row_index, u32 col_index, f32* value) {
//
//	matrix_get_value_cuda_kernel << <1, 1 >> > (mat, row_index, col_index, value);
//
//	cudaError_t err = cudaGetLastError();
//
//	if (err != cudaSuccess) {
//		LOG_ERROR("%s", cudaGetErrorString(err));
//	}
//
//	cudaDeviceSynchronize();
//
//
//}
//
//
//__global__ void matrix_copy_matrix_cuda_kernel(Matrix* mat, Matrix* copy) {
//
//	u32 i = blockIdx.y * blockDim.y + threadIdx.y;
//	u32 j = blockIdx.x * blockDim.x + threadIdx.x;
//
//	if (i < mat->row && j < mat->col) {
//		copy->data[i * mat->col + j] = mat->data[i * mat->col + j];
//	}
//
//
//}
//
//
//
//extern "C" void matrix_copy_matrix_cuda(Matrix* mat, Matrix* copy, u32 row, u32 col) {
//
//	dim3 threadPerBlock(WIDTH_THREAD, WIDTH_THREAD);
//	dim3 blockPerGrid((col + WIDTH_THREAD - 1) / WIDTH_THREAD, (row + WIDTH_THREAD - 1) / WIDTH_THREAD);
//
//	matrix_copy_matrix_cuda_kernel << < blockPerGrid, threadPerBlock >> > (mat, copy);
//
//	cudaError_t err = cudaGetLastError();
//
//	if (err != cudaSuccess) {
//		LOG_ERROR("%s", cudaGetErrorString(err));
//	}
//
//	cudaDeviceSynchronize();
//
//
//
//}
