#include "matrix.h"
#include<stdio.h>
#include<stdlib.h>	
#include "matrix_cpu.h"
#include "matrix_cuda.h"



lr_error_t matrix_create(u32 row, u32 col, execution_mode mode, Matrix** out_mat) {
	ERROR_CHECK(row == 0 || col == 0, LR_ERROR_INVALID_PARAMETER,
		"Row or column is zero");
	ERROR_CHECK(!out_mat, LR_ERROR_NULL_POINTER, "Output pointer is NULL");

	if (mode == EXECUTION_CPU) {
		return matrix_create_cpu(out_mat, row, col);
	}
	else {
		return matrix_create_cuda(row, col, out_mat);
	}
}

lr_error_t matrix_free(Matrix* mat, execution_mode mode) {
	if (!mat) return LR_SUCCESS;  // freeing NULL is safe

	if (mode == EXECUTION_CPU) {
		return matrix_free_cpu(mat);
	}
	else {
		return matrix_free_cuda(mat);
	}
}



lr_error_t copy_matrix_to_gpu(Matrix* h_mat, Matrix** d_mat) {
	ERROR_CHECK(!h_mat, LR_ERROR_NULL_POINTER, "Source host matrix is NULL");
	ERROR_CHECK(!d_mat, LR_ERROR_NULL_POINTER, "Output pointer is NULL");

	return copy_matrix_to_gpu_(h_mat, d_mat);
}

lr_error_t copy_matrix_to_cpu(Matrix* d_mat, Matrix** h_mat) {
	ERROR_CHECK(!d_mat, LR_ERROR_NULL_POINTER, "Source device matrix is NULL");
	ERROR_CHECK(!h_mat, LR_ERROR_NULL_POINTER, "Output pointer is NULL");
	return copy_matrix_to_cpu_(d_mat, h_mat);
}




lr_error_t matrix_fill_value(Matrix* mat, f32 v, execution_mode mode) {
	ERROR_CHECK(!mat, LR_ERROR_NULL_POINTER, "Matrix is NULL");

	if (mode == EXECUTION_CPU) {
		ERROR_CHECK(!mat->data, LR_ERROR_NULL_POINTER, "Matrix data is NULL");
		return matrix_fill_value_cpu(mat, v);
	}
	else {
		return matrix_fill_value_cuda(mat, v);
	}
}




lr_error_t matrix_fill_randomize(Matrix* mat, execution_mode mode) {
	ERROR_CHECK(!mat, LR_ERROR_NULL_POINTER, "Matrix is NULL");

	if (mode == EXECUTION_CPU) {
		ERROR_CHECK(!mat->data, LR_ERROR_NULL_POINTER, "Matrix data is NULL");
		return matrix_fill_randomize_cpu(mat);
	}
	else {
		return matrix_fill_randomize_cuda(mat);
	}
}

lr_error_t matrix_copy(Matrix* mat, execution_mode mode, Matrix** out_copy) {
	ERROR_CHECK(!mat, LR_ERROR_NULL_POINTER, "Source matrix is NULL");
	ERROR_CHECK(!out_copy, LR_ERROR_NULL_POINTER, "Output pointer is NULL");

	lr_error_t err = LR_SUCCESS;
	err = matrix_create(mat->row, mat->col, mode, out_copy);
	LR_TRY(err, "Failed to create destination matrix");

	err = matrix_copy_matrix(mat, *out_copy, mode);
	if (err != LR_SUCCESS) {
		matrix_free(*out_copy, mode);
		*out_copy = NULL;
		return err;
	}
	return LR_SUCCESS;
}

lr_error_t matrix_copy_matrix(Matrix* src, Matrix* dst, execution_mode mode) {
	ERROR_CHECK(!src || !dst, LR_ERROR_NULL_POINTER, "Source or destination matrix is NULL");

	// Check dimensions
	ERROR_CHECK(src->row != dst->row || src->col != dst->col,
		LR_ERROR_MATRIX_DIMENSION_MISMATCH,
		"Source and destination dimensions differ");

	if (mode == EXECUTION_CPU) {
		ERROR_CHECK(!src->data || !dst->data, LR_ERROR_NULL_POINTER,
			"Source or destination data is NULL");
		return matrix_copy_cpu(src, dst);
	}
	else {
		return matrix_copy_cuda(src, dst);
	}
}





static lr_error_t matrix_binary_op(Matrix* a, Matrix* b, Matrix* re,
	execution_mode mode,
	lr_error_t(*cpu_op)(Matrix*, Matrix*, Matrix*),
	lr_error_t(*gpu_op)(Matrix*, Matrix*, Matrix*)) {
	b32 free_a = FALSE, free_b = FALSE;
	Matrix* a_op = a;
	Matrix* b_op = b;
	lr_error_t err = LR_SUCCESS;

	if (a == re) {
		err = matrix_copy(a, mode, &a_op);
		LR_TRY(err, "Failed to create temporary copy of a");
		free_a = TRUE;
	}
	if (b == re) {
		err = matrix_copy(b, mode, &b_op);
		if (err != LR_SUCCESS) {
			if (free_a) matrix_free(a_op, mode);
			return err;
		}
		free_b = TRUE;
	}

	if (mode == EXECUTION_CPU) {
		err = cpu_op(a_op, b_op, re);
	}
	else {
		err = gpu_op(a_op, b_op, re);
	}

	if (free_a) matrix_free(a_op, mode);
	if (free_b) matrix_free(b_op, mode);

	return err;
}

lr_error_t matrix_mult(Matrix* a, Matrix* b, Matrix* re, execution_mode mode) {
	ERROR_CHECK(!a || !b || !re, LR_ERROR_NULL_POINTER,
		"One of the input matrices is NULL");


	ERROR_CHECK(a->col != b->row, LR_ERROR_MATRIX_DIMENSION_MISMATCH,
		"Inner dimensions must match for multiplication");
	ERROR_CHECK(re->row != a->row || re->col != b->col,
		LR_ERROR_MATRIX_DIMENSION_MISMATCH,
		"Result matrix dimensions must be a->row x b->col");

	lr_error_t err = LR_SUCCESS;
	err =  matrix_fill_value(re, 0.0f, mode);
	LR_TRY(err, "Failed to zero result matrix");

	return matrix_binary_op(a, b, re, mode,
		matrix_mult_cpu,
		matrix_mult_cuda);
}

lr_error_t matrix_add(Matrix* a, Matrix* b, Matrix* re, execution_mode mode) {
	ERROR_CHECK(!a || !b || !re, LR_ERROR_NULL_POINTER,
		"One of the input matrices is NULL");

	ERROR_CHECK(a->row != b->row || a->col != b->col ||
		a->row != re->row || a->col != re->col,
		LR_ERROR_MATRIX_DIMENSION_MISMATCH,
		"All matrices must have same dimensions for addition");

	return matrix_binary_op(a, b, re, mode,
		matrix_add_cpu,
		matrix_add_cuda);
}

lr_error_t matrix_minus(Matrix* a, Matrix* b, Matrix* re, execution_mode mode) {
	ERROR_CHECK(!a || !b || !re, LR_ERROR_NULL_POINTER,
		"One of the input matrices is NULL");

	ERROR_CHECK(a->row != b->row || a->col != b->col ||
		a->row != re->row || a->col != re->col,
		LR_ERROR_MATRIX_DIMENSION_MISMATCH,
		"All matrices must have same dimensions for subtraction");

	return matrix_binary_op(a, b, re, mode,
		matrix_minus_cpu,
		matrix_minus_cuda);
}

lr_error_t matrix_mult_element(Matrix* a, f32 v, Matrix* re, execution_mode mode) {
	ERROR_CHECK(!a || !re, LR_ERROR_NULL_POINTER,
		"Source or result matrix is NULL");

	ERROR_CHECK(a->row != re->row || a->col != re->col,
		LR_ERROR_MATRIX_DIMENSION_MISMATCH,
		"Source and result must have same dimensions");

	if (mode == EXECUTION_CPU) {
		ERROR_CHECK(!a->data || !re->data, LR_ERROR_NULL_POINTER,
			"Matrix data is NULL");
		return matrix_mult_element_cpu(a, re, v);
	}
	else {
		return matrix_mult_element_cuda(a, re, v);
	}
}

lr_error_t matrix_add_element_forMatrix(Matrix* mat, f32 v, execution_mode mode) {
	ERROR_CHECK(!mat, LR_ERROR_NULL_POINTER, "Matrix is NULL");

	if (mode == EXECUTION_CPU) {
		ERROR_CHECK(!mat->data, LR_ERROR_NULL_POINTER, "Matrix data is NULL");


		return matrix_add_element_cpu(mat, v);
	}
	else {
		return matrix_add_element_forMatrix_cuda(mat, v);
	}
}

lr_error_t matrix_transpose(Matrix* mat, Matrix* re, execution_mode mode) {
	ERROR_CHECK(!mat || !re, LR_ERROR_NULL_POINTER,
		"Source or result matrix is NULL");

	ERROR_CHECK(mat->row != re->col || mat->col != re->row,
		LR_ERROR_MATRIX_DIMENSION_MISMATCH,
		"Result dimensions must be mat->col x mat->row");



	ERROR_CHECK(mat == re, LR_ERROR_INVALID_PARAMETER,
		"Transpose cannot be performed in-place; source and result must be distinct");

	if (mode == EXECUTION_CPU) {
		ERROR_CHECK(!mat->data || !re->data, LR_ERROR_NULL_POINTER,
			"Matrix data is NULL");
		return matrix_transpose_cpu(mat, re);
	}
	else {
		return matrix_transpose_cuda(mat, re);
	}
}



lr_error_t matrix_print(Matrix* mat, execution_mode mode) {
	ERROR_CHECK(!mat, LR_ERROR_NULL_POINTER, "Matrix is NULL");

	if (mode == EXECUTION_CPU) {
		ERROR_CHECK(!mat->data, LR_ERROR_NULL_POINTER, "Matrix data is NULL");
		return matrix_print_cpu(mat);
	}
	else {
		return matrix_print_cuda(mat);
	}
}

lr_error_t matrix_sum_element(Matrix* mat, f32* sum, execution_mode mode) {
	ERROR_CHECK(!mat, LR_ERROR_NULL_POINTER, "Matrix is NULL");
	ERROR_CHECK(!sum, LR_ERROR_NULL_POINTER, "Output sum pointer is NULL");

	if (mode == EXECUTION_CPU) {
		ERROR_CHECK(!mat->data, LR_ERROR_NULL_POINTER, "Matrix data is NULL");
		return matrix_sum_element_cpu(mat, sum);
	}
	else {
		return matrix_sum_element_cuda(mat, sum);
	}
}

lr_error_t matrix_get_value(Matrix* mat, u32 row, u32 col, f32* value, execution_mode mode) {
	ERROR_CHECK(!mat, LR_ERROR_NULL_POINTER, "Matrix is NULL");
	ERROR_CHECK(!value, LR_ERROR_NULL_POINTER, "Output value pointer is NULL");

	ERROR_CHECK(row >= mat->row || col >= mat->col, LR_ERROR_INVALID_PARAMETER,
		"Row or column index out of bounds");

	if (mode == EXECUTION_CPU) {
		ERROR_CHECK(!mat->data, LR_ERROR_NULL_POINTER, "Matrix data is NULL");
		*value = mat->data[row * mat->col + col];
		return LR_SUCCESS;
	}
	else {
		return matrix_get_value_cuda(mat, row, col, value);
	}
}
//
//Matrix* matrix_create(u32 row, u32 col) {
//	if (row == 0 || col == 0) {
//		fprintf(stderr, "file: matrix.c, function: matrix_create, error: input invalid 'row or col is zero'\n");
//		return NULL;
//	}
//
//	if (USE_GPU) {
//		Matrix* d_mat = matrix_create_cuda(row, col);
//
//		if (!d_mat) {
//			fprintf(stderr, "file: matrix.c, function: matrix_create, error: the row or col is zero, verify your input\n");
//			return NULL;
//		}
//		return d_mat;
//	}
//	else {
//
//		Matrix* h_mat = matrix_create_cpu(row, col);
//		if (!h_mat) {
//			fprintf(stderr, "file: matrix.c, function: matrix_create, error: the row or col is zero, verify your input\n");
//			return NULL;
//		}
//
//		return h_mat;
//
//	}
//
//}
//
//Matrix* copy_matrix_to_gpu(Matrix* h_mat) {
//	if (!h_mat) {
//		LOG_ERROR("matrix input invalid is null");
//		return NULL;
//	}
//
//	return copy_matrix_to_gpu_(h_mat);
//}
//
//
//Matrix* copy_matrix_to_cpu(Matrix* h_mat) {
//	if (!h_mat) {
//		LOG_ERROR("matrix input invalid is null");
//		return NULL;
//	}
//
//	return copy_matrix_to_cpu_(h_mat);
//}
//
//
//b32 matrix_free(Matrix* mat) {
//
//	if (USE_GPU) {
//		return matrix_free_cuda(mat);
//
//	}
//	else {
//		return matrix_free_cpu(mat);
//	}
//}
//
//
//
//b32 matrix_fill_value(Matrix* mat, f32 v) {
//
//	if (!mat) {
//		LOG_ERROR("failed in fill matrix");
//		return FALSE;
//	}
//	if (USE_GPU) {
//		matrix_fill_value_cuda(mat, v);
//
//	}
//	else {
//		if (!mat->data) {
//			LOG_ERROR("matrix input invalid is null");
//			return FALSE;
//		}
//		matrix_fill_value_cpu(mat, v);
//	}
//
//
//	return TRUE;
//}
//
//
//
//b32 matrix_fill_randomize(Matrix* mat) {
//
//	if (!mat) {
//		LOG_ERROR("matrix input invalid is null");
//		return FALSE;
//	}
//
//	if (USE_GPU) {
//		return matrix_fill_randomize_cuda(mat);
//	}
//	else {
//		if (!mat->data) {
//			LOG_ERROR("data matrix input invalid is null");
//			return FALSE;
//		}
//		return matrix_fill_randomize_cpu(mat);
//	}
//}
//
//
//
//
//Matrix* matrix_copy(Matrix* mat) {
//
//	if (!mat) {
//		fprintf(stderr, "file: matrix.c, function: matrix_copy, error: data input invalid 'pointer is NULL'\n");
//		return NULL;
//	}
//
//
//	if (USE_GPU) {
//		Matrix* h_mat = malloc(sizeof(Matrix));
//		cudaMemcpy(h_mat, mat, sizeof(Matrix), cudaMemcpyDeviceToHost);
//
//		if (!h_mat || !h_mat->data) {
//			matrix_free_cpu(h_mat);
//			return NULL;
//		}
//
//
//
//		Matrix* d_copy = matrix_create(h_mat->row, h_mat->col);
//		matrix_copy_cuda(mat, d_copy, h_mat->row, h_mat->col);
//
//		free(h_mat);
//
//
//		if (!d_copy) {
//			matrix_free(d_copy);
//			return NULL;
//		}
//
//		return d_copy;
//
//	}
//	else {
//
//		if (!mat->data) {
//			fprintf(stderr, "file: matrix.c, function: matrix_copy, error: data input invalid 'pointer is NULL'\n");
//			return NULL;
//		}
//		Matrix* h_copy = matrix_create(mat->row, mat->col);
//
//		if (!h_copy || !h_copy->data) {
//			matrix_free(h_copy);
//			fprintf(stderr, "file: matrix.c, function: matrix_copy, error: failed in create matrix copy\n");
//			return NULL;
//		}
//
//		matrix_copy_cpu(mat, h_copy);
//
//		return h_copy;
//	}
//
//}
//
//
//b32 matrix_mult(Matrix* a, Matrix* b, Matrix* re) {
//
//	if (!a || !b || !re) {
//		fprintf(stderr, "file: matrix.c, function: matrix_mult, error: data input invalid 'pointer is NULL'\n");
//		return FALSE;
//	}
//	Matrix* a_copy;
//	Matrix* b_copy;
//
//	if (USE_GPU) {
//
//
//		size_t size = sizeof(Matrix);
//
//		Matrix* h_A = malloc(size);
//		Matrix* h_B = malloc(size);
//		Matrix* h_re = malloc(size);
//
//
//		if (!h_A || !h_B || !h_re) {
//			LOG_ERROR("failed in create matrix");
//			free(h_A);
//			free(h_B);
//			free(h_re);
//
//
//			return FALSE;
//		}
//
//		cudaMemcpy(h_A, a, size, cudaMemcpyDeviceToHost);
//		cudaMemcpy(h_B, b, size, cudaMemcpyDeviceToHost);
//		cudaMemcpy(h_re, re, size, cudaMemcpyDeviceToHost);
//
//		if (h_A->col != h_B->row || h_re->row != h_A->row || h_re->col != h_B->col) {
//			LOG_ERROR("data input invalid 'dimention matrix invalid'");
//			free(h_A);
//			free(h_B);
//			free(h_re);
//			
//			return NULL;
//		}
//
//		b32 free_a = FALSE;
//		b32 free_b = FALSE;
//	
//		
//		if (a == re) {
//			a_copy = matrix_create(h_A->row, h_A->col);
//			matrix_copy_matrix(a, a_copy);
//			free_a = TRUE;
//		}
//		else {
//			a_copy = a;
//		}
//
//
//		if (b == re) {
//			b_copy = matrix_create(h_B->row, h_B->col);
//			matrix_copy_matrix(b, b_copy);
//			free_b = TRUE;
//
//		}
//		else {
//			b_copy = b;
//		}
//
//		matrix_fill_value(re, 0);
//		matrix_mult_cuda(a_copy, b_copy, re, h_A->row, h_B->col);
//		free(h_A);
//		free(h_B);
//		free(h_re);
//
//
//		if (free_a)
//			matrix_free(a_copy);
//		if (free_b)
//			matrix_free(b_copy);
//
//		return TRUE;
//	}
//
//
//	else {
//
//		if (a->col != b->row || re->row != a->row || re->col != b->col) {
//			LOG_ERROR(" data input invalid 'dimention matrix invalid'");
//			return FALSE;
//		}
//
//
//		if (!re || !re->data) {
//			LOG_ERROR(" failed in create matrix result");
//			return FALSE;
//		}
//		b32 free_a = FALSE;
//		b32 free_b = FALSE;
//
//		if (a == re) {
//			a_copy = matrix_create(a->row, a->col);
//			matrix_copy_matrix(a, a_copy);
//			free_a = TRUE;
//		}
//		else {
//			a_copy = a;
//		}
//
//		if (b == re) {
//			b_copy = matrix_create(b->row, b->col);
//			matrix_copy_matrix(b, b_copy);
//			free_b = TRUE;
//		}
//		else {
//			b_copy = b;
//		}
//
//		matrix_fill_value(re, 0);
//		matrix_mult_cpu(a_copy, b_copy, re);
//
//		if (free_a)
//			matrix_free(a_copy);
//		if (free_b)
//			matrix_free(b_copy);
//
//		return TRUE;
//	}
//}
//
//
//
//b32 matrix_add(Matrix* a, Matrix* b, Matrix* re) {
//
//	if (!a || !b || !re) {
//		LOG_ERROR("data input invalid 'pointer is NULL'");
//		return FALSE;
//	}
//
//	if (USE_GPU) {
//		size_t size = sizeof(Matrix);
//
//		Matrix* h_A = malloc(size);
//		Matrix* h_B = malloc(size);
//		Matrix* h_re = malloc(size);
//
//		if (!h_A || !h_B || !h_re) {
//			LOG_ERROR("failed in create matrix");
//			return FALSE;
//		}
//
//		cudaMemcpy(h_A, a, size, cudaMemcpyDeviceToHost);
//		cudaMemcpy(h_B, b, size, cudaMemcpyDeviceToHost);
//		cudaMemcpy(h_re, re, size, cudaMemcpyDeviceToHost);
//
//		if (h_A->col != h_B->col || h_A->row != h_B->row || h_A->row != h_re->row || h_A->col != h_re->col) {
//			LOG_ERROR(" data input invalid 'dimention matrix invalid'");
//			matrix_free_cpu(h_A);
//			matrix_free_cpu(h_B);
//			matrix_free_cpu(h_re);
//
//			return FALSE;
//		}
//
//
//
//		matrix_add_cuda(a, b, re, h_A->row, h_A->col);
//
//		free(h_A);
//		free(h_B);
//		free(h_re);
//
//		return TRUE;
//	}
//
//
//	else {
//
//		if (!re || !re->data) {
//			LOG_ERROR("data input invalid ");
//			return NULL;
//		}
//		if (a->col != b->col || a->row != b->row || a->row != re->row || a->col != re->col) {
//			LOG_ERROR("data input invalid 'dimention matrix invalid'");
//			return FALSE;
//		}
//
//
//		matrix_add_cpu(a, b, re);
//
//		return TRUE;
//	}
//
//}
//
//
//
//b32 matrix_minus(Matrix* a, Matrix* b, Matrix* re) {
//
//	if (!a || !b) {
//		LOG_ERROR("data input invalid 'pointer is NULL'");
//		return FALSE;
//	}
//
//	if (USE_GPU) {
//		size_t size = sizeof(Matrix);
//
//		Matrix* h_A = malloc(size);
//		Matrix* h_B = malloc(size);
//		Matrix* h_re = malloc(size);
//
//		if (!h_A || !h_B || !h_re) {
//			LOG_ERROR("failed in create matrix");
//			return FALSE;
//		}
//
//		cudaMemcpy(h_A, a, size, cudaMemcpyDeviceToHost);
//		cudaMemcpy(h_B, b, size, cudaMemcpyDeviceToHost);
//		cudaMemcpy(h_re, re, size, cudaMemcpyDeviceToHost);
//
//		if (h_A->col != h_B->col || h_A->row != h_B->row || h_A->row != h_re->row || h_A->col != h_re->col) {
//			LOG_ERROR(" data input invalid 'dimention matrix invalid'");
//			matrix_free_cpu(h_A);
//			matrix_free_cpu(h_B);
//			matrix_free_cpu(h_re);
//
//			return FALSE;
//		}
//
//
//
//		matrix_minus_cuda(a, b, re, h_A->row, h_A->col);
//
//
//		free(h_A);
//		free(h_B);
//		free(h_re);
//
//		return TRUE;;
//	}
//
//
//	else {
//
//		if (!re->data || !a->data || !b->data) {
//			LOG_ERROR("data input invalid ");
//			return NULL;
//		}
//
//		if (a->col != b->col || a->row != b->row || a->row != re->row || a->col != re->col) {
//			LOG_ERROR("data input invalid 'dimention matrix invalid'");
//			return FALSE;
//		}
//
//		matrix_minus_cpu(a, b, re);
//
//		return TRUE;
//	}
//
//}
//
//
//
//b32 matrix_mult_element(Matrix* a, f32 b, Matrix* re) {
//	if (!a || !re) {
//		LOG_ERROR("data input invalid 'pointer is NULL'");
//		return FALSE;
//	}
//
//
//	if (USE_GPU) {
//		size_t size = sizeof(Matrix);
//
//		Matrix* h_A = malloc(size);
//		Matrix* h_re = malloc(size);
//
//		if (!h_A || !h_re) {
//			LOG_ERROR("failed in create matrix");
//			return FALSE;
//		}
//
//		cudaMemcpy(h_A, a, size, cudaMemcpyDeviceToHost);
//		cudaMemcpy(h_re, re, size, cudaMemcpyDeviceToHost);
//
//		if (h_A->row != h_re->row || h_A->col != h_re->col) {
//			LOG_ERROR(" data input invalid 'dimention matrix invalid'");
//			matrix_free_cpu(h_A);
//			matrix_free_cpu(h_re);
//
//			return FALSE;
//		}
//
//
//		matrix_mult_element_cuda(a, re, b, h_re->row, h_re->col);
//
//		free(h_A);
//		free(h_re);
//
//		return TRUE;;
//
//	}
//	else {
//		if (!re->data || !a->data) {
//			LOG_ERROR("data input invalid ");
//			return NULL;
//		}
//
//		if (a->row != re->row || a->col != re->col) {
//			LOG_ERROR("data input invalid 'dimention matrix invalid'");
//			return FALSE;
//		}
//		matrix_mult_element_cpu(a, re, b);
//
//		return TRUE;
//	}
//
//
//}
//
//
//
//b32 matrix_transpose(Matrix* a, Matrix* re) {
//
//
//
//	if (!a || !re) {
//		LOG_ERROR("data input invalid 'pointer is NULL'");
//		return FALSE;
//	}
//
//	if (USE_GPU) {
//		size_t size = sizeof(Matrix);
//
//		Matrix* h_A = malloc(size);
//		Matrix* h_re = malloc(size);
//
//		if (!h_A || !h_re) {
//			LOG_ERROR("failed in create matrix");
//			return FALSE;
//		}
//
//		cudaMemcpy(h_A, a, size, cudaMemcpyDeviceToHost);
//		cudaMemcpy(h_re, re, size, cudaMemcpyDeviceToHost);
//
//		if (h_A->row != h_re->col || h_A->col != h_re->row) {
//			LOG_ERROR(" data input invalid 'dimention matrix invalid'");
//			matrix_free_cpu(h_A);
//			matrix_free_cpu(h_re);
//
//			return FALSE;
//		}
//
//
//		matrix_transpose_cuda(a, re, h_re->row, h_re->col);
//
//		free(h_A);
//		free(h_re);
//
//		return TRUE;;
//
//	}
//	else {
//		if (!re->data || !a->data) {
//			LOG_ERROR("data input invalid ");
//			return NULL;
//		}
//
//		if (a->row != re->col || a->col != re->row) {
//			LOG_ERROR("data input invalid 'dimention matrix invalid'");
//			return FALSE;
//		}
//		matrix_transpose_cpu(a, re);
//
//		return TRUE;
//	}
//
//
//
//}
//
//
//
//
//b32 matrix_print(Matrix* mat) {
//	if (USE_GPU) {
//		matrix_print_cuda(mat);
//	}
//	else {
//		matrix_print_cpu(mat);
//	}
//	return TRUE;
//}
//
//
//
//f32 matrix_sum_element(Matrix* mat) {
//
//	if (!mat) {
//		fprintf(stderr, "file: matrix.c, function: matrix_sum_element, error: matrix input valid 'is NULL'\n");
//		return 0.0f;
//	}
//
//	if (USE_GPU) {
//		size_t size = sizeof(Matrix);
//
//		Matrix* h_mat = malloc(size);
//		if (!h_mat) {
//			fprintf(stderr, "file: matrix.c, function: matrix_transpose, error: failed in create matrix host\n");
//			return 0.0f;
//		}
//
//		cudaMemcpy(h_mat, mat, size, cudaMemcpyDeviceToHost);
//
//		f32 sum = 0.0f;
//		matrix_sum_element_cuda(mat, &sum, h_mat->row, h_mat->col);
//
//		free(h_mat);
//
//		return sum;
//	}
//	else {
//		f32 sum = 0.0f;
//		matrix_sum_element_cpu(mat, &sum);
//		return sum;
//	}
//}
//
//
//void matrix_add_element_forMatrix(Matrix* mat, f32 v) {
//	if (!mat) {
//		LOG_ERROR("input invalid matrix is NULL");
//		return;
//	}
//	if (USE_GPU) {
//
//		Matrix* h_mat = malloc(sizeof(Matrix));
//		if (!h_mat) {
//			LOG_ERROR("input invalid data matrix is NULL");
//			return;
//		}
//
//		cudaMemcpy(h_mat, mat, sizeof(Matrix), cudaMemcpyDeviceToHost);
//
//		matrix_add_element_forMatrix_cuda(mat, h_mat->row, h_mat->col, v);
//
//	}
//	else {
//
//		if (!mat->data) {
//			LOG_ERROR("input invalid matrix is NULL");
//			return;
//		}
//
//		for (u32 i = 0;i < mat->row * mat->col;i++) {
//			mat->data[i] += v;
//		}
//
//
//	}
//
//
//}
//
//
//
//f32 matrix_get_value(Matrix* mat, u32 row, u32 col) {
//
//	if (!mat) {
//		LOG_ERROR("input matrix invalid is null");
//		return 0.0f;
//	}
//
//	if (USE_GPU) {
//
//		Matrix* h_mat = malloc(sizeof(Matrix));
//		if (!h_mat) {
//			LOG_ERROR("failed in create matrix host");
//			return 0.0f;
//		}
//
//		cudaMemcpy(h_mat, mat, sizeof(Matrix), cudaMemcpyDeviceToHost);
//
//		if (row >= h_mat->row || col >= h_mat->col) {
//			LOG_ERROR("input index invalid ");
//			return 0.0f;
//		}
//
//		f32* h_value;
//
//		cudaMalloc(&h_value, sizeof(f32));
//
//		matrix_get_value_cuda(mat, row, col, h_value);
//
//		f32 d_value = 0.0f;
//
//		cudaMemcpy(&d_value, h_value, sizeof(f32), cudaMemcpyDeviceToHost);
//
//		return d_value;
//
//
//
//	}
//	else {
//
//		if (row >= mat->row || col >= mat->col) {
//			LOG_ERROR("input index invalid ");
//			return 0.0f;
//		}
//
//		return mat->data[row * mat->col + col];
//
//	}
//
//
//}
//b32 matrix_copy_matrix(Matrix* mat, Matrix* copy) {
//
//	if (!mat || !copy) {
//		LOG_ERROR("matrix input invalid in null");
//		return FALSE;
//	}
//
//	if (USE_GPU) {
//		
//		size_t size = sizeof(Matrix);
//		
//		Matrix* h_mat = malloc(size);
//		Matrix* h_copy = malloc(size);
//
//		cudaMemcpy(h_mat, mat, size, cudaMemcpyDeviceToHost);
//		cudaMemcpy(h_copy, copy, size, cudaMemcpyDeviceToHost);
//
//		if (!h_mat || !h_copy) {
//			LOG_ERROR("failed in create matrix host");
//			return FALSE;
//		}
//
//		if (h_mat->row != h_copy->row || h_mat->col != h_copy->col) {
//			LOG_ERROR("matrix input invalid dimension not same");
//			return FALSE;
//		}
//
//		matrix_copy_matrix_cuda(mat, copy, h_mat->row, h_mat->col);
//
//
//		return TRUE;
//	}
//	else {
//
//		if (!mat->data || !copy->data) {
//			LOG_ERROR("data matrix input invalid in null");
//			return FALSE;
//		}
//
//		if (mat->row != copy->row || mat->col != copy->col) {
//			LOG_ERROR("matrix input dimantion invalid");
//			return FALSE;
//		}
//
//		for (u32 i = 0;i < mat->row * mat->col;i++) {
//			copy->data[i] = mat->data[i];
//		}
//
//		return TRUE;
//
//
//	}
//
//}
