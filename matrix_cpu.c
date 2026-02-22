#include "matrix_cpu.h"
#include<stdio.h>
#include<stdlib.h>
#include<stdbool.h>


lr_error_t matrix_create_cpu(Matrix** re, u32 row, u32 col) {
	ERROR_CHECK(row == 0 || col == 0, LR_ERROR_MATRIX_DIMENSION_MISMATCH, "matrix_create_cpu: row or col is 0 ");
	*re = malloc(sizeof(Matrix));

	ERROR_CHECK(!(*re), LR_ERROR_MEMORY_ALLOCATION, "matrix_create_cpu: failed in create matrix");

	(*re)->data = calloc(row * col, sizeof(f32));
	ERROR_CHECK(!(*re)->data, LR_ERROR_MEMORY_ALLOCATION, "matrix_create_cpu: failed in create data matrix");

	(*re)->row = row;
	(*re)->col = col;
	(*re)->in_vram = false;
	return LR_SUCCESS;
}


lr_error_t matrix_free_cpu(Matrix* mat)
{
	ERROR_CHECK(!mat, LR_ERROR_NULL_POINTER, "matrix_free_cpu: mat is NULL");

	free(mat->data);
	free(mat);
	return LR_SUCCESS;
}


lr_error_t matrix_fill_value_cpu(Matrix* mat, f32 v)
{
	ERROR_CHECK(!mat || !mat->data, LR_ERROR_NULL_POINTER, "matrix_fill_value_cpu: mat/data NULL");

	u32 total = mat->row * mat->col;
	for (u32 i = 0; i < total; i++) mat->data[i] = v;

	return LR_SUCCESS;
}



lr_error_t matrix_fill_randomize_cpu(Matrix* mat)
{
	ERROR_CHECK(!mat || !mat->data, LR_ERROR_NULL_POINTER, "matrix_fill_randomize_cpu: mat/data NULL");

	u32 total = mat->row * mat->col;
	for (u32 i = 0; i < total; i++) mat->data[i] = (f32)rand() / RAND_MAX;

	return LR_SUCCESS;
}


lr_error_t matrix_copy_cpu(Matrix* mat, Matrix* copy)
{
	ERROR_CHECK(!mat || !copy, LR_ERROR_NULL_POINTER, "matrix_copy_cpu: mat/copy NULL");
	ERROR_CHECK(!mat->data || !copy->data, LR_ERROR_NULL_POINTER, "matrix_copy_cpu: data NULL");
	ERROR_CHECK(mat->row != copy->row || mat->col != copy->col,
		LR_ERROR_MATRIX_DIMENSION_MISMATCH, "matrix_copy_cpu: dimension mismatch");

	u32 total = mat->row * mat->col;
	for (u32 i = 0; i < total; i++) copy->data[i] = mat->data[i];

	return LR_SUCCESS;
}




lr_error_t matrix_mult_cpu(Matrix* a, Matrix* b, Matrix* re)
{
	ERROR_CHECK(!a || !b || !re, LR_ERROR_NULL_POINTER, "matrix_mult_cpu: NULL input");
	ERROR_CHECK(!a->data || !b->data || !re->data, LR_ERROR_NULL_POINTER, "matrix_mult_cpu: NULL data");
	ERROR_CHECK(a->col != b->row || re->row != a->row || re->col != b->col,
		LR_ERROR_MATRIX_DIMENSION_MISMATCH, "matrix_mult_cpu: invalid dimensions");

	u32 total = re->row * re->col;
	for (u32 i = 0; i < total; i++) re->data[i] = 0.0f;

	for (u32 i = 0; i < re->row; i++)
		for (u32 j = 0; j < re->col; j++)
			for (u32 k = 0; k < a->col; k++)
				re->data[i * re->col + j] +=
				a->data[i * a->col + k] * b->data[k * b->col + j];

	return LR_SUCCESS;
}




lr_error_t matrix_add_cpu(Matrix* a, Matrix* b, Matrix* re)
{
	ERROR_CHECK(!a || !b || !re, LR_ERROR_NULL_POINTER, "matrix_add_cpu: NULL input");
	ERROR_CHECK(!a->data || !b->data || !re->data, LR_ERROR_NULL_POINTER, "matrix_add_cpu: NULL data");
	ERROR_CHECK(a->row != b->row || a->col != b->col,
		LR_ERROR_MATRIX_DIMENSION_MISMATCH, "matrix_add_cpu: dimension mismatch");

	u32 total = a->row * a->col;
	for (u32 i = 0; i < total; i++) re->data[i] = a->data[i] + b->data[i];

	return LR_SUCCESS;
}


lr_error_t matrix_minus_cpu(Matrix* a, Matrix* b, Matrix* re)
{
	ERROR_CHECK(!a || !b || !re, LR_ERROR_NULL_POINTER, "matrix_minus_cpu: NULL input");
	ERROR_CHECK(!a->data || !b->data || !re->data, LR_ERROR_NULL_POINTER, "matrix_minus_cpu: NULL data");
	ERROR_CHECK(a->row != b->row || a->col != b->col,
		LR_ERROR_MATRIX_DIMENSION_MISMATCH, "matrix_minus_cpu: dimension mismatch");

	u32 total = a->row * a->col;
	for (u32 i = 0; i < total; i++) re->data[i] = a->data[i] - b->data[i];

	return LR_SUCCESS;
}



lr_error_t matrix_mult_element_cpu(Matrix* a, Matrix* re, f32 b)
{
	ERROR_CHECK(!a || !re, LR_ERROR_NULL_POINTER, "matrix_mult_element_cpu: NULL input");
	ERROR_CHECK(!a->data || !re->data, LR_ERROR_NULL_POINTER, "matrix_mult_element_cpu: NULL data");
	ERROR_CHECK(a->row != re->row || a->col != re->col,
		LR_ERROR_MATRIX_DIMENSION_MISMATCH, "matrix_mult_element_cpu: dimension mismatch");

	u32 total = a->row * a->col;
	for (u32 i = 0; i < total; i++) re->data[i] = a->data[i] * b;

	return LR_SUCCESS;
}



lr_error_t matrix_transpose_cpu(Matrix* mat, Matrix* re)
{
	ERROR_CHECK(!mat || !re, LR_ERROR_NULL_POINTER, "matrix_transpose_cpu: NULL input");
	ERROR_CHECK(!mat->data || !re->data, LR_ERROR_NULL_POINTER, "matrix_transpose_cpu: NULL data");
	ERROR_CHECK(re->row != mat->col || re->col != mat->row,
		LR_ERROR_MATRIX_DIMENSION_MISMATCH, "matrix_transpose_cpu: invalid output size");

	for (u32 i = 0; i < mat->row; i++)
		for (u32 j = 0; j < mat->col; j++)
			re->data[j * re->col + i] = mat->data[i * mat->col + j];

	return LR_SUCCESS;
}




lr_error_t matrix_sum_element_cpu(Matrix* mat, f32* sum)
{
	ERROR_CHECK(!mat || !sum, LR_ERROR_NULL_POINTER, "matrix_sum_element_cpu: NULL input");
	ERROR_CHECK(!mat->data, LR_ERROR_NULL_POINTER, "matrix_sum_element_cpu: NULL data");
	*sum = 0.0f;
	u32 total = mat->row * mat->col;
	for (u32 i = 0; i < total; i++) *sum += mat->data[i];

	return LR_SUCCESS;
}



lr_error_t matrix_print_cpu(Matrix* mat)
{
	ERROR_CHECK(!mat || !mat->data, LR_ERROR_NULL_POINTER, "matrix_print_cpu: mat/data NULL");

	for (u32 i = 0; i < mat->row; i++)
		for (u32 j = 0; j < mat->col; j++)
			printf("mat[%u][%u] = %f\n", i, j, mat->data[i * mat->col + j]);

	return LR_SUCCESS;
}


lr_error_t matrix_add_element_cpu(Matrix* mat, f32 v) {

	ERROR_CHECK(!mat || !mat->data, LR_ERROR_NULL_POINTER, "matrix_print_cpu: mat/data NULL");

	for (u32 i = 0;i < mat->row * mat->col;i++) {
		mat->data[i] += v;
	}
	return LR_SUCCESS;
}
