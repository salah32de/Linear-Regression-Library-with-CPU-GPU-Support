#ifndef MATRIX_H
#define MATRIX_H

#include "matrix_cuda.h"
#include "matrix_cpu.h"
#include "Header.h"
#include "error.h"





lr_error_t matrix_create(u32 row, u32 col, execution_mode mode, Matrix * *out_mat);
lr_error_t matrix_free(Matrix * mat, execution_mode mode);

lr_error_t copy_matrix_to_gpu(Matrix * h_mat, Matrix * *d_mat);
lr_error_t copy_matrix_to_cpu(Matrix * d_mat, Matrix * *h_mat);

lr_error_t matrix_fill_value(Matrix * mat, f32 v, execution_mode mode);
lr_error_t matrix_fill_randomize(Matrix * mat, execution_mode mode);

lr_error_t matrix_copy(Matrix * mat, execution_mode mode, Matrix * *out_copy);
lr_error_t matrix_copy_matrix(Matrix * src, Matrix * dst, execution_mode mode);


lr_error_t matrix_mult(Matrix * a, Matrix * b, Matrix * re, execution_mode mode);
lr_error_t matrix_add(Matrix * a, Matrix * b, Matrix * re, execution_mode mode);

lr_error_t matrix_minus(Matrix * a, Matrix * b, Matrix * re, execution_mode mode);
lr_error_t matrix_mult_element(Matrix * a, f32 v, Matrix * re, execution_mode mode);

lr_error_t matrix_add_element_forMatrix(Matrix * mat, f32 v, execution_mode mode);
lr_error_t matrix_transpose(Matrix * mat, Matrix * re, execution_mode mode);

lr_error_t matrix_print(Matrix * mat, execution_mode mode);
lr_error_t matrix_sum_element(Matrix * mat, f32 * sum, execution_mode mode);
lr_error_t matrix_get_value(Matrix * mat, u32 row, u32 col, f32 * value, execution_mode mode);


void test_matrix();


#endif // !MATRIX_H
