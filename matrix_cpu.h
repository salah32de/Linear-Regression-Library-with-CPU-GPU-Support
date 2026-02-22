#ifndef matrix_cpu_H
#define matrix_cpu_H

#include "Header.h"
#include "error.h"



lr_error_t matrix_create_cpu(Matrix** re, u32 row, u32 col);

lr_error_t matrix_free_cpu(Matrix* mat);

lr_error_t matrix_fill_value_cpu(Matrix* mat, f32 v);
lr_error_t matrix_fill_randomize_cpu(Matrix* mat);
lr_error_t matrix_copy_cpu(Matrix* mat, Matrix* copy);


lr_error_t matrix_mult_cpu(Matrix* a, Matrix* b, Matrix* re);

lr_error_t matrix_add_cpu(Matrix* a, Matrix* b, Matrix* re);
lr_error_t matrix_minus_cpu(Matrix* a, Matrix* b, Matrix* re);
lr_error_t matrix_mult_element_cpu(Matrix* a, Matrix* re, f32 b);

lr_error_t matrix_transpose_cpu(Matrix* mat, Matrix* re);

lr_error_t matrix_print_cpu(Matrix* mat);

lr_error_t matrix_sum_element_cpu(Matrix* mat, f32* sum);

lr_error_t matrix_add_element_cpu(Matrix* mat, f32 v);

#endif 
