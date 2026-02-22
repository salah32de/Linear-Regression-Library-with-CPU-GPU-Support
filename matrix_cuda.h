
#ifndef matrix_cuda_h
#define matrix_cuda_h

#include "Header.h"
#include "Header.h"
#include "error.h"
#ifdef __cplusplus
extern "C" {
#endif


	


	lr_error_t matrix_create_cuda(u32 row, u32 col, Matrix **out_mat);

	lr_error_t matrix_free_cuda(Matrix * mat);

	lr_error_t copy_matrix_to_gpu_(Matrix * h_mat, Matrix * *d_mat);
	lr_error_t copy_matrix_to_cpu_(Matrix * d_mat, Matrix * *h_mat);

	lr_error_t matrix_fill_value_cuda(Matrix * mat, f32 v);
	lr_error_t matrix_fill_randomize_cuda(Matrix * mat);


	lr_error_t matrix_copy_cuda(Matrix * src, Matrix * dst);

	lr_error_t matrix_mult_cuda(Matrix * a, Matrix * b, Matrix * re);
	lr_error_t matrix_add_cuda(Matrix * a, Matrix * b, Matrix * re);
	lr_error_t matrix_minus_cuda(Matrix * a, Matrix * b, Matrix * re);

	lr_error_t matrix_mult_element_cuda(Matrix * a, Matrix * re, f32 v);

	lr_error_t matrix_transpose_cuda(Matrix * mat, Matrix * re);

	lr_error_t matrix_print_cuda(Matrix * mat);
	lr_error_t matrix_sum_element_cuda(Matrix * mat, f32 * sum);
	lr_error_t matrix_add_element_forMatrix_cuda(Matrix * mat, f32 v);
	lr_error_t matrix_get_value_cuda(Matrix * mat, u32 row, u32 col, f32 * value);




	//Matrix* matrix_create_cuda(u32 row, u32 col);
	//b32 matrix_free_cuda(Matrix* d_mat);


	//Matrix* copy_matrix_to_gpu_(Matrix* h_mat);
	//Matrix* copy_matrix_to_cpu_(Matrix* h_mat);


	//void matrix_fill_value_cuda(Matrix* d_mat, f32 v);
	//b32 matrix_fill_randomize_cuda(Matrix* d_mat);
	//void matrix_copy_cuda(Matrix* d_mat,Matrix* d_copy, u32 row, u32 col);


	//void matrix_mult_cuda(Matrix* a, Matrix* b,Matrix* re, u32 row_re, u32 col_re);

	//void matrix_add_cuda(Matrix* a, Matrix* b,Matrix* re,u32 row,u32 col);
	//void matrix_minus_cuda(Matrix* a, Matrix* b,Matrix* re, u32 row, u32 col);
	//void matrix_mult_element_cuda(Matrix* a,Matrix* re, f32 b, u32 row, u32 col);

	//void matrix_transpose_cuda(Matrix* mat,Matrix* re, u32 row, u32 col);

	//void matrix_print_cuda(Matrix* mat);

	//void matrix_sum_element_cuda(Matrix* mat, f32* sum, u32 row, u32 col);

	//void matrix_add_element_forMatrix_cuda(Matrix* d_mat,u32 row,u32 col, f32 v);

	//void matrix_get_value_cuda(Matrix* mat, u32 row_index, u32 col_index,f32* value);
	//void matrix_copy_matrix_cuda(Matrix* mat, Matrix* copy, u32 row, u32 col);

#ifdef __cplusplus
}
#endif

#endif	