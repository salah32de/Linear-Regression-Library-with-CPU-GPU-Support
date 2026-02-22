#include "Header.h"
#include "matrix.h"
#include "LR.h"

#include <cuda_runtime.h>
#include<stdio.h>
#include<stdlib.h>



lr_error_t lr_create(RegressionModel** model, u32 n_feature, execution_mode mode) {


	ERROR_CHECK(n_feature == 0, LR_ERROR_INVALID_PARAMETER, "number feature is 0");

	(*model) = malloc(sizeof(RegressionModel));
	ERROR_CHECK(!(*model), LR_ERROR_MEMORY_ALLOCATION, "failed in create data matrix in modul");
	Matrix* mat;
	lr_error_t err = LR_SUCCESS;

	err = matrix_create(n_feature, 1, mode, &mat);


	if (err != LR_SUCCESS) {
		free((*model));
		return err;
	}

	(*model)->mat = mat;
	(*model)->bias = 0.0f;
	(*model)->n_feature = n_feature;

	return LR_SUCCESS;

}

lr_error_t lr_free(RegressionModel* lr, execution_mode mode) {
	if (!lr)return LR_SUCCESS;
	matrix_free(lr->mat, mode);

	free(lr);
	return LR_SUCCESS;
}


lr_error_t copy_lr_from_gpu_to_cpu(RegressionModel** h_copy_model, RegressionModel* d_model) {

	ERROR_CHECK(!d_model, LR_ERROR_NULL_POINTER, "model input is null");
	(*h_copy_model) = malloc(sizeof(RegressionModel));

	ERROR_CHECK(!(*h_copy_model), LR_ERROR_MEMORY_ALLOCATION, "failed in create model");

	LR_TRY(copy_matrix_to_cpu(d_model->mat, &(*h_copy_model)->mat), "failed in create matrix copy for model");

	(*h_copy_model)->bias = d_model->bias;
	(*h_copy_model)->n_feature = d_model->n_feature;

	return LR_SUCCESS;


}

lr_error_t copy_lr_from_cpu_to_gpu(RegressionModel* h_model, RegressionModel** d_copy_model) {


	ERROR_CHECK(!h_model, LR_ERROR_NULL_POINTER, "model input is null");
	(*d_copy_model) = malloc(sizeof(RegressionModel));

	ERROR_CHECK(!(*d_copy_model), LR_ERROR_MEMORY_ALLOCATION, "failed in create model");

	LR_TRY(copy_matrix_to_gpu(h_model->mat, &(*d_copy_model)->mat), "failed in create matrix copy for model");

	(*d_copy_model)->bias = h_model->bias;
	(*d_copy_model)->n_feature = h_model->n_feature;

	return LR_SUCCESS;



}


lr_error_t lr_predict(RegressionModel* lr, Matrix* X, Matrix* re, execution_mode mode) {

	ERROR_CHECK(!lr || !lr->mat || !lr->mat->data || !X || !X->data || !re || !re->data, LR_ERROR_NULL_POINTER, "input matrices is null");

	ERROR_CHECK(lr->mat->row != X->col || X->row != re->row || lr->mat->col != re->col, LR_ERROR_MATRIX_DIMENSION_MISMATCH, "dimension matrices input invalid");

	LR_TRY(matrix_mult(X, lr->mat, re, mode), "failed in compute X*W in prediction");
	LR_TRY(matrix_add_element_forMatrix(re, lr->bias, mode), "failed in compute X*W + bias , the failed in add element for matrix W*X");

	return LR_SUCCESS;
}


//the function use :: Lost = 1/N * (y_true - y_pred)^2		 'N is number of samples'

lr_error_t lr_mse_loss(Matrix* y_true, Matrix* y_pred, f32* loss, execution_mode mode) {
	ERROR_CHECK(!y_true || !y_true->data || !y_pred || !y_pred->data, LR_ERROR_NULL_POINTER, "input matrices is null");

	ERROR_CHECK(y_true->col != y_pred->col || y_true->row != y_pred->row, LR_ERROR_MATRIX_DIMENSION_MISMATCH, "dimenstion matrices input invalid in compute loss MSE");

	lr_error_t err = LR_SUCCESS;

	Matrix* mat_sub;
	err = matrix_create(y_true->row, y_true->col, mode, &mat_sub);
	if (err != LR_SUCCESS) {
		matrix_free(mat_sub,mode);
		LR_TRY(err, "failed in create matrix for calculate y_true - y_pred");

	}
	err = matrix_minus(y_true, y_pred, mat_sub, mode);
	if (err != LR_SUCCESS) {
		matrix_free(mat_sub, mode);
		LR_TRY(err, "failed in compute matrix minus matrix 'y_true - t_pred '");

	}
	
	Matrix* mat_sub_tra;
	err = matrix_create(y_true->col, y_true->row, mode, &mat_sub_tra);
	if (err != LR_SUCCESS) {
		matrix_free(mat_sub, mode);
		matrix_free(mat_sub_tra, mode);

		LR_TRY(err, "failed in create matrix for transpose maatrix");

	}

	err = matrix_transpose(mat_sub, mat_sub_tra, mode);
	if (err != LR_SUCCESS) {
		matrix_free(mat_sub, mode);
		matrix_free(mat_sub_tra, mode);

		LR_TRY(err, "failed in compute matrix transpose");
	}


	Matrix* mat_squar;
	err = matrix_create(mat_sub_tra->row, mat_sub->col,mode , &mat_squar);

	if (err != LR_SUCCESS) {
		matrix_free(mat_sub, mode);
		matrix_free(mat_sub_tra, mode);
		matrix_free(mat_squar, mode);

		LR_TRY(err, "failed in create matrix square '(y_true - t_pred)^2 '");
	}

	err = matrix_mult(mat_sub_tra, mat_sub, mat_squar,mode);

	if (err != LR_SUCCESS) {
		matrix_free(mat_sub, mode);
		matrix_free(mat_sub_tra, mode);
		matrix_free(mat_squar, mode);

		LR_TRY(err, "failed in compute matrix square '(y_true - t_pred)^2 '");

	}




	matrix_free(mat_sub,mode);
	matrix_free(mat_sub_tra,mode);

	err = matrix_get_value(mat_squar, 0, 0,loss,mode);

	if (err != LR_SUCCESS) {
		matrix_free(mat_squar, mode);

		LR_TRY(err, "failed in get value from matrix'");
	}

	matrix_free(mat_squar,mode);
	
	(*loss) /= y_true->row;

	return LR_SUCCESS;
}

lr_error_t lr_update_weight(RegressionModel* lr, RegressionModel* grad, f32 learning_rate, execution_mode mode) {

	ERROR_CHECK(!lr || !grad, LR_ERROR_NULL_POINTER, "model or gradient is null");
	ERROR_CHECK(!lr->mat || !grad->mat, LR_ERROR_NULL_POINTER, "model or gradient matrix is null");
	ERROR_CHECK(lr->n_feature != grad->n_feature, LR_ERROR_MATRIX_DIMENSION_MISMATCH,
		"feature count mismatch: lr has %u, grad has %u", lr->n_feature, grad->n_feature);

	lr_error_t err;

	lr->bias = lr->bias - learning_rate * grad->bias;

	err = matrix_mult_element(grad->mat, learning_rate, grad->mat, mode);
	if (err != LR_SUCCESS) return err;

	err = matrix_minus(lr->mat, grad->mat, lr->mat, mode);
	if (err != LR_SUCCESS) return err;

	return LR_SUCCESS;
}



//the function use : dL/d(bias)= (1/N)*ones*(WX + b - y_true)   (ones is vecture of (1,N) and all value is 1)
//					 dL/dw= (1/N)*X*(WX + b -y_true)
lr_error_t lr_compute_gradient(Matrix* X, Matrix* y_true, RegressionModel* lr,
	RegressionModel* grad, execution_mode mode) {

	ERROR_CHECK(!X || !y_true || !lr || !grad, LR_ERROR_NULL_POINTER,
		"null pointer input");
	ERROR_CHECK(!X->data || !y_true->data || !lr->mat || !lr->mat->data || !grad->mat || !grad->mat->data,
		LR_ERROR_NULL_POINTER, "matrix data is null");

	ERROR_CHECK(X->row != y_true->row, LR_ERROR_MATRIX_DIMENSION_MISMATCH,
		"X rows (%u) must equal y_true rows (%u)", X->row, y_true->row);
	ERROR_CHECK(y_true->col != 1, LR_ERROR_MATRIX_DIMENSION_MISMATCH,
		"y_true must be column vector (got %u columns)", y_true->col);
	ERROR_CHECK(lr->mat->row != X->col, LR_ERROR_MATRIX_DIMENSION_MISMATCH,
		"weights rows (%u) must equal X columns (%u)", lr->mat->row, X->col);
	ERROR_CHECK(lr->mat->col != 1, LR_ERROR_MATRIX_DIMENSION_MISMATCH,
		"weights must be column vector (got %u columns)", lr->mat->col);
	ERROR_CHECK(grad->mat->row != lr->mat->row || grad->mat->col != lr->mat->col,
		LR_ERROR_MATRIX_DIMENSION_MISMATCH,
		"gradient matrix dimensions must match weights matrix");

	lr_error_t err = LR_SUCCESS;
	Matrix* y_pred = NULL, * error = NULL, * X_tra = NULL;
	f32 sum_error = 0.0f;
	u32 m = X->row; 

	err = matrix_create(m, 1, mode, &y_pred);
	if (err != LR_SUCCESS) goto cleanup;

	err = lr_predict(lr, X, y_pred, mode);
	if (err != LR_SUCCESS) goto cleanup;

	err = matrix_create(m, 1, mode, &error);
	if (err != LR_SUCCESS) goto cleanup;

	err = matrix_minus(y_pred, y_true, error, mode);
	if (err != LR_SUCCESS) goto cleanup;

	err = matrix_sum_element(error, &sum_error, mode);
	if (err != LR_SUCCESS) goto cleanup;
	grad->bias = sum_error / m;

	err = matrix_create(X->col, X->row, mode, &X_tra);
	if (err != LR_SUCCESS) goto cleanup;

	err = matrix_transpose(X, X_tra, mode);
	if (err != LR_SUCCESS) goto cleanup;

	err = matrix_mult(X_tra, error, grad->mat, mode);
	if (err != LR_SUCCESS) goto cleanup;

	err = matrix_mult_element(grad->mat, 1.0f / m, grad->mat, mode);

cleanup:
	if (y_pred) matrix_free(y_pred, mode);
	if (error) matrix_free(error, mode);
	if (X_tra) matrix_free(X_tra, mode);

	return err;
}

lr_error_t lr_train(RegressionModel* model, Matrix* X, Matrix* Y, u32 iteration, f32 learning_rate, execution_mode mode) {

	ERROR_CHECK(!model, LR_ERROR_NULL_POINTER, "model is null");
	ERROR_CHECK(!X, LR_ERROR_NULL_POINTER, "X matrix is null");
	ERROR_CHECK(!Y, LR_ERROR_NULL_POINTER, "Y matrix is null");
	ERROR_CHECK(!model->mat, LR_ERROR_NULL_POINTER, "model weights matrix is null");
	ERROR_CHECK(X->row != Y->row, LR_ERROR_MATRIX_DIMENSION_MISMATCH,
		"X and Y row count mismatch: X rows=%u, Y rows=%u", X->row, Y->row);
	ERROR_CHECK(Y->col != 1, LR_ERROR_MATRIX_DIMENSION_MISMATCH,
		"Y must be column vector, got %u columns", Y->col);
	ERROR_CHECK(model->mat->row != X->col, LR_ERROR_MATRIX_DIMENSION_MISMATCH,
		"weights rows (%u) must equal X columns (%u)", model->mat->row, X->col);
	ERROR_CHECK(model->mat->col != 1, LR_ERROR_MATRIX_DIMENSION_MISMATCH,
		"weights must be column vector, got %u columns", model->mat->col);

	lr_error_t err = LR_SUCCESS;
	RegressionModel* grad = NULL;

	err = lr_create(&grad, model->n_feature, mode);
	if (err != LR_SUCCESS) return err;

	for (u32 i = 0; i < iteration; i++) {
		err = lr_compute_gradient(X, Y, model, grad, mode);
		if (err != LR_SUCCESS) goto cleanup;


		err = lr_update_weight(model, grad, learning_rate, mode);
		if (err != LR_SUCCESS) goto cleanup;

		if ((i + 1) % 100 == 0) {
			f32 loss;
			Matrix* y_pred = NULL;
			err = matrix_create(Y->row, 1, mode, &y_pred);
			if (err == LR_SUCCESS) {
				err = lr_predict(model, X, y_pred, mode);
				if (err == LR_SUCCESS) {
					err = lr_mse_loss(Y, y_pred, &loss, mode);
					if (err == LR_SUCCESS) {
						printf("Iteration %u: loss = %f\n", i + 1, loss);
					}
				}
				matrix_free(y_pred, mode);
			}
			err = LR_SUCCESS;
		}
	}

cleanup:
	if (grad) lr_free(grad, mode);
	return err;
}



lr_error_t lr_print(RegressionModel* model, execution_mode mode) {
	ERROR_CHECK(!model, LR_ERROR_NULL_POINTER, "model is null");
	ERROR_CHECK(!model->mat, LR_ERROR_NULL_POINTER, "model weights matrix is null");

	printf("Model: bias = %f\n number of features = %u\n", model->bias, model->n_feature);
	return matrix_print(model->mat, mode);

}




lr_error_t lr_copy(RegressionModel* src, RegressionModel* dst) {
	ERROR_CHECK(!src || !dst, LR_ERROR_NULL_POINTER, "src or dst model is null");
	ERROR_CHECK(!src->mat || !dst->mat, LR_ERROR_NULL_POINTER, "src or dst matrix is null");
	ERROR_CHECK(src->n_feature != dst->n_feature, LR_ERROR_MATRIX_DIMENSION_MISMATCH,
		"feature count mismatch: src has %u, dst has %u", src->n_feature, dst->n_feature);

	lr_error_t err = LR_SUCCESS;
	Matrix* temp = NULL;


	dst->bias = src->bias;
	dst->n_feature = src->n_feature;


	if (src->mat->in_vram == dst->mat->in_vram) {
		err = matrix_copy_matrix(src->mat, dst->mat, src->mat->in_vram);
	}
	else if (src->mat->in_vram) {
		err = copy_matrix_to_cpu(src->mat, &temp);
		if (err != LR_SUCCESS) return err;
		err = matrix_copy_matrix(temp, dst->mat, EXECUTION_CPU);
		matrix_free(temp, EXECUTION_CPU);
	}
	else {
		err = copy_matrix_to_gpu(src->mat, &temp);
		if (err != LR_SUCCESS) return err;
		err = matrix_copy_matrix(temp, dst->mat, EXECUTION_GPU);
		matrix_free(temp, EXECUTION_GPU);
	}

	return err;
}