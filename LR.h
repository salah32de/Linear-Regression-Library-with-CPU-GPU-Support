	#ifndef MODEL_H
	#define MODEL_H

	#include "matrix.h"
	#include "Header.h"



	typedef struct {
		Matrix* mat;
		f32 bias;
		u32 n_feature;
	}RegressionModel;


	lr_error_t lr_create(RegressionModel** model,u32 n_feature,execution_mode mode);

	lr_error_t lr_free(RegressionModel* lr, execution_mode mode);

	lr_error_t copy_lr_from_gpu_to_cpu(RegressionModel** h_copy_model,RegressionModel* d_model);
	lr_error_t copy_lr_from_cpu_to_gpu(RegressionModel* h_model, RegressionModel** d_copy_model);


	lr_error_t lr_predict(RegressionModel* lr, Matrix* X,Matrix* re, execution_mode mode);


	lr_error_t lr_mse_loss(Matrix* y_true, Matrix* y_pred,f32* loss, execution_mode mode);


	lr_error_t lr_compute_gradient(Matrix* X, Matrix* y_true, RegressionModel* lr,RegressionModel* grad, execution_mode mode);

	lr_error_t lr_update_weight(RegressionModel* lr, RegressionModel* grad, f32 learning_rate,execution_mode mode);

	lr_error_t lr_train(RegressionModel* model,Matrix* X, Matrix* Y,u32 iteration,f32 learning_rate, execution_mode mode);

	lr_error_t lr_copy_lr(RegressionModel* src, RegressionModel* dst);

	lr_error_t lr_print(RegressionModel* model, execution_mode mode);
	void test_model_linear_regression();

	#endif // !MODEL.H
	