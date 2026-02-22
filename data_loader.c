#include<stdio.h>

#include <stdlib.h>
#include <string.h>

#include "data_loader.h"
#include "matrix_cpu.h"
#include <float.h>
#include "log.h"

b32 min_max_scaler(Data_loader* loader,Matrix* X,Matrix* Y) {

	if (!X || !X->data) {
		LOG_ERROR("the input is invalid");
		return FALSE;
	}
	
	
	
	for (u32 i = 0;i < X->row;i++) {
		for (u32 j = 0;j < X->col;j++) {
			f32 denom = (loader->max_per_features[j] - loader->min_per_features[j]);
			if (denom != 0) {
				X->data[i * X->col + j] = (X->data[i * X->col + j] - loader->min_per_features[j])	/denom ;

			}
			else {
				X->data[i * X->col + j] = 0.0f;

			}
		
		}
	}
	for (u32 i = 0;i < Y->row;i++) {
		for (u32 j = 0;j < Y->col;j++) {
			f32 denom = (loader->max_per_output[j] - loader->min_per_output[j]);
			if (denom != 0) {
				Y->data[i * Y->col + j] = (Y->data[i * Y->col + j] - loader->min_per_output[j]) / denom;

			}
			else {
				Y->data[i * Y->col + j] = 0.0f;

			}

		}
	}


	return TRUE;



}

b32 find_max_min_per_features(Data_loader* loader) {

	loader->max_per_features = malloc(sizeof(f32) * loader->input_dim);
	loader->min_per_features = malloc(sizeof(f32) * loader->input_dim);

	loader->max_per_output = malloc(sizeof(f32) * loader->output_dim);
	loader->min_per_output = malloc(sizeof(f32) * loader->output_dim);

	for (u32 j = 0; j < loader->input_dim; j++) {
		loader->min_per_features[j] = FLT_MAX;    
		loader->max_per_features[j] = -FLT_MAX;    

		
	}

	for (u32 j = 0; j < loader->output_dim; j++) {

		loader->min_per_output[j] = FLT_MAX;
		loader->max_per_output[j] = -FLT_MAX;

	}
	Matrix* x;
	matrix_create(loader->batch_size, loader->input_dim,EXECUTION_CPU,&x);

	Matrix* y;
	matrix_create(loader->batch_size, loader->output_dim,EXECUTION_CPU,&y);

	u32 count = 0;

	while (count < loader->total_samples) {

		data_loader_next_batch(loader, x, y);

		for (u32 i = 0;i < x->row;i++) {
			for (u32 j = 0;j < x->col;j++) {
				if (loader->max_per_features[j] < x->data[i * x->col + j]) {
					loader->max_per_features[j] = x->data[i * x->col + j];
				}
				if (loader->min_per_features[j] > x->data[i * x->col + j]) {
					loader->min_per_features[j] = x->data[i * x->col + j];
				}
			}
		}
		for (u32 i = 0;i < y->row;i++) {
			for (u32 j = 0;j < y->col;j++) {
				if (loader->max_per_output[j] < y->data[i * y->col + j]) {
					loader->max_per_output[j] = y->data[i * y->col + j];
				}
				if (loader->min_per_output[j] > y->data[i * y->col + j]) {
					loader->min_per_output[j] = y->data[i * y->col + j];
				}
			}
		}

		count += x->row;
	}

		
	matrix_free_cpu(x);
	matrix_free_cpu(y);
	return TRUE;
}

static b32 parse_csv_line(char* line, f32* X_out, f32* y_out, u32 input_dim, u32 output_dim) {
	if (!line || line[0] == '\0' || line[0] == '\n' || line[0] == '\r')
		return FALSE;


	line[strcspn(line, "\r\n")] = 0;

	if (strlen(line) == 0)
		return FALSE;

	char* token;
	char* next_token = NULL;

	token = strtok_s(line, ",", &next_token);

	if (!token) {
		LOG_ERROR("No tokens found in line");
		return FALSE;
	}

	for (u32 i = 0; i < input_dim; i++) {
		if (!token) {
			LOG_ERROR("Not enough values for X (expected %u, got %u)", input_dim, i);
			return FALSE;
		}

		X_out[i] = (f32)strtod(token, NULL);

		token = strtok_s(NULL, ",", &next_token);
	}
	if (y_out) {

		for (u32 i = 0; i < output_dim; i++) {
			if (!token) {
				LOG_ERROR("Not enough values for y (expected %u, got %u)", output_dim, i);
				return FALSE;
			}

			y_out[i] = (f32)strtod(token, NULL);

			if (i < output_dim - 1) {
				token = strtok_s(NULL, ",", &next_token);
			}
		}
	}

	return TRUE;
}


Data_loader* data_loader_create(const char* file_name, u32 batch_size, u32 input_dim, u32 output_dim, u32 total_samples) {

	Data_loader* loader = malloc(sizeof(Data_loader));

	if (!loader) {
		LOG_ERROR("failed in create loader ");
		return NULL;
	}

	fopen_s(&loader->file, file_name, "r");

	if (!loader->file) {
		LOG_ERROR("failed in open file  '%s' ", file_name);
		free(loader);

		return NULL;
	}

	loader->batch_size = batch_size;
	loader->input_dim = input_dim;
	loader->output_dim = output_dim;
	loader->file_name = file_name;
	loader->total_samples = total_samples;

	loader->corrent_index = 0;


	fgets(loader->line_buffer, sizeof(loader->line_buffer), loader->file);

	find_max_min_per_features(loader);
	data_loader_reset(loader);

	return loader;

}

void data_loader_free(Data_loader* loader) {

	if (!loader) return;

	if (loader->file)
		fclose(loader->file);
	if (loader->max_per_features)
		free(loader->max_per_features);
	
	if (loader->min_per_features)
		free(loader->min_per_features);

	if (loader->min_per_output)
		free(loader->min_per_output);

	if (loader->max_per_output)
		free(loader->max_per_output);

	

	free(loader);


}

b32 data_loader_reset(Data_loader* loader) {

	if (!loader) {
		return FALSE;
	}

	fclose(loader->file);

	fopen_s(&loader->file, loader->file_name, "r");
	loader->corrent_index = 0;

	fgets(loader->line_buffer, sizeof(loader->line_buffer), loader->file);


	return TRUE;

}




b32 data_loader_next_batch(Data_loader* loader, Matrix* X, Matrix* Y) {

	if (!loader || !loader->file || !X || !Y) {

		LOG_ERROR("the input is invalid");
		return FALSE;
	}

	u32 count = 0;

	while (count < loader->batch_size) {
		if (!fgets(loader->line_buffer, sizeof(loader->line_buffer), loader->file)) {
			break;
		}


		loader->line_buffer[strcspn(loader->line_buffer, "\r\n")] = 0;

		if (loader->line_buffer[0] == '\0')
			continue;

		parse_csv_line(
			loader->line_buffer,
			&X->data[count * loader->input_dim],
			&Y->data[count * loader->output_dim],
			loader->input_dim,
			loader->output_dim
		);

		count++;
		loader->corrent_index++;


	}

	if (count == 0) {
		return FALSE;
	}
	X->row = count;
	Y->row = count;
	return TRUE;
}


