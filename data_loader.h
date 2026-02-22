#ifndef data_loader_h
#define data_loader_h


#include "matrix.h"
#include <stdio.h>


typedef struct {

	FILE* file;
	char* file_name;

	u32 total_samples;
	u32 input_dim;
	u32 output_dim;


	u32 batch_size;
	u32 corrent_index;

	char line_buffer[4096];

	f32* min_per_features;
	f32* max_per_features;	


	f32* min_per_output;
	f32* max_per_output;


}Data_loader;



Data_loader* data_loader_create(const char* file_name, u32 batch_size, u32 input_dim, u32 output_dim, u32 total_samples);

void data_loader_free(Data_loader* loader);

b32 data_loader_reset(Data_loader* loader);

b32 data_loader_next_batch(Data_loader* loader, Matrix* X, Matrix* Y);

b32 min_max_scaler(Data_loader* loader,Matrix* X,Matrix* Y);




#endif