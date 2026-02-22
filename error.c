#include "error.h"
#include <string.h>
#include <stdio.h>


static error_handler_t last_error = {
	.code = LR_SUCCESS,
	.message = "",
	.file = "",
	.func = "",
	.line = 0
};

void error_handler_init(void) {
	memset(&last_error, 0, sizeof(error_handler_t));
}

void error_handler_set_last(lr_error_t code, const char* msg,const char* file, const char* func, u32 line) {
	last_error.code = code;
	strncpy_s(last_error.message, sizeof(last_error.message) - 1, msg, _TRUNCATE);
	last_error.file = file;
	last_error.func = func;
	last_error.line = line;
	last_error.context[0] = '\0';
}

void error_handler_add_context(const char* ctx,const char* file,const char* func,u32 line)
{
	if (ctx)
	{
		strncpy_s(last_error.context,sizeof(last_error.context) - 1, ctx, _TRUNCATE);

		last_error.context[sizeof(last_error.context) - 1] = '\0';
	}

	last_error.file = file;
	last_error.func = func;
	last_error.line = line;
}


lr_error_t error_handler_get_last(error_handler_t* out_error) {
	if (out_error) {
		*out_error = last_error;
	}
	return last_error.code;
}

const char* error_message(lr_error_t code) {
	switch (code)
	{
	case LR_SUCCESS: return "Success";

	case LR_ERROR_UNKNOWN: return "Unknown error occurred";
	case LR_ERROR_NULL_POINTER: return "Null pointer provided";
	case LR_ERROR_INVALID_PARAMETER: return "Invalid parameter passed";
	case LR_ERROR_NOT_IMPLEMENTED: return "Feature not implemented";

	case LR_ERROR_MEMORY_ALLOCATION: return "Memory allocation failed";
	case LR_ERROR_MEMORY_COPY: return "Memory copy failed";
	case LR_ERROR_MEMORY_FREE: return "Memory free failed";

	case LR_ERROR_FILE_IO: return "File I/O error";
	case LR_ERROR_FILE_NOT_FOUND: return "File not found";
	case LR_ERROR_FILE_CORRUPTED: return "File corrupted";

	case LR_ERROR_CUDA_RUNTIME: return "CUDA runtime error";
	case LR_ERROR_CUDA_KERNEL: return "CUDA kernel launch failed";
	case LR_ERROR_CUDA_OUT_OF_MEMORY: return "CUDA out of memory";
	case LR_ERROR_CUDA_ERROR: return "Failed in work cuda";

	case LR_ERROR_MATRIX_NULL: return "Matrix pointer is NULL";
	case LR_ERROR_MATRIX_DIMENSION_MISMATCH: return "Matrix dimensions mismatch";
	case LR_ERROR_MATRIX_NOT_SQUARE: return "Matrix is not square";
	case LR_ERROR_MATRIX_SINGULAR: return "Matrix is singular";
	case LR_ERROR_MATRIX_MEMORY: return "Matrix memory error";

	case LR_ERROR_MODEL_NOT_INITIALIZED: return "Model not initialized";
	case LR_ERROR_MODEL_INVALID_STATE: return "Model invalid state";
	case LR_ERROR_MODEL_TRAINING_FAILED: return "Model training failed";

	case LR_ERROR_DATA_LOADER_EOF: return "End of dataset reached";
	case LR_ERROR_DATA_LOADER_INVALID_FORMAT: return "Invalid dataset format";
	case LR_ERROR_DATA_LOADER_BATCH_EXCEEDED: return "Batch size exceeded";

	case LR_ERROR_NUMERICAL_OVERFLOW: return "Numerical overflow";
	case LR_ERROR_DIVISION_BY_ZERO: return "Division by zero";

	default: return "Unrecognized error code";
	}
}

void lr_print_last_error(void) {
	error_handler_t err;
	lr_error_t code = error_handler_get_last(&err);

	if (code == LR_SUCCESS)
	{
		printf("No error occurred.\n");
		return;
	}

	printf("\n=====================================\n");
	printf("LAST ERROR DETAILS\n");
	printf("Code     : %d (%s)\n", err.code, error_message(err.code));
	printf("Message  : %s\n", err.message);

	if (err.context[0] != '\0')
		printf("Context  : %s\n", err.context);

	printf("File     : %s\n", err.file);
	printf("Function : %s\n", err.func);
	printf("Line     : %u\n", err.line);
	printf("=====================================\n");
}