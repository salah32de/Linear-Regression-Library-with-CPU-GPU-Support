#ifndef error_h
#define error_h

#include <stdio.h>
#include <stdlib.h>
#include "Header.h"

#ifdef __cplusplus
extern "C" {


#endif
	typedef enum {
		LR_SUCCESS = 0,
		LR_ERROR_UNKNOWN,
		LR_ERROR_NULL_POINTER,
		LR_ERROR_INVALID_PARAMETER,
		LR_ERROR_NOT_IMPLEMENTED,
		LR_ERROR_MEMORY_ALLOCATION,
		LR_ERROR_MEMORY_COPY,
		LR_ERROR_MEMORY_FREE,
		LR_ERROR_FILE_IO,
		LR_ERROR_FILE_NOT_FOUND,
		LR_ERROR_FILE_CORRUPTED,
		LR_ERROR_CUDA_RUNTIME,
		LR_ERROR_CUDA_KERNEL,
		LR_ERROR_CUDA_OUT_OF_MEMORY,
		LR_ERROR_CUDA_ERROR,
		LR_ERROR_MATRIX_NULL,
		LR_ERROR_MATRIX_DIMENSION_MISMATCH,
		LR_ERROR_MATRIX_NOT_SQUARE,
		LR_ERROR_MATRIX_SINGULAR,
		LR_ERROR_MATRIX_MEMORY,
		LR_ERROR_MODEL_NOT_INITIALIZED,
		LR_ERROR_MODEL_INVALID_STATE,
		LR_ERROR_MODEL_TRAINING_FAILED,
		LR_ERROR_DATA_LOADER_EOF,
		LR_ERROR_DATA_LOADER_INVALID_FORMAT,
		LR_ERROR_DATA_LOADER_BATCH_EXCEEDED,
		LR_ERROR_NUMERICAL_OVERFLOW,
		LR_ERROR_DIVISION_BY_ZERO
	} lr_error_t;

	typedef struct error_handler {
		char message[256];
		char context[256];
		lr_error_t code;
		const char* file;
		const char* func;
		u32 line;
	} error_handler_t;


#define ERROR_CHECK(expr, error_code, message) \
    do { \
        if (expr) { \
            error_handler_set_last(error_code, message, __FILE__, __func__, __LINE__); \
            return error_code; \
        } \
    } while(0)

#define CHECK_CUDA(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            error_handler_set_last(LR_ERROR_CUDA_ERROR, cudaGetErrorString(err), \
                                  __FILE__, __func__, __LINE__); \
            return LR_ERROR_CUDA_ERROR; \
        } \
    } while(0)

#define LR_TRY(call, ctx_msg) \
    do { \
        lr_error_t error = (call); \
        if (error != LR_SUCCESS) { \
            error_handler_add_context(ctx_msg, __FILE__, __func__, __LINE__); \
            return error; \
        } \
    } while(0)

	void error_handler_init(void);
	lr_error_t error_handler_get_last(error_handler_t* out_error);
	void error_handler_set_last(lr_error_t code, const char* msg, const char* file, const char* func, u32 line);	
	void error_handler_add_context(const char* ctx, const char* file, const char* func, u32 line);
	const char* error_message(lr_error_t code);
	void lr_print_last_error();

#ifdef __cplusplus
}
#endif
#endif
