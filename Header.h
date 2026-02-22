#ifndef Header_h
#define Header_h

#include<stdint.h>


typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;

typedef int8_t i8;
typedef int16_t i16;
typedef int32_t i32;
typedef int64_t i64;

typedef float f32;
typedef double f64;

typedef int32_t	b32;

#define TRUE 1
#define FALSE 0


typedef struct {
	u32 row;
	u32 col;
	f32* data;
    b32 in_vram;
}Matrix;

typedef enum {
	EXECUTION_CPU,
	EXECUTION_GPU,
}execution_mode;

	
#include "error.h"



#endif	