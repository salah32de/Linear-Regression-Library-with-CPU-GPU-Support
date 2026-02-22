#ifndef LOG_H
#define LOG_H

#include <stdio.h>

#define LOG_ERROR(msg) \
    fprintf(stderr, "[ERROR] %s:%s:%d: %s\n", __FILE__, __func__, __LINE__, msg)

#define LOG_WARN(msg) \
    fprintf(stderr, "[WARN] %s:%s:%d: %s\n", __FILE__, __func__, __LINE__, msg)

#define LOG_INFO(msg) \
    fprintf(stdout, "[INFO] %s:%s:%d: %s\n", __FILE__, __func__, __LINE__, msg)

#endif
