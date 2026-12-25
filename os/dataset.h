#ifndef IRIS_OS_DATASET_H
#define IRIS_OS_DATASET_H

#include <stdint.h>

int dataset_init(void);
uint32_t dataset_count(void);
uint32_t dataset_size(void);
int dataset_sentence(uint32_t index, char *out, uint32_t capacity);

#endif
