#include "dataset.h"
#include "dataset_config.h"

extern const uint8_t iris_dataset_compressed[];
extern const uint8_t iris_dataset_compressed_end[];

static uint8_t raw_data[IRIS_DATASET_RAW_SIZE];
static uint32_t sentence_count;
static int ready;

static uint32_t read32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int decompress(const uint8_t *source, uint32_t source_size,
                      uint8_t *destination, uint32_t destination_size) {
    uint32_t ip = 0;
    uint32_t op = 0;
    while (ip < source_size) {
        uint8_t token = source[ip++];
        uint32_t literals = token >> 4;
        uint32_t offset;
        uint32_t match;
        if (literals == 15) {
            uint8_t value;
            do {
                if (ip >= source_size) return -1;
                value = source[ip++];
                if (literals > 0xffffffffu - value) return -1;
                literals += value;
            } while (value == 255);
        }
        if (literals > source_size - ip || literals > destination_size - op) return -1;
        while (literals-- != 0) destination[op++] = source[ip++];
        if (ip == source_size) break;
        if (source_size - ip < 2) return -1;
        offset = (uint32_t)source[ip] | ((uint32_t)source[ip + 1] << 8);
        ip += 2;
        match = (token & 15) + 4;
        if ((token & 15) == 15) {
            uint8_t value;
            do {
                if (ip >= source_size) return -1;
                value = source[ip++];
                if (match > 0xffffffffu - value) return -1;
                match += value;
            } while (value == 255);
        }
        if (offset == 0 || offset > op || match > destination_size - op) return -1;
        while (match-- != 0) {
            destination[op] = destination[op - offset];
            ++op;
        }
    }
    return op == destination_size ? 0 : -1;
}

int dataset_init(void) {
    uint32_t compressed_size = (uint32_t)(iris_dataset_compressed_end - iris_dataset_compressed);
    uint32_t i;
    ready = 0;
    sentence_count = 0;
    if (compressed_size == 0 || IRIS_DATASET_RAW_SIZE <= 16) return -1;
    if (decompress(iris_dataset_compressed, compressed_size, raw_data, IRIS_DATASET_RAW_SIZE) != 0)
        return -1;
    for (i = 0; i < 8; ++i) {
        if (raw_data[i] != (uint8_t)"IRISDATA"[i]) return -1;
    }
    sentence_count = read32(raw_data + 8);
    if (sentence_count != IRIS_DATASET_COUNT || read32(raw_data + 12) != IRIS_DATASET_RAW_SIZE - 16)
        return -1;
    ready = 1;
    return 0;
}

uint32_t dataset_count(void) {
    return ready ? sentence_count : 0;
}

uint32_t dataset_size(void) {
    return ready ? IRIS_DATASET_RAW_SIZE : 0;
}

int dataset_sentence(uint32_t index, char *out, uint32_t capacity) {
    uint32_t current = 0;
    uint32_t position = 16;
    uint32_t length = 0;
    if (!ready || index >= sentence_count || out == 0 || capacity == 0) return -1;
    while (current < index) {
        while (position < IRIS_DATASET_RAW_SIZE && raw_data[position] != 0) ++position;
        if (position >= IRIS_DATASET_RAW_SIZE) return -1;
        ++position;
        ++current;
    }
    while (position < IRIS_DATASET_RAW_SIZE && raw_data[position] != 0) {
        if (length + 1 < capacity) out[length] = (char)raw_data[position];
        ++length;
        ++position;
    }
    if (length >= capacity) length = capacity - 1;
    out[length] = 0;
    return (int)length;
}
