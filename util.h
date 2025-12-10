#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

unsigned char* construct_request(uint8_t opType, uint32_t detectFileSize,
        unsigned char* detectFileData, uint32_t replaceFileSize,
        unsigned char* replaceFileData, size_t* requestSize);

unsigned char* get_file_data1(FILE* file, size_t* fileSize);
