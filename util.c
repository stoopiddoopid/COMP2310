#include "util.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

const int sizeOfInt32 = 4; // size to be used for copying memory to uint32_t
const int initialBufferSizee = 4096; // buffer is set to this initially
const uint32_t expectedPrefix = 0x23107231; // from the communication protcol

/* construct_request()
 * --------------------
 * Constructs the request to be sent to be sent to and from the client and
 * server according to the pre defined communication protocol.
 *
 * opType: stores the opType from the request
 * detectFileSize: stores the size of the detection image
 * detectFileData: stores the data from the detect image
 * replaceFileSize: stores the size of the replacement image
 * replaceFileData: stores the data from the replacement image
 * requestSizeL stores the size of the request constructed
 *
 * Returns: the constructed request
 *
 *  */
unsigned char* construct_request(uint8_t opType, uint32_t detectFileSize,
        unsigned char* detectFileData, uint32_t replaceFileSize,
        unsigned char* replaceFileData, size_t* requestSize)
{
    uint32_t prefix = expectedPrefix;

    uint32_t totalSize = sizeOfInt32 + 1 + sizeOfInt32 + sizeOfInt32
            + (size_t)replaceFileSize + (size_t)detectFileSize;
    if (!replaceFileSize) {
        totalSize -= sizeOfInt32;
    }
    *requestSize = (size_t)totalSize;

    unsigned char* request = (unsigned char*)malloc(totalSize);
    unsigned char* cursor = request;

    memcpy(cursor, &prefix, sizeOfInt32);
    cursor += sizeOfInt32;

    memcpy(cursor, &opType, 1);
    cursor += 1;

    memcpy(cursor, &detectFileSize, sizeOfInt32);
    cursor += sizeOfInt32;

    memcpy(cursor, detectFileData, detectFileSize);
    cursor += detectFileSize;

    if (replaceFileSize) {
        memcpy(cursor, &replaceFileSize, sizeOfInt32);
        cursor += sizeOfInt32;
        memcpy(cursor, replaceFileData, replaceFileSize);
        cursor += replaceFileSize;
    }
    return request;
}

/* get_file_data()
 * ----------------
 *  Extracts the data stored in a given file
 *
 *  file: the file containing the response from the server
 *  fileSize: the size of the file (size of the response from the server
 *
 *  Returns: the buffer that holds all the data returned from the server
 *
 *  Errors: handles any errors that occur when reading or due to null structures
 *
 * */
unsigned char* get_file_data1(FILE* file, size_t* fileSize)
{
    size_t bufferSize
            = initialBufferSizee; // the size of the buffer used to store data
    unsigned char* buffer
            = NULL; // this is where the data from file will be stored
    size_t totalRead = 0; // number of bytes read into the buffer

    while (1) {
        // giving the buffer more memory
        unsigned char* temp = realloc(buffer, totalRead + bufferSize);
        if (!temp) {
            perror("problem allocating memory\n");
        }
        buffer = temp;
        size_t bytesRead = fread(buffer + totalRead, 1, bufferSize, file);
        totalRead += bytesRead;

        if (bytesRead < bufferSize) {
            if (feof(file)) {
                break;
            }
            if (ferror(file)) {
                perror("error while reading file");
            }
        }
    }
    *fileSize = totalRead;
    return buffer;
}
