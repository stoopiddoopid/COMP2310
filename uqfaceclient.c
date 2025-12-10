#include <stdio.h>
#include <stdbool.h>
#include <ctype.h>
#include <string.h>
#include <unistd.h>
#include <stdlib.h>
#include <netdb.h>
#include <inttypes.h>
#include <stdint.h>
#include "util.h"
#include <signal.h>

// Constant definition of argument flags
const char* const replaceFileFlag = "--replacefile";
const char* const detectFileFlag = "--detectfile";
const char* const outputImageFlag = "--outputimage";

// These are the error messages that must be printed when exiting the program
const char* const usageErrorMessage
        = "Usage: ./uqfaceclient portnumber [--replacefile filename] "
          "[--detectfile filename] [--outputimage filename]\n";
const char* const fileReadErrorMessage
        = "uqfaceclient: unable to open the input file \"%s\" for reading\n";
const char* const fileWriteErrorMessage
        = "uqfaceclient: cannot open the output file \"%s\" for writing\n";
const char* const connectingToServerErrorMessage
        = "uqfaceclient: cannot connect to the server on port \"%s\"\n";
const char* const communicationErrorMessage
        = "uqfaceclient: unexpected communication error\n";
const char* const errorMessageFromServer
        = "uqfaceclient: got the following error message: \"%s\"\n";

const uint32_t prefix = 0x23107231;

// Strings that are frequently used throughout the program
const char* const emptyString = "";

const int initialBufferSize = 4096;

// This enum contains all the possible exit codes the program may exit with
typedef enum {
    EXIT_USAGE_ERROR = 14,
    EXIT_READ_FILE_ERROR = 8,
    EXIT_WRITE_FILE_ERROR = 2,
    EXIT_CONNECTION_ERROR = 4,
    EXIT_ERROR_MSG_FROM_SERVER = 17,
    NORMAL_EXIT = 0
} ExitStatus;

// This enum contains all the possible operation types being sent to and
// received from the server
typedef enum {
    FACE_DETECTION = 0,
    FACE_REPLACEMENT = 1,
    OUTPUT_IMAGE = 2,
    ERROR_MESSAGE = 3
} OperationType;

// This struct contains the information extracted from the cmdline and the
// files opened from the filenames provided on the cmdline
typedef struct {
    char* portNumber;
    char* replaceFileName;
    char* detectFileName;
    char* outputFileName;

    FILE* replaceFile;
    FILE* detectFile;
    FILE* outputFile;

    unsigned char* replaceFileData;
    unsigned char* detectFileData;

    size_t replaceFileSize;
    size_t detectFileSize;
} CmdLineArgs;

// Function prototypes used for all the functions used
CmdLineArgs* init_cmdlineargs_struct(void);
CmdLineArgs* parse_cmdlineargs(int argc, char** argv);
bool has_portnumber(int argc);
void clean_up_and_exit(int exitStatus, CmdLineArgs* args);
void check_files(CmdLineArgs* args);
FILE* check_output_file(char* fileName);
FILE* check_input_file(char* fileName);
void check_for_empty_string(const char* const stringToCheck);
int connect_to_server(CmdLineArgs* args, FILE** to, FILE** from);
void get_data_from_files(CmdLineArgs* args);
unsigned char* make_request(CmdLineArgs* args, size_t* requestSize);
void read_from_server(FILE* from, CmdLineArgs* args);

void print_cmdlineargs(CmdLineArgs* args);

/* main()
 * -------
 * Main function of the program. Parses the commandline, checks the specified
 * files, connects to the server, sets up recieving and sending channels before
 * making a request. Reads response from the server and behaves accordingly
 * if the response was invalid.
 *
 * argc: number of command line arguments including the program name
 * argv: array of command line arguments strings (including the program name)
 *
 * Errors: if any errors occur, prints the relevant error message and exits
 * with the relevant status.
 *
 *  */
int main(int argc, char* argv[])
{

    struct sigaction sa;
    memset(&sa, 0, sizeof(struct sigaction));
    sa.sa_handler = SIG_IGN;
    sigaction(SIGPIPE, &sa, NULL);

    CmdLineArgs* args = parse_cmdlineargs(argc, argv);
    check_files(args);

    FILE *to, *from;
    connect_to_server(args, &to, &from);
    get_data_from_files(args);

    size_t requestSize = 0;
    unsigned char* request = make_request(args, &requestSize);
    size_t written = fwrite(request, 1, requestSize, to);
    fflush(to); // Ensure all data is sent
    fclose(to);

    if (written != requestSize) {
        perror("fwrite");
    }
    free(request);

    read_from_server(from, args);
    return 0;
}

/* init_cmdlineargs_struct()
 * -------------------------
 * Initialises a cmdlineargs struct with default 0 and NULL values
 *
 * Returns: a pointer to the malloc'd struct
 * Errors: none
 *
 *  */
CmdLineArgs* init_cmdlineargs_struct()
{
    CmdLineArgs* args = malloc(sizeof(CmdLineArgs));
    args->portNumber = NULL;
    args->replaceFileName = NULL;
    args->detectFileName = NULL;
    args->outputFileName = NULL;

    args->replaceFile = NULL;
    args->detectFile = NULL;
    args->outputFile = NULL;

    args->replaceFileData = NULL;
    args->detectFileData = NULL;

    args->replaceFileSize = 0;
    args->detectFileSize = 0;

    return args;
}

/*
void print_cmdlineargs(CmdLineArgs* args)
{
    if (!args) {
        printf("CmdLineArgs is NULL.\n");
        return;
    }

    printf("Parsed Command Line Arguments:\n");
    if (args->portNumber) {
        printf("  Port Number     : %s\n", args->portNumber);
    } else {
        printf("No port number");
    }
    if (args->replaceFileName) {
        printf("  Replace File     : %s\n", args->replaceFileName);
    } else {
        printf("  Replace File     : [NULL]\n");
    }
    if (args->detectFileName) {
        printf("  Detect File      : %s\n", args->detectFileName);
    } else {
        printf("  Detect File      : [NULL]\n");
    }
    if (args->outputFileName) {
        printf("  Output Image File: %s\n", args->outputFileName);
    } else {
        printf("  Output Image File: [NULL]\n");
    }
    // Print other fields if CmdLineArgs contains more
}*/

/* free_cmdline_args()
 * -----------------
 *  Closes any open files (all files will be open if they are stored in args)
 *  Frees any memory given to image data, and frees the struct itself
 *
 *  Returns: nothing
 *
 * */
void free_cmdline_args(CmdLineArgs* args)
{
    // Free dynamically allocated strings
    // if (args->portNumber) free(args->portNumber);
    // if (args->replaceFileName) free(args->replaceFileName);
    // if (args->detectFileName) free(args->detectFileName);
    // if (args->outputFileName) free(args->outputFileName);

    if (args) {
        // Close open files
        if (args->replaceFile) {
            fclose(args->replaceFile);
        }
        if (args->detectFile) {
            fclose(args->detectFile);
        }
        if (args->outputFile) {
            fclose(args->outputFile);
        }

        // Free image data
        if (args->replaceFileData) {
            free(args->replaceFileData);
        }
        if (args->detectFileData) {
            free(args->detectFileData);
        }

        free(args);
    }
}

/* clean_up_and_exit()
 * --------------------
 *  Frees any memory allocated to information extracted from the command line
 *  Exits with the relevant exit code given to the function
 *
 *  exitStatus: the exit code that the program must exit with
 *  args: pointer to the struct holding all the information extracted from the
 *  command line
 *
 *  Returns: nothing
 *  Errors: none
 *
 *  */
void clean_up_and_exit(int exitStatus, CmdLineArgs* args)
{
    free_cmdline_args(args);
    exit(exitStatus);
}

/* has_portnumber()
 * ----------------
 *  Checks whether or not the command line contains the port number
 *
 *  argc: the number of command line arguments defined on the command line
 *  (argc must be at least 2 if port number is specified)
 *
 *  Returns true if port number has been specified, false otherwise
 *
 * */
bool has_portnumber(int argc)
{
    return (argc >= 2);
}

/* check_for_empty_string()
 * ------------------------
 *
 *
 * */
/*void check_for_empty_string(const char* const stringToCheck)
{
    if (stringToCheck == emptyString) {
        //clean_up_and_exit(EXIT_USAGE_ERROR);
    }
}*/

/* parse_cmdlineargs()
 * -------------------
 * Iterate over the command line arguments and check for validity of option
 * strings and save them in the cmdline struct if valid. If invalid, output
 * appropriate error messages. Detects if port number (mandatory argument) was
 * provided and if not.
 *
 * argc: the number of command line arguments
 * argv: list of strings provided on the command line as arguments
 *
 * Returns: a pointer to the CmdLineArgs struct containing all the information
 * extracted from the command line
 *
 * Errors: any errors caused through invalid command line args are appropriately
 * handlled and relevant error messages are printed
 *
 *  */
CmdLineArgs* parse_cmdlineargs(int argc, char** argv)
{
    CmdLineArgs* args = init_cmdlineargs_struct();

    if (!has_portnumber(argc) || !(argv[1]) || !(argv[1][0])) {
        fprintf(stderr, usageErrorMessage);
        clean_up_and_exit(EXIT_USAGE_ERROR, args);
    }

    args->portNumber = (argv[1]);

    for (int i = 2; i < argc; i = i + 2) { // skips the argument string

        // arguments should not be null and should not be repeated
        if (!strcmp(argv[i], replaceFileFlag) && argv[i + 1] && argv[i + 1][0]
                && !args->replaceFileName) {
            args->replaceFileName = (argv[i + 1]);

        } else if (!strcmp(argv[i], detectFileFlag) && argv[i + 1]
                && argv[i + 1][0] && !args->detectFileName) {
            args->detectFileName = (argv[i + 1]);

        } else if (!strcmp(argv[i], outputImageFlag) && argv[i + 1]
                && argv[i + 1][0] && !args->outputFileName) {
            args->outputFileName = (argv[i + 1]);
        } else {
            fprintf(stderr, usageErrorMessage);
            clean_up_and_exit(EXIT_USAGE_ERROR, args);
        }
    }
    return args;
}

/* check_input_file()
 * ------------------
 *  Attempts to open the given filename for binary reading
 *
 *  filename: the name of the file that will be used as image input into the
 *  server
 *
 *  Returns: a pointer to the file
 *
 *  Errors: if the fopen was unsuccessful, NULL will be returned so that the
 *  error can be handelled in the main function
 *
 *  */
FILE* check_input_file(char* fileName)
{
    FILE* file = fopen(fileName, "rb");
    if (!file) {
        return NULL;
    }
    return file;
}

/* check_output_file()
 * ------------------
 *  Attempts to open the given filename for binary writing
 *
 *  filename: the name of the file that will be used to store the output from
 *  the server
 *
 *  Returns: a pointer to the file
 *
 *  Errors: if the fopen was unsuccessful, NULL will be returned so that the
 *  error can be handelled in the main function
 *
 *  */
FILE* check_output_file(char* fileName)
{
    FILE* file = fopen(fileName, "wb");
    if (!file) {
        return NULL;
    }
    return file;
}

/* check_files()
 * --------------
 *  Checks whether all of the given input or output files successfully open
 *  for reading and writing binrary respectively
 *
 *  args: a pointer to the CmdLineArgs struct which holds all the information
 *  extracted from the command line
 *
 *  Returns: nothing
 *
 *  Errors: prints a relevant message to stderr if an input or output file fails
 *  to open
 *
 *  */
void check_files(CmdLineArgs* args)
{
    if (args->replaceFileName) {
        args->replaceFile = check_input_file(args->replaceFileName);
        if (args->replaceFile == NULL) {
            fprintf(stderr, fileReadErrorMessage, args->replaceFileName);
            clean_up_and_exit(EXIT_READ_FILE_ERROR, args);
        }
    }

    if (args->detectFileName) {
        args->detectFile = check_input_file(args->detectFileName);
        if (args->detectFile == NULL) {
            fprintf(stderr, fileReadErrorMessage, args->detectFileName);
            clean_up_and_exit(EXIT_READ_FILE_ERROR, args);
        }
    }

    if (args->outputFileName) {
        args->outputFile = check_output_file(args->outputFileName);
        if (args->outputFile == NULL) {
            fprintf(stderr, fileWriteErrorMessage, args->outputFileName);
            clean_up_and_exit(EXIT_WRITE_FILE_ERROR, args);
        }
    }
}

/* connect_to_server()
 * --------------------
 *  Establishes a connection to the server using the port number and sets up a
 *  receiving and sending channel with file descriptors to and from
 *
 *  args: Pointer to a CmdLineArgs struct that contains all the information
 *  extracted from the command line
 *  to: a file stream to be opened for writing to the server
 *  from: a file stream to be opened for reading responses from the server
 *
 *  Returns: an int representing the file descriptor created from the connection
 *  to the server
 *
 *  Errors: prints appropriate messages in case any part of connecting to the
 *  server fails
 *
 *  */
int connect_to_server(CmdLineArgs* args, FILE** to, FILE** from)
{
    struct addrinfo* ai = 0;
    struct addrinfo hints;

    memset(&hints, 0, sizeof(struct addrinfo));
    hints.ai_family = AF_INET; // IPv4, for generic could use AF_UNSPEC
    hints.ai_socktype = SOCK_STREAM;

    int err;

    if ((err = getaddrinfo("localhost", args->portNumber, &hints, &ai))) {
        freeaddrinfo(ai);
        fprintf(stderr, "%s\n", gai_strerror(err));
        return 1; // could not work out the address
    }

    int fd = socket(AF_INET, SOCK_STREAM, 0); // 0 == use default protocol
    if (connect(fd, ai->ai_addr, sizeof(struct sockaddr))) {
        // if client is unable to connect to port N
        fprintf(stderr, connectingToServerErrorMessage, args->portNumber);
        freeaddrinfo(ai);
        clean_up_and_exit(EXIT_CONNECTION_ERROR, args);
    }
    freeaddrinfo(ai);

    // separating streams (which we can close independently)
    int fd2 = dup(fd);
    *to = fdopen(fd, "w");
    *from = fdopen(fd2, "r");

    return fd;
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
unsigned char* get_file_data(FILE* file, size_t* fileSize)
{
    size_t bufferSize
            = initialBufferSize; // the size of the buffer used to store data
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

/* get_data_from_files()
 * ----------------------
 *  Extracts the data from each of the input files for the detect and replace
 *  images (if given). If a file for detect image is not given, get the data
 *  from the command line
 *
 *  args: a pointer to the CmdLineArgs struct which holds all the information
 *  from the command line
 *
 *  Returns: nothing
 *
 *  Errors: none
 *  */
void get_data_from_files(CmdLineArgs* args)
{
    if (args->replaceFile) {
        args->replaceFileData
                = get_file_data(args->replaceFile, &args->replaceFileSize);
    }

    if (args->detectFile) {
        args->detectFileData
                = get_file_data(args->detectFile, &args->detectFileSize);
    } else {
        // printf("getting from stdin\n");
        args->detectFile = stdin;
        args->detectFileData
                = get_file_data(args->detectFile, &args->detectFileSize);
    }
}

/* make_request()
 * ---------------
 *  Constructs the request based on the information given on the command line
 *  and the communication protocol
 *
 *  args: a pointer to the CmdLineArgs struct holding all the information
 *  provided on the command line
 *  requestSize: a pointer to a size_t variable which will be made to store
 *  the size of the request constructed
 *
 *  Returns: an array of unsigned chars that contain the request to be given to
 *  the server
 *
 * */
unsigned char* make_request(CmdLineArgs* args, size_t* requestSize)
{
    uint8_t opType = -1;

    if (args->replaceFile) {
        opType = FACE_REPLACEMENT;
    } else if (args->outputFile) {
        opType = OUTPUT_IMAGE;
    } else {
        opType = FACE_DETECTION;
    }

    unsigned char* request = construct_request(opType, args->detectFileSize,
            args->detectFileData, args->replaceFileSize, args->replaceFileData,
            requestSize);

    return request;
}

/* check_prefix()
 * ---------------
 * Checks if the prefix receievd in a response from the server matches the
 * expected prefix
 *
 * prefixFromServer: the prefix extracted from the response from the server
 *
 * Returns: true if the prefix is the expected prefix and false otherwise
 *
 * Errors: none
 *
 * */
bool check_prefix(uint32_t prefixFromServer)
{
    return (prefixFromServer == prefix);
}

/* validate_operation()
 * ---------------------
 *  Checks whether the operation provided in the response from the server is one
 *  of the expected values
 *
 *  opType: the operation type extracted from the response from the server
 *
 *  Returns: true if the operation type is an expected value and false if it is
 *  not
 *
 * */
bool validate_operation(uint8_t opType)
{
    return (opType == ERROR_MESSAGE || opType == OUTPUT_IMAGE);
}

/* handle_error_message()
 * -----------------------
 *  Prints the error message given by the server to stderr
 *
 *  imageSize: the size in uint32_t of the image (data) provided by the server
 *  imageData: an array of unsigned char holding the error message that needs
 *  to be printed
 *  args: a pointer to the CmdLineArgs tsruct holding all the information
 *  extracted from the command line
 *
 *  Returns: nothing
 *
 *  Errors: none
 *
 * */
void handle_error_message(
        uint32_t imageSize, unsigned char* imageData, CmdLineArgs* args)
{
    char* errorMessage = malloc(imageSize + 1);
    memcpy(errorMessage, imageData, imageSize);
    errorMessage[imageSize] = '\0';

    fprintf(stderr, errorMessageFromServer, errorMessage);

    free(errorMessage);
    free(imageData);

    clean_up_and_exit(EXIT_ERROR_MSG_FROM_SERVER, args);
}

/* handle_output_image()
 * ----------------------
 *  Writes the output data provided by the server to the ouput image if supplied
 *  on the command line or stdout otherwise
 *
 *  imageSize: the size of the output image given by the server
 *  imageData: the data provided by the server after processing
 *  args: a pointer to the CmdLineArgs struct holding all the information
 *  extracted from the command line
 *
 *  Returns: nothing
 *
 *  Errors: none
 *
 *  */
void handle_output_image(
        uint32_t imageSize, unsigned char* imageData, CmdLineArgs* args)
{
    if (args->outputFile) {
        fwrite(imageData, 1, imageSize, args->outputFile);
        fflush(args->outputFile);
    } else {
        fwrite(imageData, 1, imageSize, stdout);
        fflush(stdout);
    }
    free(imageData);
    clean_up_and_exit(NORMAL_EXIT, args);
}

/* handle_operation()
 * -------------------
 *  Checks the operation type on the response received from the server runs
 *  different functions depending on whether the response contains an error
 *  or a processed image
 *
 *  opType: a uint8_t holding the operation type from the server
 *  args: a pointer to the CmdLineArgs struct holding all the information from
 *  the command line
 *  imageSize: the size of the image provided by the server in its response
 *  imageData: the data provided by the server in its response
 *
 *  Returns: nothing
 *
 *  Errors: none
 *
 *  */
void handle_operation(uint8_t opType, CmdLineArgs* args, uint32_t imageSize,
        unsigned char* imageData)
{
    if (opType == ERROR_MESSAGE) {
        handle_error_message(imageSize, imageData, args);
    } else {
        handle_output_image(imageSize, imageData, args);
    }
}

/* read_from_server()
 * -------------------
 *  Reads the response given by the server from the recieving channel into
 *  dedicated holders. Responds accordingly if there are any errors in this
 *  process
 *
 *  from: a file stream containing incoming data from a server
 *  args: a pointer to a CmdLineArgs struct holding all the information from
 *  given to the command line
 *
 *  Returns: nothing
 *
 *  Errors: if fread() does not read the expected amount of data in, a
 *  communication message is outputted to stderr
 *
 *
 * */
void read_from_server(FILE* from, CmdLineArgs* args)
{
    uint32_t prefix;
    size_t totalRead = 0;

    if (fread(&prefix, sizeof(uint32_t), 1, from) != 1) {
        fprintf(stderr, communicationErrorMessage);
        fclose(from);
        clean_up_and_exit(1, args);
    }
    totalRead += sizeof(uint32_t) * 1;

    uint8_t opType;
    if (fread(&opType, sizeof(uint8_t), 1, from) != 1) {
        fprintf(stderr, communicationErrorMessage);
        fclose(from);
        clean_up_and_exit(1, args);
    }
    totalRead += sizeof(uint8_t) * 1;

    uint32_t imageSize;
    if (fread(&imageSize, sizeof(uint32_t), 1, from) != 1) {
        fprintf(stderr, communicationErrorMessage);
        fclose(from);
        clean_up_and_exit(1, args);
    }
    totalRead += sizeof(uint32_t) * 1;

    unsigned char* imageData = malloc(imageSize);
    if (fread(imageData, 1, imageSize, from) != imageSize) {
        fprintf(stderr, communicationErrorMessage);
        fclose(from);
        clean_up_and_exit(1, args);
    }
    totalRead += sizeof(unsigned char) * imageSize;

    fclose(from);
    validate_operation(opType); // ensures the optype is valid

    // if the program reaches here, the response from the server was in the
    // correct format
    handle_operation(opType, args, imageSize, imageData);
}
