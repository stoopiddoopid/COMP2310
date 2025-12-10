#include <stdio.h>
#include <stdbool.h>
#include <ctype.h>
#include <string.h>
#include <unistd.h>
#include <stdlib.h>
#include <netdb.h>
#include <inttypes.h>
#include <stdint.h>
#include <limits.h>
#include <pthread.h>
#include <semaphore.h>
#include <signal.h>
#include <opencv2/imgcodecs/imgcodecs_c.h>
#include <opencv2/imgproc/imgproc_c.h>
#include <opencv2/objdetect/objdetect_c.h>
#include "util.h"

#define EXPECTED_PREFIX 0x23107231 // the prefix defined in the protocol
// the location of the response file
#define RESPONSE_FILE "/local/courses/csse2310/resources/a4/responsefile"

// OpenCV parameters for detecting faces and eyes
const float haarScaleFactor = 1.1;
const int haarMinNeighbours = 4;
const int haarFlags = 0;
const int haarMinSize = 0;
const int haarMaxSize = 1000;
const int ellipseStartAngle = 0;
const int ellipseEndAngle = 360;
const int lineThickness = 4;
const int lineType = 8;
const int shift = 0;

// OpenCV parameters for replacing faces
const int bgraChannels = 4;
const int alphaIndex = 3;

// These are the error messages to be printed to stderr when exiting the program
const char* const usageErrorMessage
        = "Usage: ./uqfacedetect maxconns maxsize [portnumber]\n";
const char* const cascadeFileLoadErrorMessage
        = "uqfacedetect: unable to load a cascade classifier\n";
const char* const fileWriteErrorMessage
        = "uqfacedetect: cannot open image file for writing\n";
const char* const listeningToClientErrorMessage
        = "uqfacedetect: unable to listen on given port \"%s\"\n";

const char* const communicationErrorMessage
        = "uqfaceclient: unexpected communication error\n";

// These are the error messages to be sent to the client when requests are bad
const char* const invalidMessage = "invalid message";
const char* const invalidOpType = "invalid operation type";
const char* const zeroByteImage = "image is 0 bytes";
const char* const tooLargeImage = "image too large";
const char* const invalidImage = "invalid image";
const char* const noFaceImage = "no faces detected in image";

// This enum contains all the possible exit codes the program may exit with
typedef enum {
    EXIT_USAGE_ERROR = 7,
    EXIT_READ_FILE_ERROR = 8,
    EXIT_WRITE_FILE_ERROR = 3,
    EXIT_CONNECTION_ERROR = 4,
    EXIT_CASCADE_FILE_LOAD_ERROR = 13,
    EXIT_LISTENING_ERROR = 15
} ExitStatus;

typedef enum { MAXCONNS = 1, MAXSIZE = 2, PORTNO = 3 } ArgumentIndices;

// File loctions for the temp file and the cascades
const char* const tempImageFilePath = "/tmp/imagefile.jpg";
const char* const faceCascadeFilename = "/local/courses/csse2310/resources/a4/"
                                        "haarcascade_frontalface_alt2.xml";
const char* const eyesCascadeFilename = "/local/courses/csse2310/resources/a4/"
                                        "haarcascade_eye_tree_eyeglasses.xml";

// predefined values for number of connections
const int maxConnections = 10000; // maximum number of connections allowed
const int minConnections = 0; // minimum number of connections

const int maxNumArgs = 4; // the maximum number of arguments
const int mandNumArgs = 3; // the minimum number of arguments (3 mandatory args)

const int strtoulBase = 10; // the base value used fro the strtoul function

const int maxConnQueue = 10; // the number of connection allowed to queue

const int initialBufferSize = 4096; // the size buffers are initially set to

const uint32_t maxSize = UINT_MAX; // maximum size of images

const char* const emptyString = ""; // the empty string

// This enum contains all the operation types able to be recieved from the
// client and sent to the client
typedef enum {
    FACE_DETECTION = 0,
    FACE_REPLACEMENT = 1,
    OUTPUT_IMAGE = 2,
    ERROR_MESSAGE = 3
} OperationType;

// This struct contains all the possible arguments that can be passed in from
// the command line
typedef struct {
    char* portNumber;
    int maxconns;
    unsigned int maxsize;
} CmdLineArgs;

// This struct holds all the files required for processing a request
// and a semaphore to be used for mutual exclusion
typedef struct {
    FILE* tempImageFile;
    CvHaarClassifierCascade* faceCascade;
    CvHaarClassifierCascade* eyesCascade;
    sem_t* lock;
} FilesForProcessing;

// This struct holds all the data that is needed by each client thread
typedef struct {
    FilesForProcessing* procFiles;
    CmdLineArgs* args;
    int fd;
    FILE* to;
    FILE* from;
    sem_t* limitingLock;
} ThreadData;

// Function protoypes
CmdLineArgs* init_cmdlineargs_struct();
void clean_up_and_exit(int exitStatus);
bool has_portnumber(int argc);
void check_for_empty_string(const char* const stringToCheck);
CmdLineArgs* parse_cmdlineargs(int argc, char** argv);
FILE* check_output_file(const char* fileName);
CvHaarClassifierCascade* check_cv_file(const char* cascadeFilename);
int open_listen(const char* port);
void process_connections(int fdServer, CvHaarClassifierCascade* faceCascade,
        CvHaarClassifierCascade* eyesCascade, FILE* tempImageFile);
void process_connections1(int fdServer, CvHaarClassifierCascade* faceCascade,
        CvHaarClassifierCascade* eyesCascade, FILE* tempImageFile,
        CmdLineArgs* args);
int read_from_client(
        FILE* from, FILE* to, CmdLineArgs* args, FilesForProcessing* procFiles);

void detect_face_eyes(IplImage* frame, CvHaarClassifierCascade* faceCascade,
        CvHaarClassifierCascade* eyesCascade);
void replace_faces(IplImage* frame, IplImage* replace,
        CvHaarClassifierCascade* faceCascade);
unsigned char* send_response(FILE* to);
bool validate_faces_exist(
        IplImage* frame, CvHaarClassifierCascade* faceCascade);

/* main()
 * -------
 *  The main function responsible for all the set up and processing
 *  It parses the command line, checks the temp file and cascades,
 *  enables the server to listen for connections and connect if any are recieved
 *  Before cleaning up and exiting
 *
 *  argc: the number of option arguments given on the command line
 *  argv: the argument strings provided on the command line
 *
 *  Returns: 0 on success
 * */
int main(int argc, char* argv[])
{
    struct sigaction sa;
    memset(&sa, 0, sizeof(struct sigaction));
    sa.sa_handler = SIG_IGN;
    sigaction(SIGPIPE, &sa, NULL);

    CmdLineArgs* args = parse_cmdlineargs(argc, argv);

    FILE* tempImageFile = check_output_file(tempImageFilePath);
    if (tempImageFile == NULL) {
        fprintf(stderr, fileWriteErrorMessage);
        clean_up_and_exit(EXIT_WRITE_FILE_ERROR);
    }
    fclose(tempImageFile);

    CvHaarClassifierCascade* faceCascade = check_cv_file(faceCascadeFilename);
    CvHaarClassifierCascade* eyesCascade = check_cv_file(eyesCascadeFilename);

    int fdServer = open_listen(args->portNumber);

    process_connections1(
            fdServer, faceCascade, eyesCascade, tempImageFile, args);
    clean_up_and_exit(0);
}

/* init_cmdlineargs_struct()
 * --------------------------
 * Initialises all the properties of the cmdlineargs struct to the default 0 or
 * NULL values.
 *
 * Returns: a pointer to the cmdline_args_struct that holds all the data from
 * the command line
 *
 * Errors: none
 *
 *  */
CmdLineArgs* init_cmdlineargs_struct()
{
    CmdLineArgs* args = malloc(sizeof(CmdLineArgs));
    args->portNumber = NULL;
    args->maxconns = 0;
    args->maxsize = 0;

    return args;
}

/* init_filesforproc_struct()
 * ---------------------------
 *  Initialises the filesforproc struct to default values of 0 and NULL.
 *  Allocates space in memory for the struct and the semaphore that will be
 *  used for mutual exclusion of files
 *
 *  Returns: a pointer to the FilesForProcessing struct that has now been
 *  allocated space in memory and has its properties initialised
 *
 *  Errors: none
 *  */
FilesForProcessing* init_filesforproc_struct()
{
    FilesForProcessing* procFiles = malloc(sizeof(FilesForProcessing));
    procFiles->faceCascade = NULL;
    procFiles->eyesCascade = NULL;
    procFiles->tempImageFile = NULL;

    sem_t* l = (sem_t*)malloc(sizeof(sem_t));
    procFiles->lock = l;
    sem_init(procFiles->lock, 0, 1);

    return procFiles;
}

/* init_thread_data_struct()
 * --------------------------
 *  Initialises the thread_data struct with default values of 0 and NULL and
 *  also allocated space for the struct in memory
 *
 *  Returns a pointer to the ThreadData struct that has now been allocated
 *  space in memory and has its properties initialised
 *
 *  Errors: none
 *
 * */
ThreadData* init_thread_data_struct()
{
    ThreadData* threadData = malloc(sizeof(ThreadData));
    threadData->fd = 0;
    threadData->to = NULL;
    threadData->from = NULL;

    return threadData;
}

/* clean_up_and_exit()
 * -------------------
 *  Frees memory and exits with the given exit status
 *
 * */
void clean_up_and_exit(int exitStatus)
{
    exit(exitStatus);
}

/* has_mandatory_arguments()
 * --------------------------
 *  Validates whether the mandatory arguments have been provided on the command
 *  line. If they have been, argc must be greater or equal to 3
 *
 *  argc: the number of command line arguments given (including the program
 * name)
 *
 *  Returns: true if the mandatory arguments have been given and false if not
 *
 *  Errors: none
 *
 * */
bool has_mandatory_arguments(int argc)
{
    return (argc >= mandNumArgs);
}

/* has_extra_argumnets()
 * -----------------------
 *  Checks to see if extra arguments have been given on the command line. The
 *  maximum number of arguments is contained in maxNumArgs, any more causes a
 *  usage error
 *
 *  argc: the number of command line arguments including the program name
 *
 *  Returns: true if command line has extra arguments and false if not
 *
 *  Errors: none
 * */
bool has_extra_arguments(int argc)
{
    return (argc > maxNumArgs);
}

/* check_for_empty_string()
 * ------------------------
 *  Checks to see if the given stringToCheck is the empty string, prints error
 *  message to stderr if stringToCheck is empty and exits with the relevant
 *  usageError code
 *
 *  stringToCheck: teh string that needs to be validated as not the empty string
 *
 *  Returns: nothing
 *
 *  Errors: prints usage error message if the string to check is the empty
 *  string and exits with the usage code
 *
 * */
void check_for_empty_string(const char* const stringToCheck)
{
    if (strcmp(stringToCheck, emptyString) == 0) {
        fprintf(stderr, usageErrorMessage);
        clean_up_and_exit(EXIT_USAGE_ERROR);
    }
}

/* get_maxconns()
 * ---------------
 *  Turns the maxconns that is given in as a string to the command line into
 *  an int type
 *
 *  maxconnsstr: the string given into the command line for maxconns
 *
 *  Returns: the maxconns string as an int
 *
 *  Errors: if the maxconns is not within the permitted range, prints a usage
 *  error to stderr and exits with a usage code
 *
 * */
int get_maxconns(const char* maxconnsStr)
{
    check_for_empty_string(maxconnsStr);

    int maxconns = atoi(maxconnsStr);
    if (maxconns < minConnections || maxconns > maxConnections) {
        fprintf(stderr, usageErrorMessage);
        clean_up_and_exit(EXIT_USAGE_ERROR);
    }
    return maxconns;
}

/* has_leading_minus()
 * -------------------
 *  Checks to see if the string given in as maxsize has a leading minus sign
 *  in which case it is a negative number and invalid
 *
 *  maxSizeStr: the maxsize given into the command line as a string
 *
 *  Returns: true if the first character is a minus sign and false if not
 *
 * */
bool has_leading_minus(const char* maxSizeStr)
{
    return (maxSizeStr[0] == '-');
}

/* get_maxsize()
 * --------------
 *  Converts the string given in for maxsize on the command line to a uint32_t
 *  value. Runs checks to make sure the string is not empty, and the
 *  transformation was successful.
 *
 *  maxsizeStr: the maxsize that was given in as a string into the command line
 *
 *  Returns: the maxsize string as a uint32_t valie
 *
 *  Errors: if the conversion was not succesful, outputs a usage error onto
 *  stderr and exits with a usage code
 *
 * */
uint32_t get_maxsize(const char* maxsizeStr)
{
    check_for_empty_string(maxsizeStr);

    char* endptr;
    unsigned long longVal = strtoul(maxsizeStr, &endptr, strtoulBase);

    if (*maxsizeStr == '\0' || *endptr != '\0'
            || has_leading_minus(maxsizeStr)) {
        fprintf(stderr, usageErrorMessage);
        clean_up_and_exit(EXIT_USAGE_ERROR);
    }
    if (longVal == 0) {
        return UINT_MAX;
    }
    return (uint32_t)longVal;
}

/* get_portnumber()
 * ----------------
 *  Retrieves the port number passed into the command line after checking the
 *  number of command line arguments was valid (had a port number)
 *
 *  Returns: the port number if given, otherwise "0"
 *
 *  Errors: prints usage error and exits if the port number is the empty string
 *
 *  */
char* get_portnumber(int argc, char** argv)
{
    if (argc == maxNumArgs) {
        check_for_empty_string(argv[PORTNO]);
        return argv[PORTNO];
    }
    return "0";
}

/* parse_cmdlineargs()
 * --------------------
 *  Initialises the cmdlineargs struct and sets its properties to be the data
 *  extracted from the command line. Checks if the number of arguments given
 *  into the command line are valid (not less than the minimum and no extra
 *  args)
 *
 *  argc: the number of command line arguments
 *  argv: an array of command line argument strings
 *
 *  Returns: a pointer to the cmdlineargs struct that holds all the extracted
 *  data from the command line.
 *
 *  Errors: if teh number of arguments given into the command line is not valid,
 *  prints a usage message and exits with the usage error code
 *
 * */
CmdLineArgs* parse_cmdlineargs(int argc, char** argv)
{
    CmdLineArgs* args = init_cmdlineargs_struct();

    if (!has_mandatory_arguments(argc) || has_extra_arguments(argc)) {
        fprintf(stderr, usageErrorMessage);
        clean_up_and_exit(EXIT_USAGE_ERROR);
    }

    args->maxconns = get_maxconns(argv[MAXCONNS]);
    args->maxsize = get_maxsize(argv[MAXSIZE]);
    args->portNumber = get_portnumber(argc, argv);

    return args;
}

/* check_output_file()
 * --------------------
 *  Attempts to open the filename for writing in binary
 *
 *  filename: the name of rhe outout file that will be written to in binary
 *
 *  Returns: null if opening the file was unsuccessful, otherwise returns a
 *  pointer to the file stream that has been opened
 *
 *  Error: none
 *
 * */
FILE* check_output_file(const char* fileName)
{
    FILE* file = fopen(fileName, "wb");
    if (!file) {
        return NULL;
    }
    return file;
}

/* check_cv_file()
 * ---------------
 *  Checks to see if cv file can be loaded
 *
 *  cascadeFileName: the name of the cascade file
 *
 *  Returns: a pointer to a CvHaarClassifierCascade which is the result of
 *  loading the cascade file name
 *
 *  Error: if the program encounters an error while loading the cascade files,
 *  an appripiate message is printed to stderr and the program exits with a
 *  cascade file load error
 * */
CvHaarClassifierCascade* check_cv_file(const char* cascadeFilename)
{
    CvHaarClassifierCascade* cascade = (CvHaarClassifierCascade*)cvLoad(
            cascadeFilename, NULL, NULL, NULL);

    if (!cascade) {
        fprintf(stderr, cascadeFileLoadErrorMessage);
        clean_up_and_exit(EXIT_CASCADE_FILE_LOAD_ERROR);
    }
    return cascade;
}

/* open_listen()
 * -------------
 *  Listens on given port
 *
 *  port: the port that the program attempts to listen on
 *
 *  Returns: the listening socket
 *
 *  Error: prints listening to client error to stderr and exits with a listening
 *  error if an error occurs when listening
 *
 * */
int open_listen(const char* port)
{
    struct addrinfo* ai = 0;
    struct addrinfo hints;
    memset(&hints, 0, sizeof(struct addrinfo));
    hints.ai_family = AF_INET; // IPv4
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE; // listen on all IP addresses
    int err;
    if ((err = getaddrinfo(NULL, port, &hints, &ai))) {
        freeaddrinfo(ai);
        fprintf(stderr, listeningToClientErrorMessage, port);
        clean_up_and_exit(EXIT_LISTENING_ERROR);
    }
    // Create a socket
    int listenfd = socket(AF_INET, SOCK_STREAM, 0); // 0=default protocol (TCP)
    if (listenfd < 0) {
        fprintf(stderr, listeningToClientErrorMessage, port);
        clean_up_and_exit(EXIT_LISTENING_ERROR);
    }
    // Bind socket to address
    if (bind(listenfd, ai->ai_addr, sizeof(struct sockaddr)) < 0) {
        fprintf(stderr, listeningToClientErrorMessage, port);
        clean_up_and_exit(EXIT_LISTENING_ERROR);
    }
    if (strcmp(port, "0") == 0) {
        struct sockaddr_in actualAddr;
        memset(&actualAddr, 0, sizeof(struct sockaddr_in));
        socklen_t len = sizeof(struct sockaddr_in);
        if (getsockname(listenfd, (struct sockaddr*)&actualAddr, &len)) {
            perror("sockname");
        }
        fprintf(stderr, "%u\n", ntohs(actualAddr.sin_port));
    } else {
        fprintf(stderr, "%s\n", port);
    }
    if (listen(listenfd, maxConnQueue) < 0) { // Up to 10 connection can queue
        fprintf(stderr, listeningToClientErrorMessage, port);
        clean_up_and_exit(EXIT_LISTENING_ERROR);
    }
    return listenfd; // return the socket that server is listening  on
}

/* check_prefix()
 * ---------------
 *  Checks if the prefix sent through by the client in the request is the
 *  expected prefix and if it is not, send the repsonse file back
 *
 *  prefix: the prefix in the request sent by the client
 *  to: the outgoing file stream used to communicate with the client
 *
 *  Returns: true if the prefix was as expected and false otherwise
 * */
bool check_prefix(uint32_t prefix, FILE* to)
{
    if (prefix != EXPECTED_PREFIX) {
        FILE* file = fopen(RESPONSE_FILE, "rb");
        if (file) {
            char buffer[initialBufferSize];
            size_t bytesRead;
            while ((bytesRead = fread(buffer, 1, sizeof(buffer), file)) > 0) {
                size_t totalWritten = 0;
                while (totalWritten < bytesRead) {
                    size_t bytesWritten = fwrite(buffer + totalWritten, 1,
                            bytesRead - totalWritten, to);
                    if (bytesWritten == 0) {
                        perror("Error writing to output stream");
                        fclose(file);
                        return false;
                    }
                    totalWritten += bytesWritten;
                }
            }
            fflush(to);
            fclose(file);
        }
        return false;
    }
    return true;
}

/* validate_optype()
 * -----------------
 *  Checks to see if the optype given by the client in the request is valid
 *  The only op type the client should be sending is for face detection and
 *  face replacement
 *
 *  opType: the opType sent through in the request from the client
 *
 *  Returns: true if the opType is valid and false otherwise
 *
 * */
bool validate_optype(uint8_t opType)
{
    return (opType == FACE_DETECTION || opType == FACE_REPLACEMENT);
}

/* validate_not_zero()
 * --------------------
 *  Validates that the image size given in the request by the client is not
 *  zero, which is an invalid size
 *
 *  imageSize: the size provided by the client in the request
 *
 *  Returns: true if the image size is not zero (valid) and false otherwise
 *
 * */
bool validate_not_zero(uint32_t imageSize)
{
    return (imageSize != 0);
}

/* validate_not_too_large()
 * -------------------------
 *  Validates that the image size given in the request by the client is not
 *  larger than the max size defined on the command line
 *
 *  imageSize: the size provided by the client in the request
 *
 *  Returns: true if the imageSize is smaller than the max size (valid) and
 *  false otherwise
 *
 * */
bool validate_not_too_large(uint32_t imageSize, CmdLineArgs* args)
{
    return (imageSize < args->maxsize);
}

/* send_error_message()
 * ---------------------
 *  Writes an error message back to the client through the outgoing file stream
 *  and follows the predefined communication protocol
 *
 *  to: outgoing file stream
 *  errorMsg: the error message that needs to be transmitted to the client
 *
 *  Returns: nothing
 *
 *  Errors: none
 * */
void send_error_message(FILE* to, const char* errorMsg)
{
    uint32_t prefix = EXPECTED_PREFIX;
    uint8_t opType = ERROR_MESSAGE;
    uint32_t msgLen
            = (uint32_t)strlen(errorMsg); // number of bytes in the string

    fwrite(&prefix, sizeof(prefix), 1, to);
    fwrite(&opType, sizeof(opType), 1, to);
    fwrite(&msgLen, sizeof(msgLen), 1, to);
    fwrite(errorMsg, sizeof(char), msgLen, to);
    fflush(to);
}

/* validate_image_size()
 * ----------------------
 *  Uses helper functions to ensure that the image size provided by the client
 *  in the request is not invalid by being 0 or by being larger than the max
 *  size. If the size is invalid, this function prints the error message and
 *  exits
 *
 *  imageSize: the imageSize provided by the client in its request
 *  args: a pointer to the cmdlinearags struct that holds all the information
 *  from the command line
 *  to: outgoing file stream used to communicate with the client
 *
 *  Returns: true if the image size is valid and false otherwise
 *
 *  Error: if an invalid imageSize is detected, the server outputs the relevant
 *  error message and returns false
 *
 * */
bool validate_image_size(uint32_t imageSize, CmdLineArgs* args, FILE* to)
{
    if (!validate_not_zero(imageSize)) { // checks size of image is not 0
        send_error_message(to, zeroByteImage);
        return false;
    }

    if (!validate_not_too_large(imageSize, args)) {
        send_error_message(to, tooLargeImage); // checks image size < maxsize
        return false;
    }
    return true;
}

/* read_and_validate_image()
 * --------------------------
 *  Reads the images sent through the request from the client and
 *  breaks the reading down according to the communication protocol. Checks
 *  if the imge data and the image size recieved from the request is valid and
 *  that the reading occured without error.
 *
 *  from: incoming file stream
 *  to: outgoing file stream
 *  args: pointer to the command line args struct holding data from the command
 *  line
 *  outSize: the size of the image read -> will be sent out of the function
 *  outData: the data from the image read -> will be sent out of the function
 *
 *  Returns: true if the reading occured with no problems and the data that
 *  was read was valid. False otherwise
 *
 *  Error: sends and appropriate message to the client through the outgoing
 *  file stream if any validation or reading fails.
 *
 * */
bool read_and_validate_image(FILE* from, FILE* to, void* args,
        uint32_t* outSize, unsigned char** outData)
{
    uint32_t size;

    if (fread(&size, sizeof(uint32_t), 1, from) != 1) {
        send_error_message(to, invalidMessage);
        return false;
    }

    if (!validate_not_zero(size)) {
        send_error_message(to, zeroByteImage);
        return false;
    }

    if (!validate_not_too_large(size, args)) {
        send_error_message(to, tooLargeImage);
        return false;
    }

    unsigned char* data = malloc(size);

    if (fread(data, 1, size, from) != size) {
        send_error_message(to, invalidMessage);
        free(data);
        return false;
    }

    *outSize = size;
    *outData = data;
    return true;
}

/* read_and_validate()
 * -------------------
 *  Reads the request from the client from the incoming file stream and
 *  breaks the reading down according to the communication protocol. Checks
 *  if each part recieved from the request is valid and can be read.
 *
 *  from: incoming file stream
 *  to: outgoing file stream
 *  args: pointer to the command line args struct holding data from the command
 *  line
 *  outSize: the size of the image read -> will be sent out of the function
 *  outData: the data from the image read -> will be sent out of the function
 *
 *  Returns: true if the reading occured with no problems and the data that
 *  was read was valid. False otherwise
 *
 *  Error: sends and appropriate message to the client through the outgoing
 *  file stream if any validation or reading fails.
 *
 * */
bool read_and_validate(FILE* from, void* to, uint32_t* prefix, uint8_t* opType)
{
    if (fread(prefix, sizeof(uint32_t), 1, from) != 1) {
        return false;
    }
    if (!check_prefix(*prefix, to)) {
        return false;
    }

    if (fread(opType, sizeof(uint8_t), 1, from) != 1) {
        send_error_message(to, invalidMessage);
        return false;
    }
    if (!validate_optype(*opType)) {
        send_error_message(to, invalidOpType);
        return false;
    }
    return true;
}

/* read_from_client()
 * -------------------
 *  Conducts the reading of the request sent by the client on the incoming file
 *  stream according to the communication protocol. Checks if reading occured
 *  without failure and the data is valid. Processes the request and responds
 *  to the client with the output from processing
 *
 *  from: incoming file stream
 *  to: outgoing file stream
 *  args: pointer to the struct holding all the information from the command
 *  line
 *
 *  Returns: 1 if reading an processing was successful, 0 to signify the
 *  client disconnected
 *
 *  Error: sends and appropriate message to the client through the outgoing
 *  file stream if any validation or reading fails.
 *
 * */
int read_from_client(
        FILE* from, FILE* to, CmdLineArgs* args, FilesForProcessing* procFiles)
{
    uint32_t prefix, detectImageSize;
    uint8_t opType;
    if (!read_and_validate(from, to, &prefix, &opType)) {
        return 0;
    }
    unsigned char* detectImageData;
    if (!read_and_validate_image(
                from, to, args, &detectImageSize, &detectImageData)) {
        return 0;
    }
    FILE* tempImageFile = fopen(tempImageFilePath, "wb");
    sem_wait(procFiles->lock);
    fwrite(detectImageData, 1, detectImageSize, tempImageFile);
    fflush(tempImageFile);
    fclose(tempImageFile);
    IplImage* img = cvLoadImage(tempImageFilePath, CV_LOAD_IMAGE_COLOR);
    if (!img) {
        send_error_message(to, invalidImage);
        return 0;
    }
    if (!validate_faces_exist(img, procFiles->faceCascade)) {
        send_error_message(to, noFaceImage);
        return 0;
    }
    if (opType == FACE_REPLACEMENT) {
        uint32_t replaceImageSize;
        unsigned char* replaceImageData;
        if (!read_and_validate_image(
                    from, to, args, &replaceImageSize, &replaceImageData)) {
            return 0;
        }
        FILE* newFile = fopen(tempImageFilePath, "wb");
        fwrite(replaceImageData, 1, replaceImageSize, newFile);
        fflush(newFile);
        fclose(newFile);
        IplImage* replaceImg
                = cvLoadImage(tempImageFilePath, CV_LOAD_IMAGE_UNCHANGED);
        if (!replaceImg) {
            send_error_message(to, invalidImage);
            return 0;
        }
        replace_faces(img, replaceImg, procFiles->faceCascade);
    } else if (opType == FACE_DETECTION) {
        detect_face_eyes(img, procFiles->faceCascade, procFiles->eyesCascade);
    }
    send_response(to);
    sem_post(procFiles->lock);
    return 1;
}

/* client_thread()
 * ----------------
 *  This is the function run by every thread created in the server. It loops
 *  while the client does not disconnect and runs the read_from_client function
 *  Handles part of the communication limiting -> once a client has disconnected
 *  they release the lock (decrement the semaphore) so that another connection
 *  can be made
 *
 *  arg: a pointer to the ThreadData struct that holds all the information
 *  required by each client thread, including the relevant files, file streams
 *  and cmdline args
 *
 *  Returns: void*
 * */
void* client_thread1(void* arg)
{
    FilesForProcessing* procFiles = ((ThreadData*)arg)->procFiles;
    CmdLineArgs* args = ((ThreadData*)arg)->args;
    FILE* to = ((ThreadData*)arg)->to;
    FILE* from = ((ThreadData*)arg)->from;

    while (1) {
        int result = read_from_client(from, to, args, procFiles);
        if (result == 0) {
            // Client disconnected
            break;
        }
    }

    // error or EOF - client disconnected
    fflush(stdout);
    fclose(from);
    fclose(to);

    sem_post(((ThreadData*)arg)->limitingLock);
    free(arg);
    return NULL;
}

/* process_connections()
 * ----------------------
 *  Repeatedly accepts connections and creates a thread for each connection.
 *  It also handles the connection limiting by setting up the semaphore
 *  limiting lock. Before a connection is accepted, it must take a lock
 *  and this limits the number of connections able to be accepted
 *
 *  fdServer: the file descriptor created when connecting to the port
 *  faceCascade: a cascade file that will be used for processing in the thread
 *  eyesCascade: a cascade file that will be used for processing in the thread
 *  tempImageFile: the file that output will be stored
 *  args: a pointer to the command line struct that holds all the data from
 *  the command line
 *
 *  Returns: nothing
 *
 *  Errors: handles connecting error with perror
 * */
void process_connections1(int fdServer, CvHaarClassifierCascade* faceCascade,
        CvHaarClassifierCascade* eyesCascade, FILE* tempImageFile,
        CmdLineArgs* args)
{
    int fd;
    struct sockaddr_in fromAddr;
    socklen_t fromAddrSize;

    FilesForProcessing* procFiles = init_filesforproc_struct();
    procFiles->faceCascade = faceCascade;
    procFiles->eyesCascade = eyesCascade;
    procFiles->tempImageFile = tempImageFile;

    sem_t* limitingLock = (sem_t*)malloc(sizeof(sem_t));

    if (args->maxconns != 0) {
        sem_init(limitingLock, 0, args->maxconns);
    } else {
        sem_init(limitingLock, 0, maxConnections);
    }

    // Repeatedly accept connections and process data
    while (1) {
        fromAddrSize = sizeof(struct sockaddr_in);
        // Block, waiting for a new connection
        sem_wait(limitingLock);
        fd = accept(fdServer, (struct sockaddr*)&fromAddr, &fromAddrSize);
        if (fd < 0) {
            perror("Error accepting connection");
            exit(1);
        }
        int fd2 = dup(fd);
        FILE* to = fdopen(fd, "w");
        FILE* from = fdopen(fd2, "r");

        // Create a thread to deal with client
        ThreadData* threadData = init_thread_data_struct();
        threadData->fd = fd;
        threadData->to = to;
        threadData->from = from;
        threadData->procFiles = procFiles;
        threadData->args = args;
        threadData->limitingLock = limitingLock;

        pthread_t threadID;
        pthread_create(&threadID, NULL, client_thread1, threadData);
        pthread_detach(threadID);
    }
}

/* draw_elipses()
 * ---------------
 *  Draws circles around the eyes of detected faces
 *
 *  faces: the faces that have been detected in the image
 *  frame: image loaded as a 3 channel BGR
 *  frameGray: greyscaled and equalised version of the input image
 *  eyesCascade: cascade file used to detect the eyes
 *
 *  Returns: nothing
 *
 *  Errors: none
 *
 * */
void draw_elipses(CvSeq* faces, IplImage* frame, IplImage* frameGray,
        CvHaarClassifierCascade* eyesCascade)
{
    // Iterate through each detected face and draw an ellipse around it
    for (int i = 0; i < faces->total; i++) {
        CvRect* face = (CvRect*)cvGetSeqElem(faces, i);
        CvPoint center
                = {face->x + face->width / 2, face->y + face->height / 2};
        const CvScalar magenta = cvScalar(255, 0, 255, 0);
        const CvScalar blue = cvScalar(255, 0, 0, 0);
        cvEllipse(frame, center, cvSize(face->width / 2, face->height / 2), 0,
                ellipseStartAngle, ellipseEndAngle, magenta, lineThickness,
                lineType, shift);
        IplImage* faceROI
                = cvCreateImage(cvGetSize(frameGray), IPL_DEPTH_8U, 1);
        cvCopy(frameGray, faceROI, NULL);
        cvSetImageROI(faceROI, *face);

        // Create memory for calculations, allocate and clear it
        CvMemStorage* eyeStorage = 0;
        eyeStorage = cvCreateMemStorage(0);
        cvClearMemStorage(eyeStorage);

        // Detect eyes within each face
        CvSeq* eyes = cvHaarDetectObjects(faceROI, eyesCascade, eyeStorage,
                haarScaleFactor, haarMinNeighbours, haarFlags,
                cvSize(haarMinSize, haarMinSize),
                cvSize(haarMaxSize, haarMaxSize));
        if (eyes->total == 2) { // should only have 2 eyes,skip if not
            // Draw a circle around each eye
            for (int j = 0; j < eyes->total; j++) {
                CvRect* eye = (CvRect*)cvGetSeqElem(eyes, j);
                CvPoint eyeCenter = {face->x + eye->x + eye->width / 2,
                        face->y + eye->y + eye->height / 2};
                int radius = cvRound((eye->width / 2 + eye->height / 2) / 2);
                cvCircle(frame, eyeCenter, radius, blue, lineThickness,
                        lineType, shift);
            }
        }
        // Free memory
        cvReleaseImage(&faceROI);
        cvReleaseMemStorage(&eyeStorage);
    }
}

/* validate_faces_exist()
 * ----------------------
 *  Goes through the image and attempts to detect faces. The number of faces
 *  detected is stored in faces->total. If faces->total is 0 then faces do not
 *  exist and the image provided is invalid
 *
 *  frame: image loaded as a 3 channel BGR
 *  faceCascade: cascade file used to detect faces
 *
 *  Returns: true if faces exist and false otherwise
 *
 *  Errors: none
 *
 * */
bool validate_faces_exist(IplImage* frame, CvHaarClassifierCascade* faceCascade)
{
    // Grayscale and equalise the input image
    IplImage* frameGray = cvCreateImage(cvGetSize(frame), IPL_DEPTH_8U, 1);
    cvCvtColor(frame, frameGray, CV_BGR2GRAY);
    cvEqualizeHist(frameGray, frameGray);

    // Create memory for calculations,allocate and clear it
    CvMemStorage* storage = 0;
    storage = cvCreateMemStorage(0);
    cvClearMemStorage(storage);

    // Detect faces (set flags to 0 because no optimisation is needed)
    CvSeq* faces = cvHaarDetectObjects(frameGray, faceCascade, storage,
            haarScaleFactor, haarMinNeighbours, haarFlags,
            cvSize(haarMinSize, haarMinSize), cvSize(haarMaxSize, haarMaxSize));

    return (faces->total != 0);
}

/* detect_face_eyes()
 * -------------------
 * Draws elipses around the detected faces and circles around detected eyes and
 * saves the processed image into temp file
 *
 * frame: image loaded as a 3 channel BGR
 * faceCascade: cascade file used to detect faces
 * eyesCascade: cascade file used to detect eyes
 *
 * Returns: nothing
 *
 * */
void detect_face_eyes(IplImage* frame, CvHaarClassifierCascade* faceCascade,
        CvHaarClassifierCascade* eyesCascade)
{
    // Grayscale and equalise the input image
    IplImage* frameGray = cvCreateImage(cvGetSize(frame), IPL_DEPTH_8U, 1);
    cvCvtColor(frame, frameGray, CV_BGR2GRAY);
    cvEqualizeHist(frameGray, frameGray);

    // Create memory for calculations,allocate and clear it
    CvMemStorage* storage = 0;
    storage = cvCreateMemStorage(0);
    cvClearMemStorage(storage);

    // Detect faces (set flags to 0 because no optimisation is needed)
    CvSeq* faces = cvHaarDetectObjects(frameGray, faceCascade, storage,
            haarScaleFactor, haarMinNeighbours, haarFlags,
            cvSize(haarMinSize, haarMinSize), cvSize(haarMaxSize, haarMaxSize));

    draw_elipses(faces, frame, frameGray, eyesCascade);

    // Save the processed image
    cvSaveImage(tempImageFilePath, frame, 0);

    // Freememory
    cvReleaseImage(&frame);
    cvReleaseImage(&frameGray);
    cvReleaseMemStorage(&storage);
}

/* replace_faces()
 * ---------------
 * Detects faces in the provided image and replaces the faces with a provided
 * replacement image
 *
 * frame: image loaded as a 3 channel BGR
 * replace: replacement image loadded as a 3 channel BGR
 * faceCascade: cascade file used to detect faces
 *
 * Returns: nothing
 *
 * */
void replace_faces(IplImage* frame, IplImage* replace,
        CvHaarClassifierCascade* faceCascade)
{
    // Grayscale and equalise the input image
    IplImage* frameGray = cvCreateImage(cvGetSize(frame), IPL_DEPTH_8U, 1);
    cvCvtColor(frame, frameGray, CV_BGR2GRAY);
    cvEqualizeHist(frameGray, frameGray);
    // Creatememoryforcalculations,allocateandclearit
    CvMemStorage* storage = 0;
    storage = cvCreateMemStorage(0);
    cvClearMemStorage(storage);
    // Detect faces and set flags to 0
    CvSeq* faces = cvHaarDetectObjects(frameGray, faceCascade, storage,
            haarScaleFactor, haarMinNeighbours, haarFlags,
            cvSize(haarMinSize, haarMinSize), cvSize(haarMaxSize, haarMaxSize));
    // Iterate through each detected face and replace it with an image
    for (int i = 0; i < faces->total; i++) {
        CvRect* face = (CvRect*)cvGetSeqElem(faces, i);
        IplImage* resized = cvCreateImage(cvSize(face->width, face->height),
                IPL_DEPTH_8U, replace->nChannels);
        // Resize the replacement image to be the size of the face
        cvResize(replace, resized, CV_INTER_AREA);
        char* frameData = frame->imageData;
        char* faceData = resized->imageData;
        // Iterate through each pixel in the image to replace
        // and draw over the original image
        for (int y = 0; y < face->height; y++) {
            for (int x = 0; x < face->width; x++) {
                int faceIndex
                        = (resized->widthStep * y) + (x * resized->nChannels);
                // if BGRA,then look at the alpha channel
                if ((resized->nChannels == bgraChannels)
                        && (faceData[faceIndex + alphaIndex] == 0)) {
                    // If alpha is 0 then skip this pixel
                    continue;
                }
                // Frame is BGR which is 3 channels
                int frameIndex = (frame->widthStep * (face->y + y))
                        + ((face->x + x) * frame->nChannels);
                frameData[frameIndex + 0] = faceData[faceIndex + 0];
                frameData[frameIndex + 1] = faceData[faceIndex + 1];
                frameData[frameIndex + 2] = faceData[faceIndex + 2];
            }
        }
        cvReleaseImage(&resized); // free memory
    }
    cvSaveImage(tempImageFilePath, frame, 0); // Save the processed image
    cvReleaseImage(&frame);
    cvReleaseImage(&replace);
    cvReleaseImage(&frameGray);
    cvReleaseMemStorage(&storage);
}

/* send_response()
 * ---------------
 *  Writes the reponse with the processed output image back to the client
 *
 *  to: outgoing file stream used to communicate with the client
 *
 *  Returns: an array of unsigned char representing the response to be sent to
 *  the client
 *
 * */
unsigned char* send_response(FILE* to)
{
    size_t requestSize = 0;
    size_t outputImageSize = 0;

    FILE* newFile = fopen(tempImageFilePath, "rb");

    unsigned char* outputImageData = get_file_data1(newFile, &outputImageSize);

    uint8_t opType = OUTPUT_IMAGE;

    unsigned char* request = construct_request(
            opType, outputImageSize, outputImageData, 0, NULL, &requestSize);

    size_t written = fwrite(request, 1, requestSize, to);
    fflush(to);

    if (written != requestSize) {
        perror("fwrite");
    }

    return request;
}
