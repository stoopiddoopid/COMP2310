CC = gcc -g
CFLAGS = -Wall -pedantic -std=gnu99 -pthread -Wextra -I/local/courses/csse2310/include

LIBDIR = /local/courses/csse2310/lib -lcsse2310a3

LDFLAGS = -L$(LIBDIR) 
LDFLAGS_DETECT = -L$(LIBDIR) -L/usr/lib64 -lopencv_core -lopencv_imgcodecs -lopencv_objdetect -lopencv_imgproc

.DEFAULT_GOAL := all
.PHONY: clean

all: uqfaceclient uqfacedetect

uqfaceclient: uqfaceclient.c util.c
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

uqfacedetect: uqfacedetect.c util.c
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS_DETECT)


clean:
	rm -f uqfaceclient uqfacedetect
