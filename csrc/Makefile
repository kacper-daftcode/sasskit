CC := gcc
CFLAGS := -std=c11 -O2 -Wall -Wextra -Werror -shared -fPIC
LDFLAGS := -ldl -lpthread
BUILD_DIR := ../build
TARGET := $(BUILD_DIR)/libsasskit_hook.so
SRC := libsasskit_hook.c

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRC)
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -o $(TARGET) $(SRC) $(LDFLAGS)

clean:
	rm -f $(TARGET)
