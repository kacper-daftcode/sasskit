CC := gcc
CFLAGS := -std=c11 -O2 -Wall -Wextra -Werror -fvisibility=hidden -shared -fPIC
LDFLAGS := -Wl,--version-script=libsasskit_hook.map -ldl -lpthread
BUILD_DIR := ../build
TARGET := $(BUILD_DIR)/libsasskit_hook.so
SRC := libsasskit_hook.c
VERSION_SCRIPT := libsasskit_hook.map

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRC) $(VERSION_SCRIPT)
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -o $(TARGET) $(SRC) $(LDFLAGS)

clean:
	rm -f $(TARGET)
