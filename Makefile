CC = gcc
CPPFLAGS += -Iinclude
CFLAGS ?= -O2
CFLAGS += -std=c11 -Wall -Wextra -fopenmp
LDLIBS += -lm
ifeq ($(OS),Windows_NT)
EXEEXT = .exe
endif

BIN = build/matmul$(EXEEXT)
TEST = build/test_correctness$(EXEEXT)
COMMON = src/matmul.c src/matrix.c
PYTHON ?= python3

.PHONY: all run bench test clean
all: $(BIN)

$(BIN): src/main.c $(COMMON) include/matmul.h
	mkdir -p build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) -o $@ $(filter %.c,$^) $(LDLIBS)

$(TEST): tests/test_correctness.c $(COMMON) include/matmul.h
	mkdir -p build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) -o $@ $(filter %.c,$^) $(LDLIBS)

run: $(BIN)
	./$(BIN) --verify

bench: $(BIN)
	bash scripts/run_benchmarks.sh
	$(PYTHON) scripts/make_report.py

test: $(TEST)
	./$(TEST)

clean:
	rm -rf build
