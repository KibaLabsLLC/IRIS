ROOT := ..
BUILD := $(ROOT)/build/os
OUTPUT := $(ROOT)/output
ISO := $(OUTPUT)/iris-os.iso

CC ?= gcc
AS ?= as
LD ?= ld
OBJCOPY ?= objcopy
PYTHON ?= python3

CFLAGS := -m32 -std=c11 -O2 -ffreestanding -fno-builtin -fno-pie -fno-pic \
          -fno-stack-protector -fno-asynchronous-unwind-tables -fno-unwind-tables \
          -fno-tree-loop-distribute-patterns -Wall -Wextra -I. -I$(BUILD)
C_SOURCES := kernel.c vga.c font.c input.c dataset.c
C_OBJECTS := $(patsubst %.c,$(BUILD)/%.o,$(C_SOURCES))
ASM_OBJECTS := $(BUILD)/entry.o $(BUILD)/dataset_blob.o

.PHONY: all check clean
all: $(ISO)

$(BUILD):
	@mkdir -p $@

$(BUILD)/datasets.lz4: $(ROOT)/tools/embed_datasets.py $(ROOT)/src/seed_modern.cpp $(ROOT)/src/seed_book.cpp | $(BUILD)
	$(PYTHON) $(ROOT)/tools/embed_datasets.py $(ROOT)/src/seed_modern.cpp $(ROOT)/src/seed_book.cpp --output-dir $(BUILD)

$(BUILD)/datasets.bin $(BUILD)/dataset_config.h: $(BUILD)/datasets.lz4
	@test -f $@

$(BUILD)/%.o: %.c $(BUILD)/dataset_config.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/entry.o: entry.S | $(BUILD)
	$(CC) -m32 -ffreestanding -fno-pie -c $< -o $@

$(BUILD)/dataset_blob.o: dataset.S $(BUILD)/datasets.lz4 | $(BUILD)
	$(AS) --32 -I $(BUILD) -o $@ $<

$(BUILD)/kernel.elf: $(C_OBJECTS) $(ASM_OBJECTS) kernel.ld
	$(LD) -m elf_i386 -T kernel.ld -o $@ $(C_OBJECTS) $(ASM_OBJECTS)

$(BUILD)/kernel.bin: $(BUILD)/kernel.elf
	$(OBJCOPY) -O binary $< $@

$(BUILD)/boot.o: boot.S $(BUILD)/kernel.bin | $(BUILD)
	@bytes=$$(stat -c%s $(BUILD)/kernel.bin); \
	test $$bytes -le 524288 || { echo "kernel exceeds the low-memory staging area" >&2; exit 1; }; \
	sectors=$$(( (bytes + 511) / 512 )); \
	$(AS) --32 --defsym KERNEL_SECTORS=$$sectors --defsym KERNEL_BYTES=$$bytes -o $@ boot.S

$(BUILD)/boot.elf: $(BUILD)/boot.o boot.ld
	$(LD) -m elf_i386 -T boot.ld -o $@ $(BUILD)/boot.o

$(BUILD)/boot.bin: $(BUILD)/boot.elf
	$(OBJCOPY) -O binary $< $@

$(ISO): $(BUILD)/boot.bin $(BUILD)/kernel.bin $(BUILD)/datasets.bin $(ROOT)/tools/make_iso.py
	$(PYTHON) $(ROOT)/tools/make_iso.py --boot-sector $(BUILD)/boot.bin \
		--kernel $(BUILD)/kernel.bin --dataset $(BUILD)/datasets.bin \
		--boot-image $(BUILD)/boot.img --output $@

check: $(ISO)
	$(PYTHON) $(ROOT)/tools/os_check.py --iso $(ISO) --boot-image $(BUILD)/boot.img \
		--kernel $(BUILD)/kernel.bin --dataset $(BUILD)/datasets.bin

clean:
	rm -rf $(BUILD) $(ISO)
