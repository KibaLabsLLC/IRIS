#!/usr/bin/env python3
import argparse
import struct
from pathlib import Path

SECTOR_SIZE = 2048
BOOT_IMAGE_SIZE = 1440 * 1024


def both16(value):
    return struct.pack("<H", value) + struct.pack(">H", value)


def both32(value):
    return struct.pack("<I", value) + struct.pack(">I", value)


def directory_record(extent, size, flags, name):
    name = bytes(name)
    length = 33 + len(name)
    if length & 1:
        length += 1
    record = bytearray(length)
    record[0] = length
    record[2:10] = both32(extent)
    record[10:18] = both32(size)
    record[18:25] = bytes((126, 1, 1, 0, 0, 0, 0))
    record[25] = flags
    record[28:32] = both16(1)
    record[32] = len(name)
    record[33:33 + len(name)] = name
    return bytes(record)


def primary_descriptor(total_sectors, root_extent):
    descriptor = bytearray(SECTOR_SIZE)
    descriptor[0] = 1
    descriptor[1:6] = b"CD001"
    descriptor[6] = 1
    descriptor[8:40] = b"IRIS".ljust(32, b" ")
    descriptor[40:72] = b"IRIS_OS".ljust(32, b" ")
    descriptor[80:88] = both32(total_sectors)
    descriptor[120:124] = both16(1)
    descriptor[124:128] = both16(1)
    descriptor[128:132] = both16(SECTOR_SIZE)
    descriptor[132:140] = both32(10)
    descriptor[140:144] = struct.pack("<I", 18)
    descriptor[148:152] = struct.pack(">I", 19)
    descriptor[156:190] = directory_record(root_extent, SECTOR_SIZE, 2, b"\0")
    date = b"2026010100000000" + b"0"
    descriptor[813:830] = date
    descriptor[830:847] = date
    descriptor[847:864] = date
    descriptor[864:881] = date
    descriptor[881] = 1
    return descriptor


def boot_record(catalog_extent):
    descriptor = bytearray(SECTOR_SIZE)
    descriptor[0] = 0
    descriptor[1:6] = b"CD001"
    descriptor[6] = 1
    descriptor[7:39] = b"EL TORITO SPECIFICATION".ljust(32, b" ")
    descriptor[71:75] = struct.pack("<I", catalog_extent)
    return descriptor


def boot_catalog(boot_extent):
    validation = bytearray(32)
    validation[0] = 1
    validation[1] = 0
    validation[4] = 0x55
    validation[5] = 0xAA
    validation[28:30] = struct.pack("<H", 1)
    checksum = (-sum(struct.unpack("<16H", validation))) & 0xFFFF
    validation[2:4] = struct.pack("<H", checksum)
    initial = bytearray(32)
    initial[0] = 0x88
    initial[1] = 0
    initial[8:12] = struct.pack("<I", boot_extent)
    return bytes(validation + initial)


def path_table(extent, big_endian=False):
    order = ">" if big_endian else "<"
    return bytes((1, 0)) + struct.pack(order + "I", extent) + struct.pack(order + "H", 1) + b"\0\0"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--boot-sector", required=True, type=Path)
    parser.add_argument("--kernel", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--boot-image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    boot_sector = args.boot_sector.read_bytes()
    kernel = args.kernel.read_bytes()
    dataset = args.dataset.read_bytes()
    if len(boot_sector) != 512 or boot_sector[510:512] != b"\x55\xaa":
        raise ValueError("boot sector must be 512 bytes with a 0xAA55 signature")
    if not kernel:
        raise ValueError("kernel is empty")
    kernel_sectors = (len(kernel) + 511) // 512
    if 512 + kernel_sectors * 512 > BOOT_IMAGE_SIZE:
        raise ValueError("kernel does not fit in the floppy boot image")
    boot_image = boot_sector + kernel + b"\0" * (kernel_sectors * 512 - len(kernel))
    boot_image += b"\0" * (BOOT_IMAGE_SIZE - len(boot_image))
    args.boot_image.parent.mkdir(parents=True, exist_ok=True)
    args.boot_image.write_bytes(boot_image)

    root_extent = 22
    boot_extent = 23
    kernel_extent = boot_extent + len(boot_image) // SECTOR_SIZE
    dataset_extent = kernel_extent + (len(kernel) + SECTOR_SIZE - 1) // SECTOR_SIZE
    total_sectors = dataset_extent + (len(dataset) + SECTOR_SIZE - 1) // SECTOR_SIZE
    image = bytearray(total_sectors * SECTOR_SIZE)
    image[16 * SECTOR_SIZE:17 * SECTOR_SIZE] = primary_descriptor(total_sectors, root_extent)
    image[17 * SECTOR_SIZE:18 * SECTOR_SIZE] = boot_record(20)
    image[18 * SECTOR_SIZE:19 * SECTOR_SIZE] = path_table(root_extent).ljust(SECTOR_SIZE, b"\0")
    image[19 * SECTOR_SIZE:20 * SECTOR_SIZE] = path_table(root_extent, True).ljust(SECTOR_SIZE, b"\0")
    image[20 * SECTOR_SIZE:21 * SECTOR_SIZE] = boot_catalog(boot_extent).ljust(SECTOR_SIZE, b"\0")
    image[21 * SECTOR_SIZE] = 255
    image[21 * SECTOR_SIZE + 1:21 * SECTOR_SIZE + 6] = b"CD001"
    image[21 * SECTOR_SIZE + 6] = 1

    root = bytearray(SECTOR_SIZE)
    records = [
        directory_record(root_extent, SECTOR_SIZE, 2, b"\0"),
        directory_record(root_extent, SECTOR_SIZE, 2, b"\1"),
        directory_record(boot_extent, len(boot_image), 0, b"BOOT.IMG;1"),
        directory_record(kernel_extent, len(kernel), 0, b"KERNEL.BIN;1"),
        directory_record(dataset_extent, len(dataset), 0, b"DATASETS.BIN;1"),
    ]
    position = 0
    for record in records:
        root[position:position + len(record)] = record
        position += len(record)
    image[root_extent * SECTOR_SIZE:(root_extent + 1) * SECTOR_SIZE] = root
    image[boot_extent * SECTOR_SIZE:(boot_extent + len(boot_image) // SECTOR_SIZE) * SECTOR_SIZE] = boot_image
    kernel_start = kernel_extent * SECTOR_SIZE
    image[kernel_start:kernel_start + len(kernel)] = kernel
    dataset_start = dataset_extent * SECTOR_SIZE
    image[dataset_start:dataset_start + len(dataset)] = dataset
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(image)
    print(f"wrote {args.output} ({total_sectors} sectors), boot image {len(boot_image)} bytes")


if __name__ == "__main__":
    main()
