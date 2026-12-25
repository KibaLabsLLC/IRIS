#!/usr/bin/env python3
import argparse
import struct
from pathlib import Path

SECTOR = 2048


def extent(data, record):
    return struct.unpack_from("<I", record, 2)[0], struct.unpack_from("<I", record, 10)[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iso", required=True, type=Path)
    parser.add_argument("--boot-image", required=True, type=Path)
    parser.add_argument("--kernel", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    args = parser.parse_args()
    image = args.iso.read_bytes()
    boot_image = args.boot_image.read_bytes()
    kernel = args.kernel.read_bytes()
    dataset = args.dataset.read_bytes()
    assert len(image) % SECTOR == 0
    pvd = image[16 * SECTOR:17 * SECTOR]
    assert pvd[0] == 1 and pvd[1:6] == b"CD001" and pvd[6] == 1
    assert struct.unpack_from("<I", pvd, 80)[0] == len(image) // SECTOR
    root_extent, root_size = extent(pvd, pvd[156:190])
    root = image[root_extent * SECTOR:root_extent * SECTOR + root_size]
    files = {}
    position = 0
    while position < len(root) and root[position]:
        length = root[position]
        name_length = root[position + 32]
        name = root[position + 33:position + 33 + name_length]
        if name not in (b"\0", b"\1"):
            files[name] = extent(image, root[position:position + length])
        position += length
    assert set(files) == {b"BOOT.IMG;1", b"KERNEL.BIN;1", b"DATASETS.BIN;1"}
    for name, expected in ((b"BOOT.IMG;1", boot_image), (b"KERNEL.BIN;1", kernel), (b"DATASETS.BIN;1", dataset)):
        file_extent, file_size = files[name]
        assert file_size == len(expected)
        assert image[file_extent * SECTOR:file_extent * SECTOR + file_size] == expected
    boot_record = image[17 * SECTOR:18 * SECTOR]
    assert boot_record[0] == 0 and boot_record[1:6] == b"CD001"
    catalog_extent = struct.unpack_from("<I", boot_record, 71)[0]
    catalog = image[catalog_extent * SECTOR:(catalog_extent + 1) * SECTOR]
    assert catalog[0] == 1 and catalog[4] == 0x55 and catalog[5] == 0xAA
    assert sum(struct.unpack("<16H", catalog[:32])) & 0xFFFF == 0
    assert catalog[32] == 0x88 and catalog[33] == 0
    boot_extent = struct.unpack_from("<I", catalog, 40)[0]
    assert image[boot_extent * SECTOR:boot_extent * SECTOR + len(boot_image)] == boot_image
    assert boot_image[:512][510:512] == b"\x55\xaa"
    assert boot_image[512:512 + len(kernel)] == kernel
    print(f"OS image checks passed: {len(image)} bytes, {len(kernel)} kernel bytes, {len(dataset)} dataset bytes")


if __name__ == "__main__":
    main()
