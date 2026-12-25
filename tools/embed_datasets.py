#!/usr/bin/env python3
import argparse
import ast
import re
import struct
from pathlib import Path

STRING_RE = re.compile(r'"(?:\\.|[^"\\])*"')


def extract_strings(path):
    text = path.read_text(encoding="utf-8")
    match = re.search(r"SEED_[A-Z_]+\[\]\s*=\s*\{", text)
    if not match:
        raise ValueError(f"no seed array in {path}")
    body = text[match.end():]
    end = body.find("\n}")
    if end >= 0:
        body = body[:end]
    values = []
    for line in body.splitlines():
        for literal in STRING_RE.findall(line):
            value = ast.literal_eval(literal)
            if isinstance(value, str):
                values.append(value)
    if not values:
        raise ValueError(f"no strings found in {path}")
    return values


def encode_length(output, length):
    while length >= 255:
        output.append(255)
        length -= 255
    output.append(length)


def emit_sequence(output, literals, offset=None, match_length=0):
    token_position = len(output)
    output.append(0)
    literal_length = len(literals)
    token = min(literal_length, 15) << 4
    if literal_length >= 15:
        encode_length(output, literal_length - 15)
    output.extend(literals)
    if offset is not None:
        encoded_match = match_length - 4
        token |= min(encoded_match, 15)
        output.extend(struct.pack("<H", offset))
        if encoded_match >= 15:
            encode_length(output, encoded_match - 15)
    output[token_position] = token


def hash4(data, position):
    value = int.from_bytes(data[position:position + 4], "little")
    return ((value * 2654435761) & 0xFFFFFFFF) >> 16


def compress(data):
    table = [-1] * 65536
    output = bytearray()
    anchor = 0
    position = 0
    while position + 4 <= len(data):
        previous = table[hash4(data, position)]
        table[hash4(data, position)] = position
        if (previous >= 0 and position - previous <= 65535
                and data[previous:previous + 4] == data[position:position + 4]):
            match_length = 4
            while (position + match_length < len(data)
                   and data[previous + match_length] == data[position + match_length]):
                match_length += 1
            emit_sequence(output, data[anchor:position], position - previous, match_length)
            end = position + match_length
            for update in range(position + 1, min(end, len(data) - 3)):
                table[hash4(data, update)] = update
            position = end
            anchor = end
        else:
            position += 1
    emit_sequence(output, data[anchor:])
    return bytes(output)


def decompress(data, expected_size):
    source = 0
    output = bytearray()
    while source < len(data):
        token = data[source]
        source += 1
        literal_length = token >> 4
        if literal_length == 15:
            while True:
                value = data[source]
                source += 1
                literal_length += value
                if value != 255:
                    break
        output.extend(data[source:source + literal_length])
        source += literal_length
        if source >= len(data):
            break
        offset = int.from_bytes(data[source:source + 2], "little")
        source += 2
        match_length = (token & 15) + 4
        if (token & 15) == 15:
            while True:
                value = data[source]
                source += 1
                match_length += value
                if value != 255:
                    break
        if offset == 0 or offset > len(output):
            raise ValueError("invalid LZ4 offset")
        for _ in range(match_length):
            output.append(output[-offset])
    if len(output) != expected_size:
        raise ValueError("LZ4 size mismatch")
    return bytes(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    values = []
    for source in args.sources:
        values.extend(extract_strings(source))
    payload = b"\0".join(value.encode("utf-8") for value in values) + b"\0"
    raw = struct.pack("<8sII", b"IRISDATA", len(values), len(payload)) + payload
    compressed = compress(raw)
    if decompress(compressed, len(raw)) != raw:
        raise ValueError("dataset compression self-test failed")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "datasets.bin").write_bytes(raw)
    (args.output_dir / "datasets.lz4").write_bytes(compressed)
    (args.output_dir / "dataset_config.h").write_text(
        "#ifndef IRIS_DATASET_CONFIG_H\n"
        "#define IRIS_DATASET_CONFIG_H\n"
        f"#define IRIS_DATASET_RAW_SIZE {len(raw)}u\n"
        f"#define IRIS_DATASET_COUNT {len(values)}u\n"
        "#endif\n",
        encoding="utf-8",
    )
    print(f"embedded {len(values)} sentences: {len(raw)} raw bytes, {len(compressed)} compressed bytes")


if __name__ == "__main__":
    main()
