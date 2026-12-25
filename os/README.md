# I.R.I.S bare-metal companion OS

This directory contains a separate 32-bit x86 companion target. It does not port or modify the hosted C++ cognitive engine, and it does not remove the model's `src/headspace.*` implementation. The companion kernel has no WebUI, socket code, filesystem dependency, or runtime download path.

## Build

Requirements are GCC with 32-bit freestanding support, binutils, make, and Python 3. NASM, GRUB, xorriso, and QEMU are not needed to build the image.

```bash
make os        # output/iris-os.iso
make os-check  # validate ISO9660, El Torito, and embedded payloads
make os-clean
```

The build uses GNU assembly and a small ISO9660/El Torito writer in `tools/make_iso.py`. Intermediate files are written to `build/os/`; the boot image and ISO are generated artifacts.

## Boot and kernel

`boot.S` is a BIOS boot sector for a floppy-emulated El Torito image. It reads the kernel with legacy CHS BIOS calls, enables A20, enters protected mode, relocates the kernel to 1 MiB, and enters the C kernel. `entry.S` clears BSS and calls `kernel_main`.

The kernel programs VGA mode 13h directly: 320×200 pixels, 256 colors, a software DAC palette, and an 8×8 font. This is bare-metal VGA, not Linux DRM. The boot animation draws rotating iris rings and blades before the GUI starts.

The GUI provides a keyboard input line, a mouse cursor, and corpus excerpts. Enter or a mouse click selects the next excerpt; Escape clears the input. Keyboard and PS/2 mouse drivers poll the controller without requiring an IDT or hosted input service. No headspace view is included in this GUI.

## Embedded datasets

`tools/embed_datasets.py` extracts the existing `SEED_MODERN` and `SEED_BOOK` strings at build time. It writes:

- `datasets.bin`: the raw ISO9660 `DATASETS.BIN;1` payload
- `datasets.lz4`: the compressed payload linked into the kernel
- `dataset_config.h`: generated sizes and sentence count

The current build embeds 5,963 sentences. The kernel decompresses and validates the payload in BSS, then serves sentences locally. Building the ISO therefore does not require network access, and running the companion kernel does not fetch datasets.

## GitHub Actions release

`.github/workflows/iris-iso.yml` builds and validates the ISO on branch pushes and pull requests, and uploads it as an Actions artifact. A release is created only for a pushed `v*` tag or a manual workflow dispatch with an existing `release_tag`. The release job uploads `iris-os.iso` to that tag's GitHub release and can replace the asset on a rerun. The workflow uses the GitHub token with write permission only in the release job.

## Run

On a machine with QEMU installed, the image can be tried with:

```bash
qemu-system-i386 -cdrom output/iris-os.iso
```

Hardware boot testing was not available in the build sandbox. `make os-check` verifies the ISO structure and exact embedded bytes; it is not a substitute for an emulator or physical-machine boot test.
