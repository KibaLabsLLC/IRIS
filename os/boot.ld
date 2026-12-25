OUTPUT_FORMAT("elf32-i386")
OUTPUT_ARCH(i386)
SECTIONS
{
    . = 0x7c00;
    .text : { *(.text*) }
    .rodata : { *(.rodata*) }
    .data : { *(.data*) }
    . = 0x7dfe;
    .signature : { *(.signature) }
    /DISCARD/ : { *(.comment) *(.note*) *(.eh_frame*) *(.bss*) }
}
