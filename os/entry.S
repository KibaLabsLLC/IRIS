    .section .text.start,"ax",@progbits
    .code32
    .global _start
_start:
    cli
    movl $0x00400000, %esp
    xorl %ebp, %ebp
    movl $kernel_bss_start, %edi
    movl $kernel_bss_end, %ecx
    subl %edi, %ecx
    xorl %eax, %eax
    cld
    rep stosb
    call kernel_main
1:
    cli
    hlt
    jmp 1b
    .section .note.GNU-stack,"",@progbits
