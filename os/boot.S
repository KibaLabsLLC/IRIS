    .ifndef KERNEL_SECTORS
    .equ KERNEL_SECTORS, 0
    .endif
    .ifndef KERNEL_BYTES
    .equ KERNEL_BYTES, 0
    .endif

    .section .text,"ax",@progbits
    .code16
    .global _start
_start:
    cli
    xorw %ax, %ax
    movw %ax, %ds
    movw %ax, %es
    movw %ax, %ss
    movw $0x7c00, %sp
    sti
    movb %dl, boot_drive
    movw $1, kernel_lba
    movw $KERNEL_SECTORS, sectors_left
    cmpw $0, sectors_left
    je disk_error

load_next:
    cmpw $0, sectors_left
    je load_done
    movw kernel_lba, %ax
    xorw %dx, %dx
    movw $18, %bx
    divw %bx
    incw %dx
    movw %dx, sector_number
    xorw %dx, %dx
    movw $2, %bx
    divw %bx
    movw %ax, cylinder_number
    movw %dx, head_number

    movw $0x1000, %ax
    movw %ax, %es
    xorw %bx, %bx
    movb $0x02, %ah
    movb $0x01, %al
    movb cylinder_number, %ch
    movb sector_number, %cl
    movb head_number, %dh
    movb boot_drive, %dl
    int $0x13
    jc disk_error
    cmpb $0, %ah
    jne disk_error

    xorw %ax, %ax
    movw %ax, %ds
    movw kernel_lba, %ax
    decw %ax
    movw %ax, %bx
    shlw $5, %bx
    addw $0x2000, %bx
    movw %bx, %ax
    movw %ax, %es
    movw $0x1000, %ax
    movw %ax, %ds
    xorw %si, %si
    xorw %di, %di
    movw $512, %cx
    cld
    rep movsb
    xorw %ax, %ax
    movw %ax, %ds
    incw kernel_lba
    decw sectors_left
    jmp load_next

load_done:
    inb $0x92, %al
    orb $0x02, %al
    andb $0xfe, %al
    outb %al, $0x92
    cli
    lgdt gdt_descriptor
    movl %cr0, %eax
    orl $1, %eax
    movl %eax, %cr0
    ljmpl $0x08, $protected_mode

    .code32
protected_mode:
    movw $0x10, %ax
    movw %ax, %ds
    movw %ax, %es
    movw %ax, %fs
    movw %ax, %gs
    movw %ax, %ss
    movl $0x00400000, %esp
    cld
    movl $KERNEL_BYTES, %ecx
    movl $0x00020000, %esi
    movl $0x00100000, %edi
    rep movsb
    ljmpl $0x08, $0x00100000

disk_error:
    .code16
    xorw %ax, %ax
    movw %ax, %ds
    movw $disk_message, %si
print_error:
    lodsb
    testb %al, %al
    jz error_halt
    movb $0x0e, %ah
    xorw %bx, %bx
    int $0x10
    jmp print_error
error_halt:
    cli
    hlt
    jmp error_halt

    .section .rodata,"a",@progbits
disk_message:
    .asciz "IRIS disk read error"

    .section .data,"aw",@progbits
    .align 2
boot_drive:
    .byte 0
    .byte 0
kernel_lba:
    .word 1
sectors_left:
    .word KERNEL_SECTORS
cylinder_number:
    .word 0
sector_number:
    .word 1
head_number:
    .word 0
    .align 8
gdt_start:
    .quad 0
gdt_code:
    .quad 0x00cf9a000000ffff
gdt_data:
    .quad 0x00cf92000000ffff
gdt_end:
gdt_descriptor:
    .word gdt_end - gdt_start - 1
    .long gdt_start

    .section .signature,"a",@progbits
    .word 0xaa55
    .section .note.GNU-stack,"",@progbits
