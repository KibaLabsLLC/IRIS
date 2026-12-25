    .section .rodata,"a",@progbits
    .global iris_dataset_compressed
    .global iris_dataset_compressed_end
iris_dataset_compressed:
    .incbin "datasets.lz4"
iris_dataset_compressed_end:
    .section .note.GNU-stack,"",@progbits
