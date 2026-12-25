#ifndef IRIS_OS_VGA_H
#define IRIS_OS_VGA_H

#include <stdint.h>

#define VGA_WIDTH 320
#define VGA_HEIGHT 200

void vga_init(void);
void vga_clear(uint8_t color);
void vga_pixel(int x, int y, uint8_t color);
void vga_fill_rect(int x, int y, int width, int height, uint8_t color);
void vga_line(int x0, int y0, int x1, int y1, uint8_t color);
void vga_circle(int cx, int cy, int radius, uint8_t color);
void vga_text(int x, int y, const char *text, uint8_t foreground, uint8_t background);
void vga_boot_frame(uint32_t frame);

#endif
