#include "vga.h"
#include "font.h"
#include "io.h"

static volatile uint8_t *const framebuffer = (volatile uint8_t *)0x000a0000;

static void sequence_write(uint16_t address, uint8_t index, uint8_t value) {
    outb(address, index);
    outb(address + 1, value);
}

static void set_mode_13h(void) {
    static const uint8_t crtc[25] = {
        0x2d, 0x3f, 0x40, 0x82, 0x54, 0x80, 0xbf, 0x1f,
        0x00, 0x41, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x9c, 0x0e, 0x8f, 0x28, 0x40, 0x96, 0xb9, 0xa3, 0xff
    };
    static const uint8_t ac_palette[16] = {
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x14, 0x07,
        0x38, 0x39, 0x3a, 0x3b, 0x3c, 0x3d, 0x3e, 0x3f
    };
    unsigned int i;

    sequence_write(0x03c4, 0x00, 0x01);
    sequence_write(0x03c4, 0x01, 0x01);
    sequence_write(0x03c4, 0x02, 0x0f);
    sequence_write(0x03c4, 0x03, 0x00);
    sequence_write(0x03c4, 0x04, 0x00);
    sequence_write(0x03c4, 0x06, 0x01);

    for (i = 0; i < 25; ++i) sequence_write(0x03d4, (uint8_t)i, crtc[i]);
    sequence_write(0x03d4, 0x11, 0x0e);

    sequence_write(0x03ce, 0x00, 0x00);
    sequence_write(0x03ce, 0x01, 0x00);
    sequence_write(0x03ce, 0x02, 0x00);
    sequence_write(0x03ce, 0x03, 0x00);
    sequence_write(0x03ce, 0x04, 0x00);
    sequence_write(0x03ce, 0x05, 0x40);
    sequence_write(0x03ce, 0x06, 0x05);
    sequence_write(0x03ce, 0x07, 0x0f);
    sequence_write(0x03ce, 0x08, 0x00);

    for (i = 0; i < 16; ++i) {
        (void)inb(0x03da);
        outb(0x03c0, (uint8_t)i);
        outb(0x03c0, ac_palette[i]);
    }
    (void)inb(0x03da);
    outb(0x03c0, 0x10);
    outb(0x03c0, 0x41);
    (void)inb(0x03da);
    outb(0x03c0, 0x20);
    sequence_write(0x03c4, 0x00, 0x03);
}

static void set_palette(void) {
    static const uint8_t base[16][3] = {
        {0, 0, 0}, {21, 0, 0}, {0, 21, 0}, {21, 21, 0},
        {0, 0, 21}, {21, 0, 21}, {0, 21, 21}, {42, 42, 42},
        {21, 21, 21}, {42, 0, 0}, {0, 42, 0}, {42, 42, 0},
        {0, 0, 42}, {42, 0, 42}, {0, 42, 42}, {63, 63, 63}
    };
    unsigned int i;
    outb(0x03c8, 0);
    for (i = 0; i < 256; ++i) {
        uint8_t r;
        uint8_t g;
        uint8_t b;
        if (i < 16) {
            r = base[i][0];
            g = base[i][1];
            b = base[i][2];
        } else if (i < 232) {
            unsigned int n = i - 16;
            static const uint8_t levels[6] = {0, 12, 25, 37, 50, 63};
            r = levels[(n / 36) % 6];
            g = levels[(n / 6) % 6];
            b = levels[n % 6];
        } else {
            r = (uint8_t)((i - 232) * 63 / 23);
            g = r;
            b = r;
        }
        outb(0x03c9, r);
        outb(0x03c9, g);
        outb(0x03c9, b);
    }
}

void vga_init(void) {
    set_mode_13h();
    set_palette();
    vga_clear(1);
}

void vga_clear(uint8_t color) {
    int i;
    for (i = 0; i < VGA_WIDTH * VGA_HEIGHT; ++i) framebuffer[i] = color;
}

void vga_pixel(int x, int y, uint8_t color) {
    if (x < 0 || y < 0 || x >= VGA_WIDTH || y >= VGA_HEIGHT) return;
    framebuffer[y * VGA_WIDTH + x] = color;
}

void vga_fill_rect(int x, int y, int width, int height, uint8_t color) {
    int row;
    int column;
    for (row = y; row < y + height; ++row) {
        for (column = x; column < x + width; ++column) vga_pixel(column, row, color);
    }
}

void vga_line(int x0, int y0, int x1, int y1, uint8_t color) {
    int dx = x1 >= x0 ? x1 - x0 : x0 - x1;
    int sx = x0 < x1 ? 1 : -1;
    int dy = y1 >= y0 ? -(y1 - y0) : -(y0 - y1);
    int sy = y0 < y1 ? 1 : -1;
    int error = dx + dy;
    for (;;) {
        int twice;
        vga_pixel(x0, y0, color);
        if (x0 == x1 && y0 == y1) break;
        twice = 2 * error;
        if (twice >= dy) {
            error += dy;
            x0 += sx;
        }
        if (twice <= dx) {
            error += dx;
            y0 += sy;
        }
    }
}

void vga_circle(int cx, int cy, int radius, uint8_t color) {
    int x = radius;
    int y = 0;
    int error = 1 - radius;
    if (radius < 0) return;
    while (x >= y) {
        vga_pixel(cx + x, cy + y, color);
        vga_pixel(cx + y, cy + x, color);
        vga_pixel(cx - y, cy + x, color);
        vga_pixel(cx - x, cy + y, color);
        vga_pixel(cx - x, cy - y, color);
        vga_pixel(cx - y, cy - x, color);
        vga_pixel(cx + y, cy - x, color);
        vga_pixel(cx + x, cy - y, color);
        ++y;
        if (error < 0) {
            error += 2 * y + 1;
        } else {
            --x;
            error += 2 * (y - x) + 1;
        }
    }
}

static void draw_char(int x, int y, char c, uint8_t foreground, uint8_t background) {
    const uint8_t *glyph = font_glyph(c);
    int row;
    int column;
    for (row = 0; row < 8; ++row) {
        for (column = 0; column < 8; ++column) {
            uint8_t color = (glyph[row] & (0x80 >> column)) ? foreground : background;
            vga_pixel(x + column, y + row, color);
        }
    }
}

void vga_text(int x, int y, const char *text, uint8_t foreground, uint8_t background) {
    int start_x = x;
    while (*text) {
        if (*text == '\n') {
            x = start_x;
            y += 10;
            ++text;
            continue;
        }
        if (x > VGA_WIDTH - 8) {
            x = start_x;
            y += 10;
        }
        draw_char(x, y, *text, foreground, background);
        x += 8;
        ++text;
    }
}

void vga_boot_frame(uint32_t frame) {
    static const int wave[12] = {0, 25, 45, 60, 64, 60, 45, 25, 0, -25, -45, -60};
    int radius = 12 + (int)(frame % 18) * 3;
    int i;
    vga_clear(1);
    vga_circle(160, 92, radius + 5, 0x03);
    vga_circle(160, 92, radius, 0x0b);
    vga_circle(160, 92, radius / 2, 0x0e);
    for (i = 0; i < 6; ++i) {
        int index = (i * 2 + (int)frame) % 12;
        int x = 160 + wave[index] * radius / 64;
        int y = 92 + wave[(index + 3) % 12] * radius / 64;
        vga_line(160, 92, x, y, (i & 1) ? 0x0a : 0x0e);
    }
    vga_circle(160, 92, 4, 0x0f);
}
