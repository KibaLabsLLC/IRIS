#include "dataset.h"
#include "input.h"
#include "io.h"
#include "vga.h"

#define LINE_CAPACITY 64
#define EXCERPT_CAPACITY 160

static char input_line[LINE_CAPACITY];
static int input_length;
static char excerpt[EXCERPT_CAPACITY] = "DATASETS ARE BEING READ";
static uint32_t excerpt_index;
static int cursor_x = 280;
static int cursor_y = 150;
static int previous_buttons;

static char *append_string(char *destination, const char *source) {
    while (*source) *destination++ = *source++;
    return destination;
}

static char *append_uint(char *destination, uint32_t value) {
    char digits[10];
    int count = 0;
    do {
        digits[count++] = (char)('0' + value % 10);
        value /= 10;
    } while (value != 0);
    while (count != 0) *destination++ = digits[--count];
    return destination;
}

static void next_excerpt(void) {
    uint32_t count = dataset_count();
    uint32_t selected;
    if (count == 0) {
        excerpt[0] = 0;
        append_string(excerpt, "DATASET UNAVAILABLE");
        return;
    }
    selected = excerpt_index;
    if (dataset_sentence(selected, excerpt, EXCERPT_CAPACITY) < 0) {
        excerpt[0] = 0;
        append_string(excerpt, "EXCERPT ERROR");
    }
    excerpt_index = (selected + 1) % count;
}

static void draw_cursor(void) {
    int i;
    for (i = -4; i <= 4; ++i) {
        vga_pixel(cursor_x + i, cursor_y, 0x0f);
        vga_pixel(cursor_x, cursor_y + i, 0x0f);
    }
    vga_pixel(cursor_x, cursor_y, 0x00);
}

static void draw_gui(void) {
    char status[96];
    char *p = status;
    vga_clear(1);
    vga_fill_rect(6, 6, 308, 22, 5);
    vga_text(14, 12, "I.R.I.S / OFFLINE KERNEL", 0x0f, 5);
    vga_text(14, 38, "VGA 320X200 / 256 COLORS", 0x0b, 1);
    vga_text(14, 50, "DATASETS EMBEDDED / NO NETWORK", 0x0a, 1);
    p = append_string(p, "DATASET: ");
    p = append_uint(p, dataset_count());
    p = append_string(p, " SENTENCES / ");
    p = append_uint(p, dataset_size());
    p = append_string(p, " BYTES");
    *p = 0;
    vga_text(14, 64, status, 0x07, 1);
    vga_text(14, 84, "INPUT", 0x0e, 1);
    vga_fill_rect(12, 96, 296, 18, 0);
    vga_text(18, 101, "> ", 0x0a, 0);
    vga_text(34, 101, input_line + (input_length > 34 ? input_length - 34 : 0), 0x0f, 0);
    vga_text(14, 126, "CORPUS EXCERPT", 0x0e, 1);
    vga_text(14, 140, excerpt, 0x07, 1);
    vga_text(14, 184, "ENTER: NEXT  ESC: CLEAR", 0x0b, 1);
    draw_cursor();
}

static void boot_delay(void) {
    volatile uint32_t i;
    for (i = 0; i < 40000; ++i) io_wait();
}

static void accept_key(const keyboard_event *event) {
    if (event->type == INPUT_KEY_ENTER) {
        next_excerpt();
        input_length = 0;
        input_line[0] = 0;
    } else if (event->type == INPUT_KEY_ESCAPE) {
        input_length = 0;
        input_line[0] = 0;
    } else if (event->type == INPUT_KEY_BACKSPACE) {
        if (input_length > 0) input_line[--input_length] = 0;
    } else if (event->type == INPUT_KEY_CHAR && input_length < LINE_CAPACITY - 1) {
        if (event->ch >= 32 && event->ch != 127) {
            input_line[input_length++] = event->ch;
            input_line[input_length] = 0;
        }
    }
}

void kernel_main(void) {
    uint32_t frame;
    vga_init();
    for (frame = 0; frame < 24; ++frame) {
        vga_boot_frame(frame);
        vga_text(136, 174, "I.R.I.S", 0x0f, 1);
        boot_delay();
    }
    if (dataset_init() != 0) {
        excerpt[0] = 0;
        append_string(excerpt, "DATASET VALIDATION FAILED");
    } else {
        excerpt[0] = 0;
        append_string(excerpt, "OFFLINE CORPUS READY");
        next_excerpt();
    }
    keyboard_init();
    mouse_init();
    draw_gui();
    for (;;) {
        keyboard_event key;
        mouse_event mouse;
        int changed = 0;
        while (keyboard_poll(&key)) {
            accept_key(&key);
            changed = 1;
        }
        while (mouse_poll(&mouse)) {
            cursor_x += mouse.dx;
            cursor_y += mouse.dy;
            if (cursor_x < 0) cursor_x = 0;
            if (cursor_y < 0) cursor_y = 0;
            if (cursor_x >= VGA_WIDTH) cursor_x = VGA_WIDTH - 1;
            if (cursor_y >= VGA_HEIGHT) cursor_y = VGA_HEIGHT - 1;
            if ((mouse.buttons & 1) && !(previous_buttons & 1)) next_excerpt();
            previous_buttons = mouse.buttons;
            changed = 1;
        }
        if (changed) draw_gui();
    }
}
