#include "input.h"
#include "io.h"

static uint8_t shift_down;
static uint8_t extended_code;
static uint8_t mouse_packet[3];
static int mouse_packet_index;

static int wait_input_empty(void) {
    uint32_t i;
    for (i = 0; i < 100000; ++i) {
        if ((inb(0x64) & 0x02) == 0) return 1;
    }
    return 0;
}

static int wait_output_full(uint8_t *value) {
    uint32_t i;
    for (i = 0; i < 100000; ++i) {
        if (inb(0x64) & 0x01) {
            *value = inb(0x60);
            return 1;
        }
    }
    return 0;
}

static void mouse_write(uint8_t value) {
    if (!wait_input_empty()) return;
    outb(0x64, 0xd4);
    if (!wait_input_empty()) return;
    outb(0x60, value);
}

void keyboard_init(void) {
    uint8_t discarded;
    int i;
    shift_down = 0;
    extended_code = 0;
    for (i = 0; i < 8; ++i) {
        if (!wait_output_full(&discarded)) break;
    }
}

static char scancode_char(uint8_t code) {
    switch (code) {
        case 0x02: return '1';
        case 0x03: return '2';
        case 0x04: return '3';
        case 0x05: return '4';
        case 0x06: return '5';
        case 0x07: return '6';
        case 0x08: return '7';
        case 0x09: return '8';
        case 0x0a: return '9';
        case 0x0b: return '0';
        case 0x0c: return '-';
        case 0x0d: return '=';
        case 0x0f: return '\t';
        case 0x10: return 'q';
        case 0x11: return 'w';
        case 0x12: return 'e';
        case 0x13: return 'r';
        case 0x14: return 't';
        case 0x15: return 'y';
        case 0x16: return 'u';
        case 0x17: return 'i';
        case 0x18: return 'o';
        case 0x19: return 'p';
        case 0x1e: return 'a';
        case 0x1f: return 's';
        case 0x20: return 'd';
        case 0x21: return 'f';
        case 0x22: return 'g';
        case 0x23: return 'h';
        case 0x24: return 'j';
        case 0x25: return 'k';
        case 0x26: return 'l';
        case 0x2c: return 'z';
        case 0x2d: return 'x';
        case 0x2e: return 'c';
        case 0x2f: return 'v';
        case 0x30: return 'b';
        case 0x31: return 'n';
        case 0x32: return 'm';
        case 0x39: return ' ';
        default: return 0;
    }
}

int keyboard_poll(keyboard_event *event) {
    uint8_t status = inb(0x64);
    uint8_t code;
    char ch;
    event->type = INPUT_KEY_NONE;
    event->ch = 0;
    if (!(status & 0x01) || (status & 0x20)) return 0;
    code = inb(0x60);
    if (code == 0xe0) {
        extended_code = 1;
        return 0;
    }
    if (code & 0x80) {
        uint8_t make = code & 0x7f;
        if (make == 0x2a || make == 0x36) shift_down = 0;
        extended_code = 0;
        return 0;
    }
    if (code == 0x2a || code == 0x36) {
        shift_down = 1;
        return 0;
    }
    if (extended_code) {
        extended_code = 0;
        return 0;
    }
    if (code == 0x01) event->type = INPUT_KEY_ESCAPE;
    else if (code == 0x0e) event->type = INPUT_KEY_BACKSPACE;
    else if (code == 0x1c) event->type = INPUT_KEY_ENTER;
    else {
        ch = scancode_char(code);
        if (!ch) return 0;
        if (shift_down && ch >= 'a' && ch <= 'z') ch = (char)(ch - 'a' + 'A');
        event->type = INPUT_KEY_CHAR;
        event->ch = ch;
    }
    return 1;
}

void mouse_init(void) {
    uint8_t discarded;
    int i;
    mouse_packet_index = 0;
    for (i = 0; i < 8; ++i) {
        if (!wait_output_full(&discarded)) break;
    }
    if (wait_input_empty()) outb(0x64, 0xa8);
    mouse_write(0xf4);
}

int mouse_poll(mouse_event *event) {
    uint8_t status = inb(0x64);
    uint8_t value;
    event->dx = 0;
    event->dy = 0;
    event->buttons = 0;
    if (!(status & 0x01) || !(status & 0x20)) return 0;
    if (!wait_output_full(&value)) return 0;
    if (mouse_packet_index == 0) {
        if (!(value & 0x08)) return 0;
        mouse_packet[0] = value;
        mouse_packet_index = 1;
        return 0;
    }
    mouse_packet[mouse_packet_index++] = value;
    if (mouse_packet_index < 3) return 0;
    event->dx = (int8_t)mouse_packet[1];
    event->dy = -(int8_t)mouse_packet[2];
    event->buttons = mouse_packet[0] & 0x07;
    mouse_packet_index = 0;
    return 1;
}
