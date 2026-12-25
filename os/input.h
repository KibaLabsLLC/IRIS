#ifndef IRIS_OS_INPUT_H
#define IRIS_OS_INPUT_H

#include <stdint.h>

#define INPUT_KEY_NONE 0
#define INPUT_KEY_CHAR 1
#define INPUT_KEY_ENTER 2
#define INPUT_KEY_BACKSPACE 3
#define INPUT_KEY_ESCAPE 4

typedef struct {
    int type;
    char ch;
} keyboard_event;

typedef struct {
    int dx;
    int dy;
    int buttons;
} mouse_event;

void keyboard_init(void);
int keyboard_poll(keyboard_event *event);
void mouse_init(void);
int mouse_poll(mouse_event *event);

#endif
