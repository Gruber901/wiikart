// wm_link: serial transport to the PC on UART0 (the devkit's USB port).
// All functions run on the BTstack run-loop thread.
#pragma once

#include <stdint.h>

typedef void (*wm_link_frame_cb)(uint8_t type, const uint8_t *payload, uint8_t len);
typedef void (*wm_link_text_cb)(char c);

// Install the UART driver. printf keeps working through it.
void wm_link_init(void);

// Read everything waiting without blocking and dispatch it.
void wm_link_poll(wm_link_frame_cb on_frame, wm_link_text_cb on_text);

void wm_link_send(uint8_t type, const uint8_t *payload, uint8_t len);

// Frames rejected for a bad CRC or length since boot.
uint32_t wm_link_bad_frames(void);
