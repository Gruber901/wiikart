// wm_proto: Wii Remote HID report handling.
// Parses output reports from the Wii (0x10-0x1A) and produces input reports
// (0x20, 0x21, 0x22, 0x30-0x37, 0x3D). Pure C, no BTstack / FreeRTOS.
//
// The BT layer is dumb: it feeds every interrupt-channel packet to
// wm_proto_handle_output() and, whenever it can send, asks
// wm_proto_next_report() for the next packet. Priority: queued status/ack
// replies, then memory-read chunks, then a data report if one is due.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "wm_mem.h"

#ifdef __cplusplus
extern "C" {
#endif

// Core buttons, wiibrew bit layout: wire byte 0 = bits 15..8, byte 1 = bits 7..0.
#define WM_BTN_LEFT   0x0100u
#define WM_BTN_RIGHT  0x0200u
#define WM_BTN_DOWN   0x0400u
#define WM_BTN_UP     0x0800u
#define WM_BTN_PLUS   0x1000u
#define WM_BTN_TWO    0x0001u
#define WM_BTN_ONE    0x0002u
#define WM_BTN_B      0x0004u
#define WM_BTN_A      0x0008u
#define WM_BTN_MINUS  0x0010u
#define WM_BTN_HOME   0x0080u
#define WM_BTN_MASK   0x1F9Fu

#define WM_HID_INPUT_PREFIX   0xA1u   // DATA | Input   (remote -> host)
#define WM_HID_OUTPUT_PREFIX  0xA2u   // DATA | Output  (host -> remote, interrupt channel)
#define WM_HID_SETREP_PREFIX  0x52u   // SET_REPORT | Output (control channel)

#define WM_REPORT_MAX         23u     // 0xA1 + id + 21 data bytes
#define WM_DATA_PERIOD_MS     10u     // ~100 Hz in continuous mode
#define WM_QUEUE_LEN          8u

typedef struct {
    uint16_t buttons;     // WM_BTN_* bits
    uint16_t accel[3];    // 10-bit raw X, Y, Z
} wm_input_t;

typedef struct {
    uint8_t data[WM_REPORT_MAX];
    uint8_t len;
} wm_report_t;

typedef struct {
    wm_mem_t   *mem;

    // Controller state (set by the PC link)
    wm_input_t  input;
    uint8_t     battery;         // 0x20 VV byte

    // State set by the Wii (telemetry)
    uint8_t     leds;            // 4 bits, LED1 = bit 0
    bool        rumble;
    uint8_t     mode;            // data reporting mode, 0x30 after connect
    bool        continuous;
    bool        ir_enabled;
    bool        speaker_enabled;
    bool        speaker_muted;

    // Pending small replies (status / ack)
    wm_report_t queue[WM_QUEUE_LEN];
    uint8_t     q_head;
    uint8_t     q_count;

    // Pending memory read (0x17)
    bool        read_active;
    uint8_t     read_space;
    uint32_t    read_addr;
    uint16_t    read_left;

    // Data report scheduling
    bool        data_dirty;
    bool        data_sent_once;
    uint32_t    last_data_ms;

    // Stats
    uint32_t    reports_in;
    uint32_t    speaker_dropped;
    uint32_t    queue_overflows;
} wm_proto_t;

void wm_proto_init(wm_proto_t *p, wm_mem_t *mem);

// Feed one packet from the Wii. Accepts 0xA2 / 0x52 prefixed packets or a
// bare report starting with the report ID.
void wm_proto_handle_output(wm_proto_t *p, const uint8_t *pkt, size_t len);

// Update controller state; marks a data report as due if anything changed.
void wm_proto_set_input(wm_proto_t *p, const wm_input_t *in);

// True if wm_proto_next_report() would produce a report at now_ms.
bool wm_proto_report_due(const wm_proto_t *p, uint32_t now_ms);

// Fill *out with the next report to send. Returns false if nothing is due.
bool wm_proto_next_report(wm_proto_t *p, uint32_t now_ms, wm_report_t *out);

// Build reports directly (exposed for tests and for an unsolicited status
// report after (re)connect).
void wm_proto_build_status(const wm_proto_t *p, wm_report_t *out);
bool wm_proto_build_data(const wm_proto_t *p, uint8_t mode, wm_report_t *out);

#ifdef __cplusplus
}
#endif
