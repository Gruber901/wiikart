// wm_frame: PC <-> ESP32 serial framing (docs/design.md section 3). Pure C.
//
// Frame: A5 5A | type u8 | len u8 | payload | crc16 (LE)
// CRC-16/CCITT-FALSE over type, len and payload. Matches host/wiikart/link.py.
// Bytes outside a frame are reported as text, so a plain serial monitor can
// still type bench-console keys.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "wm_proto.h"

#ifdef __cplusplus
extern "C" {
#endif

#define WM_FRAME_SYNC0        0xA5u
#define WM_FRAME_SYNC1        0x5Au
#define WM_FRAME_MAX_PAYLOAD  48u
#define WM_FRAME_OVERHEAD     6u

// PC -> ESP
#define WM_FRAME_STATE        0x01u
#define WM_FRAME_SYNC         0x02u
#define WM_FRAME_RECONNECT    0x03u
#define WM_FRAME_DISCONNECT   0x04u
// ESP -> PC
#define WM_FRAME_TELEMETRY    0x80u

#define WM_STATE_LEN          10u
#define WM_TELEMETRY_LEN      16u

#define WM_TELEM_HID          0x01u
#define WM_TELEM_CONTINUOUS   0x02u
#define WM_TELEM_RUMBLE       0x04u
#define WM_TELEM_IR           0x08u
#define WM_TELEM_SPEAKER      0x10u
#define WM_TELEM_LINK         0x20u
#define WM_TELEM_DISCOVERABLE 0x40u

typedef enum {
    WM_FRAME_PENDING,  // byte consumed, nothing to report
    WM_FRAME_READY,    // parser.type / payload / len hold a valid frame
    WM_FRAME_BAD,      // bad CRC or length
    WM_FRAME_TEXT,     // byte was outside a frame
} wm_frame_result_t;

typedef struct {
    uint8_t  state;
    uint8_t  type;
    uint8_t  len;
    uint8_t  index;
    uint16_t crc;
    uint8_t  crc_low;
    uint8_t  payload[WM_FRAME_MAX_PAYLOAD];
} wm_frame_parser_t;

typedef struct {
    uint8_t    seq;
    wm_input_t input;
    uint8_t    flags;
} wm_state_msg_t;

typedef struct {
    uint8_t  flags;
    uint8_t  leds;
    uint8_t  mode;
    uint8_t  last_seq;
    uint16_t reports_per_s;
    uint16_t states_per_s;
    uint16_t bad_frames;
    uint8_t  wii_addr[6];
} wm_telemetry_t;

uint16_t wm_crc16(const uint8_t *data, size_t len, uint16_t crc);

void wm_frame_parser_init(wm_frame_parser_t *p);
wm_frame_result_t wm_frame_feed(wm_frame_parser_t *p, uint8_t byte);

// Returns the encoded size, or 0 if len is too large. out needs len + 6 bytes.
size_t wm_frame_encode(uint8_t type, const uint8_t *payload, uint8_t len, uint8_t *out);

// Rejects wrong sizes. Accel is clamped to 10 bits, buttons to real button bits.
bool wm_frame_parse_state(const uint8_t *payload, uint8_t len, wm_state_msg_t *out);

void wm_frame_build_telemetry(const wm_telemetry_t *t, uint8_t out[WM_TELEMETRY_LEN]);

#ifdef __cplusplus
}
#endif
