#include "wm_frame.h"

#include <string.h>

enum { ST_IDLE, ST_SYNC, ST_TYPE, ST_LEN, ST_PAYLOAD, ST_CRC0, ST_CRC1 };

uint16_t wm_crc16(const uint8_t *data, size_t len, uint16_t crc)
{
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint16_t)(data[i] << 8);
        for (int bit = 0; bit < 8; bit++) {
            crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
        }
    }
    return crc;
}

void wm_frame_parser_init(wm_frame_parser_t *p)
{
    memset(p, 0, sizeof(*p));
}

wm_frame_result_t wm_frame_feed(wm_frame_parser_t *p, uint8_t byte)
{
    switch (p->state) {
    case ST_IDLE:
        if (byte == WM_FRAME_SYNC0) {
            p->state = ST_SYNC;
            return WM_FRAME_PENDING;
        }
        return WM_FRAME_TEXT;

    case ST_SYNC:
        if (byte == WM_FRAME_SYNC1) {
            p->state = ST_TYPE;
            p->crc = 0xFFFF;
        } else if (byte != WM_FRAME_SYNC0) {
            p->state = ST_IDLE;
        }
        return WM_FRAME_PENDING;

    case ST_TYPE:
        p->type = byte;
        p->crc = wm_crc16(&byte, 1, p->crc);
        p->state = ST_LEN;
        return WM_FRAME_PENDING;

    case ST_LEN:
        if (byte > WM_FRAME_MAX_PAYLOAD) {
            p->state = ST_IDLE;
            return WM_FRAME_BAD;
        }
        p->len = byte;
        p->index = 0;
        p->crc = wm_crc16(&byte, 1, p->crc);
        p->state = byte ? ST_PAYLOAD : ST_CRC0;
        return WM_FRAME_PENDING;

    case ST_PAYLOAD:
        p->payload[p->index++] = byte;
        p->crc = wm_crc16(&byte, 1, p->crc);
        if (p->index == p->len) {
            p->state = ST_CRC0;
        }
        return WM_FRAME_PENDING;

    case ST_CRC0:
        p->crc_low = byte;
        p->state = ST_CRC1;
        return WM_FRAME_PENDING;

    case ST_CRC1:
    default: {
        const uint16_t got = (uint16_t)(p->crc_low | (byte << 8));
        p->state = ST_IDLE;
        return got == p->crc ? WM_FRAME_READY : WM_FRAME_BAD;
    }
    }
}

size_t wm_frame_encode(uint8_t type, const uint8_t *payload, uint8_t len, uint8_t *out)
{
    if (len > WM_FRAME_MAX_PAYLOAD) {
        return 0;
    }
    out[0] = WM_FRAME_SYNC0;
    out[1] = WM_FRAME_SYNC1;
    out[2] = type;
    out[3] = len;
    if (len) {
        memcpy(&out[4], payload, len);
    }
    const uint16_t crc = wm_crc16(&out[2], (size_t)len + 2, 0xFFFF);
    out[4 + len] = (uint8_t)(crc & 0xFF);
    out[5 + len] = (uint8_t)(crc >> 8);
    return (size_t)len + WM_FRAME_OVERHEAD;
}

static uint16_t read_u16(const uint8_t *p)
{
    return (uint16_t)(p[0] | (p[1] << 8));
}

static uint16_t clamp_accel(uint16_t v)
{
    return v > 1023 ? 1023 : v;
}

bool wm_frame_parse_state(const uint8_t *payload, uint8_t len, wm_state_msg_t *out)
{
    if (len != WM_STATE_LEN) {
        return false;
    }
    out->seq = payload[0];
    out->input.buttons = read_u16(&payload[1]) & WM_BTN_MASK;
    out->input.accel[0] = clamp_accel(read_u16(&payload[3]));
    out->input.accel[1] = clamp_accel(read_u16(&payload[5]));
    out->input.accel[2] = clamp_accel(read_u16(&payload[7]));
    out->flags = payload[9];
    return true;
}

static void write_u16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)(v & 0xFF);
    p[1] = (uint8_t)(v >> 8);
}

void wm_frame_build_telemetry(const wm_telemetry_t *t, uint8_t out[WM_TELEMETRY_LEN])
{
    out[0] = t->flags;
    out[1] = t->leds;
    out[2] = t->mode;
    out[3] = t->last_seq;
    write_u16(&out[4], t->reports_per_s);
    write_u16(&out[6], t->states_per_s);
    write_u16(&out[8], t->bad_frames);
    memcpy(&out[10], t->wii_addr, 6);
}
