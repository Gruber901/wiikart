#include "wm_proto.h"

#include <string.h>

// Output report IDs (Wii -> remote)
enum {
    OUT_RUMBLE        = 0x10,
    OUT_LEDS          = 0x11,
    OUT_REPORT_MODE   = 0x12,
    OUT_IR_PCLK       = 0x13,
    OUT_SPEAKER_EN    = 0x14,
    OUT_STATUS_REQ    = 0x15,
    OUT_WRITE_MEM     = 0x16,
    OUT_READ_MEM      = 0x17,
    OUT_SPEAKER_DATA  = 0x18,
    OUT_SPEAKER_MUTE  = 0x19,
    OUT_IR_LOGIC      = 0x1A,
};

// Input report IDs (remote -> Wii)
enum {
    IN_STATUS    = 0x20,
    IN_READ_DATA = 0x21,
    IN_ACK       = 0x22,
};

#define FLAG_RUMBLE   0x01u
#define FLAG_ACK      0x02u
#define FLAG_ENABLE   0x04u

void wm_proto_init(wm_proto_t *p, wm_mem_t *mem)
{
    memset(p, 0, sizeof(*p));
    p->mem = mem;
    p->battery = 0xC0;
    p->mode = 0x30;
    wm_calib_neutral(mem, p->input.accel);     // lying flat: +1 g on Z
}

// ---------------------------------------------------------------- helpers

static void put_buttons(const wm_proto_t *p, uint8_t *dst)
{
    uint16_t b = p->input.buttons & WM_BTN_MASK;
    dst[0] = (uint8_t)(b >> 8);
    dst[1] = (uint8_t)(b & 0xFF);
}

static void begin_report(wm_report_t *out, uint8_t id)
{
    memset(out, 0, sizeof(*out));
    out->data[0] = WM_HID_INPUT_PREFIX;
    out->data[1] = id;
}

static void enqueue(wm_proto_t *p, const wm_report_t *r)
{
    if (p->q_count >= WM_QUEUE_LEN) {
        p->queue_overflows++;
        return;
    }
    uint8_t idx = (uint8_t)((p->q_head + p->q_count) % WM_QUEUE_LEN);
    p->queue[idx] = *r;
    p->q_count++;
}

static void queue_ack(wm_proto_t *p, uint8_t report_id, uint8_t err)
{
    wm_report_t r;
    begin_report(&r, IN_ACK);
    put_buttons(p, &r.data[2]);
    r.data[4] = report_id;
    r.data[5] = err;
    r.len = 6;
    enqueue(p, &r);
}

static void queue_status(wm_proto_t *p)
{
    wm_report_t r;
    wm_proto_build_status(p, &r);
    enqueue(p, &r);
}

static bool valid_mode(uint8_t mode)
{
    return (mode >= 0x30 && mode <= 0x37) || mode == 0x3D;
}

// ---------------------------------------------------------------- builders

void wm_proto_build_status(const wm_proto_t *p, wm_report_t *out)
{
    begin_report(out, IN_STATUS);
    put_buttons(p, &out->data[2]);
    uint8_t lf = (uint8_t)((p->leds & 0x0F) << 4);
    if (p->mem && p->mem->ext_present) lf |= 0x02;
    if (p->speaker_enabled)            lf |= 0x04;
    if (p->ir_enabled)                 lf |= 0x08;
    out->data[4] = lf;
    out->data[5] = 0x00;
    out->data[6] = 0x00;
    out->data[7] = p->battery;
    out->len = 8;
}

bool wm_proto_build_data(const wm_proto_t *p, uint8_t mode, wm_report_t *out)
{
    // payload layout per mode: accel bytes, IR bytes, extension bytes
    uint8_t n_acc = 0, n_ir = 0, n_ext = 0;
    bool has_buttons = true;
    switch (mode) {
    case 0x30: break;
    case 0x31: n_acc = 3; break;
    case 0x32: n_ext = 8; break;
    case 0x33: n_acc = 3; n_ir = 12; break;
    case 0x34: n_ext = 19; break;
    case 0x35: n_acc = 3; n_ext = 16; break;
    case 0x36: n_ir = 10; n_ext = 9; break;
    case 0x37: n_acc = 3; n_ir = 10; n_ext = 6; break;
    case 0x3D: has_buttons = false; n_ext = 21; break;
    default:   return false;
    }

    begin_report(out, mode);
    uint8_t *d = &out->data[2];

    if (has_buttons) {
        put_buttons(p, d);
        if (n_acc) {
            const uint16_t *a = p->input.accel;
            d[0] |= (uint8_t)((a[0] & 0x03) << 5);        // X bits 1:0
            d[1] |= (uint8_t)(((a[1] >> 1) & 0x01) << 5); // Y bit 1
            d[1] |= (uint8_t)(((a[2] >> 1) & 0x01) << 6); // Z bit 1
        }
        d += 2;
    }
    for (uint8_t i = 0; i < n_acc; i++) {
        *d++ = (uint8_t)((p->input.accel[i] >> 2) & 0xFF);
    }
    memset(d, 0xFF, n_ir);  // no IR dots
    d += n_ir;
    memset(d, 0x00, n_ext); // no extension
    d += n_ext;

    out->len = (uint8_t)(d - out->data);
    return true;
}

// ---------------------------------------------------------------- input

void wm_proto_handle_output(wm_proto_t *p, const uint8_t *pkt, size_t len)
{
    if (len == 0) return;
    if (pkt[0] == WM_HID_OUTPUT_PREFIX || pkt[0] == WM_HID_SETREP_PREFIX) {
        pkt++;
        len--;
    }
    if (len < 2) return;

    p->reports_in++;
    const uint8_t id = pkt[0];
    const uint8_t *d = &pkt[1];
    const size_t dlen = len - 1;

    // Byte 0 bit 0 of every output report is the rumble bit.
    p->rumble = (d[0] & FLAG_RUMBLE) != 0;
    const bool ack_requested = (d[0] & FLAG_ACK) != 0;

    switch (id) {
    case OUT_RUMBLE:
        break;

    case OUT_LEDS:
        p->leds = (uint8_t)(d[0] >> 4);
        break;

    case OUT_REPORT_MODE:
        if (dlen < 2) return;
        if (valid_mode(d[1])) {
            p->continuous = (d[0] & FLAG_ENABLE) != 0;
            p->mode = d[1];
            p->data_dirty = true;
            p->data_sent_once = false;  // send the first report in the new mode now
        }
        break;

    case OUT_IR_PCLK:
    case OUT_IR_LOGIC:
        p->ir_enabled = (d[0] & FLAG_ENABLE) != 0;
        break;

    case OUT_SPEAKER_EN:
        p->speaker_enabled = (d[0] & FLAG_ENABLE) != 0;
        break;

    case OUT_SPEAKER_MUTE:
        p->speaker_muted = (d[0] & FLAG_ENABLE) != 0;
        break;

    case OUT_SPEAKER_DATA:
        // MKW streams audio here. Drop it without copying, never ack.
        p->speaker_dropped++;
        return;

    case OUT_STATUS_REQ:
        queue_status(p);
        return;  // the status report is the reply, no ack

    case OUT_WRITE_MEM: {
        // [MM AA AA AA SS D x16]
        if (dlen < 5) return;
        uint32_t addr = ((uint32_t)d[1] << 16) | ((uint32_t)d[2] << 8) | d[3];
        uint8_t size = d[4];
        if (size > 16) size = 16;
        if ((size_t)5 + size > dlen) size = (uint8_t)(dlen - 5);
        uint8_t err = wm_mem_write(p->mem, d[0], addr, &d[5], size);
        queue_ack(p, id, err);  // always acknowledged
        return;
    }

    case OUT_READ_MEM: {
        // [MM AA AA AA SS SS]
        if (dlen < 6) return;
        if (p->read_active) {        // one read at a time, as a real remote
            queue_ack(p, id, WM_ERR_BUSY);
            return;
        }
        uint32_t addr = ((uint32_t)d[1] << 16) | ((uint32_t)d[2] << 8) | d[3];
        uint16_t size = (uint16_t)((d[4] << 8) | d[5]);
        if (size == 0) return;
        p->read_active = true;
        p->read_space = d[0];
        p->read_addr = addr;
        p->read_left = size;
        return;  // replied with 0x21 chunks, no ack
    }

    default:
        // Unknown report: ack with an error if the host asked for one.
        if (ack_requested) queue_ack(p, id, WM_ERR_INVALID_SPACE);
        return;
    }

    if (ack_requested) {
        queue_ack(p, id, WM_ERR_OK);
    }
}

void wm_proto_set_input(wm_proto_t *p, const wm_input_t *in)
{
    if ((in->buttons & WM_BTN_MASK) != (p->input.buttons & WM_BTN_MASK)) {
        // button edges go out immediately
        p->data_sent_once = false;
    }
    if (memcmp(in, &p->input, sizeof(*in)) != 0) {
        p->data_dirty = true;
    }
    p->input = *in;
}

// ---------------------------------------------------------------- output

static void build_read_chunk(wm_proto_t *p, wm_report_t *out)
{
    begin_report(out, IN_READ_DATA);
    put_buttons(p, &out->data[2]);
    out->len = 23;

    const bool eeprom = (p->read_space & 0x0C) == 0;
    uint8_t err;
    uint16_t n = p->read_left > 16 ? 16 : p->read_left;

    if (eeprom && (p->read_addr & 0xFFFF) + p->read_left > WM_EEPROM_SIZE) {
        // Whole request is checked up front, as Dolphin does.
        err = WM_ERR_INVALID_ADDRESS;
    } else {
        err = wm_mem_read(p->mem, p->read_space, p->read_addr, &out->data[7], n);
    }

    out->data[5] = (uint8_t)(p->read_addr >> 8);
    out->data[6] = (uint8_t)(p->read_addr & 0xFF);

    if (err != WM_ERR_OK) {
        // Matches a real remote's capture: a1 21 BB BB F7 AA AA + 16 zero bytes.
        memset(&out->data[7], 0, 16);
        out->data[4] = (uint8_t)(0xF0 | err);
        p->read_active = false;
        p->read_left = 0;
        return;
    }

    out->data[4] = (uint8_t)(((n - 1) << 4) | WM_ERR_OK);
    p->read_addr += n;
    p->read_left = (uint16_t)(p->read_left - n);
    if (p->read_left == 0) {
        p->read_active = false;
    }
}

static bool data_due(const wm_proto_t *p, uint32_t now_ms)
{
    const bool period_elapsed = (uint32_t)(now_ms - p->last_data_ms) >= WM_DATA_PERIOD_MS;
    return !p->data_sent_once || ((p->data_dirty || p->continuous) && period_elapsed);
}

bool wm_proto_report_due(const wm_proto_t *p, uint32_t now_ms)
{
    return p->q_count != 0 || p->read_active || data_due(p, now_ms);
}

bool wm_proto_next_report(wm_proto_t *p, uint32_t now_ms, wm_report_t *out)
{
    if (p->q_count) {
        *out = p->queue[p->q_head];
        p->q_head = (uint8_t)((p->q_head + 1) % WM_QUEUE_LEN);
        p->q_count--;
        return true;
    }

    if (p->read_active) {
        build_read_chunk(p, out);
        return true;
    }

    if (!data_due(p, now_ms)) {
        return false;
    }
    if (!wm_proto_build_data(p, p->mode, out)) {
        return false;
    }
    p->data_sent_once = true;
    p->data_dirty = false;
    p->last_data_ms = now_ms;
    return true;
}
