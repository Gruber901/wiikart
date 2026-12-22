#include <string.h>
#include <unity.h>

#include "wm_proto.h"

static wm_mem_t mem;
static wm_proto_t p;
static wm_report_t r;

void setUp(void)
{
    wm_mem_init_default(&mem);
    wm_proto_init(&p, &mem);
    // drain the initial mode-0x30 data report
    (void)wm_proto_next_report(&p, 0, &r);
}
void tearDown(void) {}

static void feed(const uint8_t *pkt, size_t len) { wm_proto_handle_output(&p, pkt, len); }

static void test_leds_and_rumble(void)
{
    const uint8_t pkt[] = { 0xA2, 0x11, 0x10 };  // LED1, no rumble
    feed(pkt, sizeof(pkt));
    TEST_ASSERT_EQUAL_HEX8(0x1, p.leds);
    TEST_ASSERT_FALSE(p.rumble);
    const uint8_t rum[] = { 0xA2, 0x10, 0x01 };
    feed(rum, sizeof(rum));
    TEST_ASSERT_TRUE(p.rumble);
}

static void test_status_request(void)
{
    p.leds = 0x1;
    p.input.buttons = WM_BTN_A | WM_BTN_LEFT;
    const uint8_t pkt[] = { 0xA2, 0x15, 0x00 };
    feed(pkt, sizeof(pkt));
    TEST_ASSERT_TRUE(wm_proto_next_report(&p, 1, &r));
    const uint8_t expected[] = { 0xA1, 0x20, 0x01, 0x08, 0x10, 0x00, 0x00, 0xC0 };
    TEST_ASSERT_EQUAL_UINT8(sizeof(expected), r.len);
    TEST_ASSERT_EQUAL_HEX8_ARRAY(expected, r.data, sizeof(expected));
}

static void test_ack_only_when_requested(void)
{
    const uint8_t no_ack[] = { 0xA2, 0x11, 0x10 };
    feed(no_ack, sizeof(no_ack));
    TEST_ASSERT_EQUAL_UINT8(0, p.q_count);

    const uint8_t ack[] = { 0xA2, 0x11, 0x12 };
    feed(ack, sizeof(ack));
    TEST_ASSERT_TRUE(wm_proto_next_report(&p, 1, &r));
    const uint8_t expected[] = { 0xA1, 0x22, 0x00, 0x00, 0x11, 0x00 };
    TEST_ASSERT_EQUAL_HEX8_ARRAY(expected, r.data, sizeof(expected));
}

static void test_write_always_acked(void)
{
    uint8_t pkt[2 + 21] = { 0xA2, 0x16, 0x04, 0xB0, 0x00, 0x30, 0x01, 0x08 };
    feed(pkt, sizeof(pkt));
    TEST_ASSERT_TRUE(wm_proto_next_report(&p, 1, &r));
    TEST_ASSERT_EQUAL_HEX8(0x22, r.data[1]);
    TEST_ASSERT_EQUAL_HEX8(0x16, r.data[4]);
    TEST_ASSERT_EQUAL_HEX8(WM_ERR_OK, r.data[5]);
    TEST_ASSERT_EQUAL_HEX8(0x08, mem.camera[0x30]);

    uint8_t ext[2 + 21] = { 0xA2, 0x16, 0x04, 0xA4, 0x00, 0xF0, 0x01, 0x55 };
    feed(ext, sizeof(ext));
    TEST_ASSERT_TRUE(wm_proto_next_report(&p, 1, &r));
    TEST_ASSERT_EQUAL_HEX8(WM_ERR_NAK, r.data[5]);
}

static void test_calibration_read(void)
{
    // read 0x0016, 0x10 bytes: one 16-byte chunk
    const uint8_t pkt[] = { 0xA2, 0x17, 0x00, 0x00, 0x00, 0x16, 0x00, 0x10 };
    feed(pkt, sizeof(pkt));
    TEST_ASSERT_TRUE(wm_proto_next_report(&p, 1, &r));
    TEST_ASSERT_EQUAL_UINT8(23, r.len);
    TEST_ASSERT_EQUAL_HEX8(0x21, r.data[1]);
    TEST_ASSERT_EQUAL_HEX8(0xF0, r.data[4]);   // size 16, no error
    TEST_ASSERT_EQUAL_HEX8(0x00, r.data[5]);
    TEST_ASSERT_EQUAL_HEX8(0x16, r.data[6]);
    TEST_ASSERT_EQUAL_HEX8_ARRAY(&mem.eeprom[0x16], &r.data[7], 16);
    TEST_ASSERT_FALSE(p.read_active);
}

static void test_read_is_chunked(void)
{
    const uint8_t pkt[] = { 0xA2, 0x17, 0x00, 0x00, 0x00, 0x00, 0x00, 0x2A };  // 42 bytes
    feed(pkt, sizeof(pkt));
    TEST_ASSERT_TRUE(wm_proto_next_report(&p, 1, &r));
    TEST_ASSERT_EQUAL_HEX8(0xF0, r.data[4]);
    TEST_ASSERT_EQUAL_HEX8(0x00, r.data[6]);
    TEST_ASSERT_TRUE(wm_proto_next_report(&p, 1, &r));
    TEST_ASSERT_EQUAL_HEX8(0xF0, r.data[4]);
    TEST_ASSERT_EQUAL_HEX8(0x10, r.data[6]);
    TEST_ASSERT_TRUE(wm_proto_next_report(&p, 1, &r));
    TEST_ASSERT_EQUAL_HEX8(0x90, r.data[4]);   // 10 bytes left
    TEST_ASSERT_EQUAL_HEX8(0x20, r.data[6]);
    TEST_ASSERT_FALSE(p.read_active);
}

static void test_read_errors(void)
{
    const uint8_t ext[] = { 0xA2, 0x17, 0x04, 0xA4, 0x00, 0xFA, 0x00, 0x06 };
    feed(ext, sizeof(ext));
    TEST_ASSERT_TRUE(wm_proto_next_report(&p, 1, &r));
    TEST_ASSERT_EQUAL_HEX8(WM_ERR_NAK, r.data[4] & 0x0F);
    TEST_ASSERT_FALSE(p.read_active);

    const uint8_t oob[] = { 0xA2, 0x17, 0x00, 0x00, 0x16, 0xF8, 0x00, 0x10 };
    feed(oob, sizeof(oob));
    TEST_ASSERT_TRUE(wm_proto_next_report(&p, 1, &r));
    TEST_ASSERT_EQUAL_HEX8(WM_ERR_INVALID_ADDRESS, r.data[4] & 0x0F);
}

static void test_mode_31_accel_packing(void)
{
    const uint8_t mode[] = { 0xA2, 0x12, 0x04, 0x31 };  // continuous, buttons+accel
    feed(mode, sizeof(mode));
    TEST_ASSERT_TRUE(p.continuous);

    wm_input_t in = { .buttons = WM_BTN_TWO, .accel = { 0x203, 0x1FE, 0x26A } };
    wm_proto_set_input(&p, &in);
    TEST_ASSERT_TRUE(wm_proto_next_report(&p, 1, &r));
    TEST_ASSERT_EQUAL_UINT8(7, r.len);
    TEST_ASSERT_EQUAL_HEX8(0x31, r.data[1]);
    TEST_ASSERT_EQUAL_HEX8(0x03 << 5, r.data[2]);               // X LSBs
    TEST_ASSERT_EQUAL_HEX8(0x01 | (1 << 5) | (1 << 6), r.data[3]); // Two, Y bit1, Z bit1
    TEST_ASSERT_EQUAL_HEX8(0x80, r.data[4]);
    TEST_ASSERT_EQUAL_HEX8(0x7F, r.data[5]);
    TEST_ASSERT_EQUAL_HEX8(0x9A, r.data[6]);
}

static void test_data_report_sizes(void)
{
    const struct { uint8_t mode, len; } cases[] = {
        { 0x30, 4 }, { 0x31, 7 }, { 0x32, 12 }, { 0x33, 19 }, { 0x34, 23 },
        { 0x35, 23 }, { 0x36, 23 }, { 0x37, 23 }, { 0x3D, 23 },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        TEST_ASSERT_TRUE(wm_proto_build_data(&p, cases[i].mode, &r));
        TEST_ASSERT_EQUAL_UINT8_MESSAGE(cases[i].len, r.len, "report length");
    }
    TEST_ASSERT_FALSE(wm_proto_build_data(&p, 0x3E, &r));

    // IR bytes read as "no dot"
    TEST_ASSERT_TRUE(wm_proto_build_data(&p, 0x33, &r));
    TEST_ASSERT_EQUAL_HEX8(0xFF, r.data[7]);
    TEST_ASSERT_EQUAL_HEX8(0xFF, r.data[18]);
}

static void test_timing(void)
{
    const uint8_t mode[] = { 0xA2, 0x12, 0x04, 0x31 };
    feed(mode, sizeof(mode));
    TEST_ASSERT_TRUE(wm_proto_next_report(&p, 100, &r));    // first report in new mode
    TEST_ASSERT_FALSE(wm_proto_next_report(&p, 105, &r));   // < 10 ms
    TEST_ASSERT_TRUE(wm_proto_next_report(&p, 110, &r));    // continuous period

    // button edge goes out immediately, even inside the period
    wm_input_t in = p.input;
    in.buttons = WM_BTN_B;
    wm_proto_set_input(&p, &in);
    TEST_ASSERT_TRUE(wm_proto_next_report(&p, 111, &r));

    // non-continuous: nothing without a change
    const uint8_t once[] = { 0xA2, 0x12, 0x00, 0x30 };
    feed(once, sizeof(once));
    TEST_ASSERT_TRUE(wm_proto_next_report(&p, 200, &r));
    TEST_ASSERT_FALSE(wm_proto_next_report(&p, 300, &r));
}

static void test_speaker_data_dropped(void)
{
    uint8_t pkt[2 + 21] = { 0xA2, 0x18, 0xA2 };  // ack bit set, still never acked
    feed(pkt, sizeof(pkt));
    TEST_ASSERT_EQUAL_UINT32(1, p.speaker_dropped);
    TEST_ASSERT_EQUAL_UINT8(0, p.q_count);
}

static void test_read_while_busy_acks_error_4(void)
{
    // Real-remote capture: a second 0x17 during a read answers a1 22 BB BB 17 04.
    const uint8_t first[] = { 0xA2, 0x17, 0x00, 0x00, 0x00, 0x00, 0x00, 0x20 };
    const uint8_t second[] = { 0xA2, 0x17, 0x00, 0x00, 0x00, 0x40, 0x00, 0x10 };
    feed(first, sizeof(first));
    feed(second, sizeof(second));
    TEST_ASSERT_TRUE(wm_proto_next_report(&p, 1, &r));
    const uint8_t expected[] = { 0xA1, 0x22, 0x00, 0x00, 0x17, 0x04 };
    TEST_ASSERT_EQUAL_UINT8(sizeof(expected), r.len);
    TEST_ASSERT_EQUAL_HEX8_ARRAY(expected, r.data, sizeof(expected));
    TEST_ASSERT_TRUE(wm_proto_next_report(&p, 1, &r));
    TEST_ASSERT_EQUAL_HEX8(0x21, r.data[1]);   // first read still completes
    TEST_ASSERT_EQUAL_HEX8(0x00, r.data[6]);
}

static void test_real_remote_read_error_bytes(void)
{
    const uint8_t pkt[] = { 0xA2, 0x17, 0x04, 0xA6, 0x00, 0xFA, 0x00, 0x06 };
    feed(pkt, sizeof(pkt));
    TEST_ASSERT_TRUE(wm_proto_next_report(&p, 1, &r));
    const uint8_t expected[23] = { 0xA1, 0x21, 0x00, 0x00, 0xF7, 0x00, 0xFA };
    TEST_ASSERT_EQUAL_UINT8(23, r.len);
    TEST_ASSERT_EQUAL_HEX8_ARRAY(expected, r.data, 23);
}

static void test_report_due_matches_next_report(void)
{
    TEST_ASSERT_FALSE(wm_proto_report_due(&p, 1));
    const uint8_t status[] = { 0xA2, 0x15, 0x00 };
    feed(status, sizeof(status));
    TEST_ASSERT_TRUE(wm_proto_report_due(&p, 1));
    TEST_ASSERT_TRUE(wm_proto_next_report(&p, 1, &r));
    TEST_ASSERT_FALSE(wm_proto_report_due(&p, 1));
}

static void test_neutral_uses_real_calibration(void)
{
    // Calibration block from a real remote's EEPROM.
    const uint8_t cal[WM_CALIB_LEN] = { 0x79, 0x79, 0x7A, 0x10, 0x91, 0x91, 0x92, 0x23, 0x40, 0xE8 };
    memcpy(&mem.eeprom[WM_CALIB_ADDR_0], cal, WM_CALIB_LEN);
    wm_proto_init(&p, &mem);
    TEST_ASSERT_EQUAL_HEX16(0x1E5, p.input.accel[0]);
    TEST_ASSERT_EQUAL_HEX16(0x1E4, p.input.accel[1]);
    TEST_ASSERT_EQUAL_HEX16(0x24B, p.input.accel[2]);
}

int main(void)
{
    UNITY_BEGIN();
    RUN_TEST(test_read_while_busy_acks_error_4);
    RUN_TEST(test_real_remote_read_error_bytes);
    RUN_TEST(test_report_due_matches_next_report);
    RUN_TEST(test_neutral_uses_real_calibration);
    RUN_TEST(test_leds_and_rumble);
    RUN_TEST(test_status_request);
    RUN_TEST(test_ack_only_when_requested);
    RUN_TEST(test_write_always_acked);
    RUN_TEST(test_calibration_read);
    RUN_TEST(test_read_is_chunked);
    RUN_TEST(test_read_errors);
    RUN_TEST(test_mode_31_accel_packing);
    RUN_TEST(test_data_report_sizes);
    RUN_TEST(test_timing);
    RUN_TEST(test_speaker_data_dropped);
    return UNITY_END();
}
