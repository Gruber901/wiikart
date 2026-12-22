#include <string.h>
#include <unity.h>

#include "wm_frame.h"

static wm_frame_parser_t parser;

void setUp(void) { wm_frame_parser_init(&parser); }
void tearDown(void) {}

static wm_frame_result_t feed_all(const uint8_t *data, size_t len)
{
    wm_frame_result_t last = WM_FRAME_PENDING;
    for (size_t i = 0; i < len; i++) {
        last = wm_frame_feed(&parser, data[i]);
    }
    return last;
}

static void test_crc_check_value(void)
{
    TEST_ASSERT_EQUAL_HEX16(0x29B1, wm_crc16((const uint8_t *)"123456789", 9, 0xFFFF));
}

static void test_python_state_frame_vector(void)
{
    // link.encode_state(7, 0x0108, 0x200, 0x201, 0x268) from host/wiikart/link.py
    const uint8_t frame[] = { 0xA5, 0x5A, 0x01, 0x0A, 0x07, 0x08, 0x01, 0x00, 0x02,
                              0x01, 0x02, 0x68, 0x02, 0x00, 0xB6, 0x6F };
    TEST_ASSERT_EQUAL(WM_FRAME_READY, feed_all(frame, sizeof(frame)));
    TEST_ASSERT_EQUAL_HEX8(WM_FRAME_STATE, parser.type);

    wm_state_msg_t msg;
    TEST_ASSERT_TRUE(wm_frame_parse_state(parser.payload, parser.len, &msg));
    TEST_ASSERT_EQUAL_UINT8(7, msg.seq);
    TEST_ASSERT_EQUAL_HEX16(0x0108, msg.input.buttons);
    TEST_ASSERT_EQUAL_HEX16(0x200, msg.input.accel[0]);
    TEST_ASSERT_EQUAL_HEX16(0x201, msg.input.accel[1]);
    TEST_ASSERT_EQUAL_HEX16(0x268, msg.input.accel[2]);
}

static void test_encode_roundtrip(void)
{
    const uint8_t payload[] = { 1, 2, 3, 0xA5, 0x5A };
    uint8_t out[32];
    size_t n = wm_frame_encode(WM_FRAME_TELEMETRY, payload, sizeof(payload), out);
    TEST_ASSERT_EQUAL_size_t(sizeof(payload) + WM_FRAME_OVERHEAD, n);
    TEST_ASSERT_EQUAL(WM_FRAME_READY, feed_all(out, n));
    TEST_ASSERT_EQUAL_HEX8_ARRAY(payload, parser.payload, sizeof(payload));
}

static void test_text_outside_frames(void)
{
    TEST_ASSERT_EQUAL(WM_FRAME_TEXT, wm_frame_feed(&parser, 'a'));
    TEST_ASSERT_EQUAL(WM_FRAME_TEXT, wm_frame_feed(&parser, '\n'));
}

static void test_bad_crc_then_recovers(void)
{
    uint8_t out[16];
    size_t n = wm_frame_encode(WM_FRAME_SYNC, NULL, 0, out);
    out[n - 1] ^= 0xFF;
    TEST_ASSERT_EQUAL(WM_FRAME_BAD, feed_all(out, n));
    out[n - 1] ^= 0xFF;
    TEST_ASSERT_EQUAL(WM_FRAME_READY, feed_all(out, n));
}

static void test_oversized_length_rejected(void)
{
    const uint8_t bad[] = { 0xA5, 0x5A, 0x01, WM_FRAME_MAX_PAYLOAD + 1 };
    TEST_ASSERT_EQUAL(WM_FRAME_BAD, feed_all(bad, sizeof(bad)));
    TEST_ASSERT_EQUAL(WM_FRAME_TEXT, wm_frame_feed(&parser, 'x'));
}

static void test_repeated_sync_byte(void)
{
    uint8_t out[16];
    size_t n = wm_frame_encode(WM_FRAME_SYNC, NULL, 0, out);
    wm_frame_feed(&parser, 0xA5);
    TEST_ASSERT_EQUAL(WM_FRAME_READY, feed_all(out, n));
}

static void test_state_validation_and_clamps(void)
{
    wm_state_msg_t msg;
    uint8_t p[WM_STATE_LEN] = { 1, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x04, 0xFF, 0x03, 0 };
    TEST_ASSERT_FALSE(wm_frame_parse_state(p, 9, &msg));
    TEST_ASSERT_TRUE(wm_frame_parse_state(p, WM_STATE_LEN, &msg));
    TEST_ASSERT_EQUAL_HEX16(WM_BTN_MASK, msg.input.buttons);
    TEST_ASSERT_EQUAL_UINT16(1023, msg.input.accel[0]);
    TEST_ASSERT_EQUAL_UINT16(1023, msg.input.accel[1]);
    TEST_ASSERT_EQUAL_UINT16(1023, msg.input.accel[2]);
}

static void test_telemetry_layout(void)
{
    wm_telemetry_t t = { .flags = WM_TELEM_HID | WM_TELEM_LINK, .leds = 1, .mode = 0x31,
                         .last_seq = 9, .reports_per_s = 0x0164, .states_per_s = 200,
                         .bad_frames = 2, .wii_addr = { 0, 0x11, 0x22, 0x33, 0x44, 0x55 } };
    uint8_t out[WM_TELEMETRY_LEN];
    wm_frame_build_telemetry(&t, out);
    const uint8_t expected[WM_TELEMETRY_LEN] = { 0x21, 1, 0x31, 9, 0x64, 0x01, 200, 0, 2, 0,
                                                 0, 0x11, 0x22, 0x33, 0x44, 0x55 };
    TEST_ASSERT_EQUAL_HEX8_ARRAY(expected, out, WM_TELEMETRY_LEN);
}

int main(void)
{
    UNITY_BEGIN();
    RUN_TEST(test_crc_check_value);
    RUN_TEST(test_python_state_frame_vector);
    RUN_TEST(test_encode_roundtrip);
    RUN_TEST(test_text_outside_frames);
    RUN_TEST(test_bad_crc_then_recovers);
    RUN_TEST(test_oversized_length_rejected);
    RUN_TEST(test_repeated_sync_byte);
    RUN_TEST(test_state_validation_and_clamps);
    RUN_TEST(test_telemetry_layout);
    return UNITY_END();
}
