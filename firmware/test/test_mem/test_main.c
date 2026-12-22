#include <string.h>
#include <unity.h>

#include "wm_mem.h"

static wm_mem_t mem;

void setUp(void) { wm_mem_init_default(&mem); }
void tearDown(void) {}

static void test_default_calibration_matches_dolphin(void)
{
    // Dolphin default: zero-g 0x80, one-g 0x9A, checksum 0xA3
    const uint8_t expected[WM_CALIB_LEN] = { 0x80, 0x80, 0x80, 0x00, 0x9A, 0x9A, 0x9A, 0x00, 0x00, 0xA3 };
    TEST_ASSERT_EQUAL_HEX8_ARRAY(expected, &mem.eeprom[WM_CALIB_ADDR_0], WM_CALIB_LEN);
    TEST_ASSERT_EQUAL_HEX8_ARRAY(expected, &mem.eeprom[WM_CALIB_ADDR_1], WM_CALIB_LEN);
}

static void test_calib_lsb_packing(void)
{
    const uint16_t zero[3] = { 0x201, 0x202, 0x203 };
    const uint16_t one[3]  = { 0x268, 0x269, 0x26A };
    uint8_t c[WM_CALIB_LEN];
    wm_calib_build(c, zero, one);
    TEST_ASSERT_EQUAL_HEX8(0x80, c[0]);
    TEST_ASSERT_EQUAL_HEX8((1 << 4) | (2 << 2) | 3, c[3]);
    TEST_ASSERT_EQUAL_HEX8((0 << 4) | (1 << 2) | 2, c[7]);
    TEST_ASSERT_EQUAL_HEX8(wm_calib_checksum(c), c[9]);
}

static void test_eeprom_read_ok_and_out_of_range(void)
{
    uint8_t buf[16];
    TEST_ASSERT_EQUAL_HEX8(WM_ERR_OK, wm_mem_read(&mem, 0x00, 0x0016, buf, 10));
    TEST_ASSERT_EQUAL_HEX8(0x80, buf[0]);
    TEST_ASSERT_EQUAL_HEX8(WM_ERR_OK, wm_mem_read(&mem, 0x00, 0x16F0, buf, 16));
    TEST_ASSERT_EQUAL_HEX8(WM_ERR_INVALID_ADDRESS, wm_mem_read(&mem, 0x00, 0x16F1, buf, 16));
    TEST_ASSERT_EQUAL_HEX8(WM_ERR_INVALID_ADDRESS, wm_mem_read(&mem, 0x00, 0x1700, buf, 1));
}

static void test_rumble_bit_does_not_select_register_space(void)
{
    uint8_t buf[1];
    // 0x01 = rumble only -> still EEPROM
    TEST_ASSERT_EQUAL_HEX8(WM_ERR_OK, wm_mem_read(&mem, 0x01, 0x0016, buf, 1));
    TEST_ASSERT_EQUAL_HEX8(0x80, buf[0]);
}

static void test_extension_and_motionplus_nak(void)
{
    uint8_t buf[6];
    const uint8_t v = 0x55;
    TEST_ASSERT_EQUAL_HEX8(WM_ERR_NAK, wm_mem_read(&mem, 0x04, 0xA400FA, buf, 6));
    TEST_ASSERT_EQUAL_HEX8(WM_ERR_NAK, wm_mem_read(&mem, 0x04, 0xA600FA, buf, 6));
    TEST_ASSERT_EQUAL_HEX8(WM_ERR_NAK, wm_mem_write(&mem, 0x04, 0xA400F0, &v, 1));
}

static void test_ir_camera_registers_store(void)
{
    const uint8_t sens[9] = { 0x02, 0x00, 0x00, 0x71, 0x01, 0x00, 0xAA, 0x00, 0x64 };
    uint8_t back[9];
    TEST_ASSERT_EQUAL_HEX8(WM_ERR_OK, wm_mem_write(&mem, 0x04, 0xB00000, sens, 9));
    TEST_ASSERT_EQUAL_HEX8(WM_ERR_OK, wm_mem_read(&mem, 0x04, 0xB00000, back, 9));
    TEST_ASSERT_EQUAL_HEX8_ARRAY(sens, back, 9);
    // register offset is the low byte
    const uint8_t one = 0x08;
    TEST_ASSERT_EQUAL_HEX8(WM_ERR_OK, wm_mem_write(&mem, 0x04, 0xB00030, &one, 1));
    TEST_ASSERT_EQUAL_HEX8(0x08, mem.camera[0x30]);
}

static void test_load_eeprom_clamps(void)
{
    static uint8_t big[WM_EEPROM_SIZE + 64];
    memset(big, 0x5A, sizeof(big));
    wm_mem_load_eeprom(&mem, big, sizeof(big));
    TEST_ASSERT_EQUAL_HEX8(0x5A, mem.eeprom[WM_EEPROM_SIZE - 1]);
}

int main(void)
{
    UNITY_BEGIN();
    RUN_TEST(test_default_calibration_matches_dolphin);
    RUN_TEST(test_calib_lsb_packing);
    RUN_TEST(test_eeprom_read_ok_and_out_of_range);
    RUN_TEST(test_rumble_bit_does_not_select_register_space);
    RUN_TEST(test_extension_and_motionplus_nak);
    RUN_TEST(test_ir_camera_registers_store);
    RUN_TEST(test_load_eeprom_clamps);
    return UNITY_END();
}
