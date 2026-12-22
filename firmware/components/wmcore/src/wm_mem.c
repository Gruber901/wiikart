#include "wm_mem.h"

#include <string.h>

uint8_t wm_calib_checksum(const uint8_t block[WM_CALIB_LEN])
{
    unsigned sum = 0x55;
    for (unsigned i = 0; i < 9; i++) {
        sum += block[i];
    }
    return (uint8_t)(sum & 0xFF);
}

void wm_calib_build(uint8_t out[WM_CALIB_LEN],
                    const uint16_t zero[3], const uint16_t one[3])
{
    out[0] = (uint8_t)(zero[0] >> 2);
    out[1] = (uint8_t)(zero[1] >> 2);
    out[2] = (uint8_t)(zero[2] >> 2);
    // LSBs: bits 5:4 X, 3:2 Y, 1:0 Z
    out[3] = (uint8_t)(((zero[0] & 3) << 4) | ((zero[1] & 3) << 2) | (zero[2] & 3));
    out[4] = (uint8_t)(one[0] >> 2);
    out[5] = (uint8_t)(one[1] >> 2);
    out[6] = (uint8_t)(one[2] >> 2);
    out[7] = (uint8_t)(((one[0] & 3) << 4) | ((one[1] & 3) << 2) | (one[2] & 3));
    out[8] = 0x00;  // bit 7 motor, bits 6:0 speaker volume
    out[9] = wm_calib_checksum(out);
}

void wm_calib_neutral(const wm_mem_t *mem, uint16_t accel[3])
{
    const uint8_t *b = &mem->eeprom[WM_CALIB_ADDR_0];
    if (wm_calib_checksum(b) != b[9]) {
        b = &mem->eeprom[WM_CALIB_ADDR_1];
        if (wm_calib_checksum(b) != b[9]) {
            accel[0] = WM_ACCEL_ZERO_G << 2;
            accel[1] = WM_ACCEL_ZERO_G << 2;
            accel[2] = WM_ACCEL_ONE_G << 2;
            return;
        }
    }
    accel[0] = (uint16_t)((b[0] << 2) | ((b[3] >> 4) & 3));
    accel[1] = (uint16_t)((b[1] << 2) | ((b[3] >> 2) & 3));
    accel[2] = (uint16_t)((b[6] << 2) | (b[7] & 3));
}

void wm_mem_init_default(wm_mem_t *mem)
{
    memset(mem, 0, sizeof(*mem));
    const uint16_t zero[3] = { WM_ACCEL_ZERO_G << 2, WM_ACCEL_ZERO_G << 2, WM_ACCEL_ZERO_G << 2 };
    const uint16_t one[3]  = { WM_ACCEL_ONE_G << 2,  WM_ACCEL_ONE_G << 2,  WM_ACCEL_ONE_G << 2 };
    uint8_t cal[WM_CALIB_LEN];
    wm_calib_build(cal, zero, one);
    memcpy(&mem->eeprom[WM_CALIB_ADDR_0], cal, WM_CALIB_LEN);
    memcpy(&mem->eeprom[WM_CALIB_ADDR_1], cal, WM_CALIB_LEN);
    // IR calibration (0x0000 / 0x000A) is left zero: no IR emulation yet.
    // A real-remote dump (wm_mem_load_eeprom) replaces all of this.
}

void wm_mem_load_eeprom(wm_mem_t *mem, const uint8_t *data, size_t len)
{
    if (len > WM_EEPROM_SIZE) {
        len = WM_EEPROM_SIZE;
    }
    memcpy(mem->eeprom, data, len);
}

static bool is_register_space(uint8_t space_byte)
{
    return (space_byte & 0x0C) != 0;
}

// Map a register address to its 256-byte slave buffer, or NULL for NAK.
// The slave is selected by the top byte (0xA2 / 0xA4 / 0xA6 / 0xB0); the
// register offset is the low byte (the middle byte is ignored, as on hardware).
static uint8_t *reg_slave(wm_mem_t *mem, uint32_t addr)
{
    switch ((addr >> 16) & 0xFE) {
    case 0xA2: return mem->speaker;
    case 0xB0: return mem->camera;
    case 0xA4: return NULL;  // extension: none emulated yet (always NAK)
    case 0xA6: return NULL;  // MotionPlus: not present
    default:   return NULL;
    }
}

uint8_t wm_mem_read(const wm_mem_t *mem, uint8_t space_byte, uint32_t addr,
                    uint8_t *out, uint16_t len)
{
    if (!is_register_space(space_byte)) {
        addr &= 0xFFFF;
        if (addr + len > WM_EEPROM_SIZE) {
            return WM_ERR_INVALID_ADDRESS;
        }
        memcpy(out, &mem->eeprom[addr], len);
        return WM_ERR_OK;
    }

    const uint8_t *slave = reg_slave((wm_mem_t *)mem, addr);
    if (slave == NULL) {
        return WM_ERR_NAK;
    }
    unsigned off = addr & 0xFF;
    for (uint16_t i = 0; i < len; i++) {
        out[i] = (off + i < WM_REG_SPACE_SIZE) ? slave[off + i] : 0x00;
    }
    return WM_ERR_OK;
}

uint8_t wm_mem_write(wm_mem_t *mem, uint8_t space_byte, uint32_t addr,
                     const uint8_t *data, uint8_t len)
{
    if (len > 16) {
        len = 16;
    }
    if (!is_register_space(space_byte)) {
        addr &= 0xFFFF;
        if (addr + len > WM_EEPROM_SIZE) {
            return WM_ERR_INVALID_ADDRESS;
        }
        memcpy(&mem->eeprom[addr], data, len);
        return WM_ERR_OK;
    }

    uint8_t *slave = reg_slave(mem, addr);
    if (slave == NULL) {
        return WM_ERR_NAK;
    }
    unsigned off = addr & 0xFF;
    for (uint8_t i = 0; i < len && off + i < WM_REG_SPACE_SIZE; i++) {
        slave[off + i] = data[i];
    }
    return WM_ERR_OK;
}
