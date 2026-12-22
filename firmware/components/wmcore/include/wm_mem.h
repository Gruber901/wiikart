// wm_mem: Wii Remote EEPROM image and I2C register spaces.
// Pure C, no BTstack / FreeRTOS dependencies (host-testable).
//
// References: wiibrew "Wiimote" (EEPROM Memory, Control Registers),
//             Dolphin Source/Core/Core/HW/WiimoteEmu/ (WiimoteEmu.cpp, I2CBus).
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WM_EEPROM_SIZE      0x1700u   // 0x0000-0x16FF readable, beyond -> error 8
#define WM_REG_SPACE_SIZE   0x100u    // one I2C slave = 256 registers

// Address-space selector bits in byte 0 of reports 0x16 / 0x17.
#define WM_SPACE_EEPROM     0x00u
#define WM_SPACE_REGISTER   0x04u     // bit 2 set (bit 3 is also accepted)

// Error codes used in 0x21 (low nibble of SE) and 0x22 (EE).
#define WM_ERR_OK               0x00u
#define WM_ERR_BUSY             0x04u  // 0x17 read while one is running (seen on a real remote)
#define WM_ERR_INVALID_SPACE    0x06u
#define WM_ERR_NAK              0x07u  // nothing at that I2C address (no extension / M+)
#define WM_ERR_INVALID_ADDRESS  0x08u  // EEPROM read past 0x16FF

// Default accelerometer calibration (8-bit, as Dolphin's WiimoteEmu).
#define WM_ACCEL_ZERO_G     0x80u
#define WM_ACCEL_ONE_G      0x9Au

#define WM_CALIB_ADDR_0     0x0016u
#define WM_CALIB_ADDR_1     0x0020u
#define WM_CALIB_LEN        10u

typedef struct {
    uint8_t eeprom[WM_EEPROM_SIZE];
    uint8_t speaker[WM_REG_SPACE_SIZE];   // 0xA2xxxx (I2C slave 0x51)
    uint8_t camera[WM_REG_SPACE_SIZE];    // 0xB0xxxx (I2C slave 0x58)
    bool    ext_present;                  // 0xA4xxxx (slave 0x52); false = NAK
} wm_mem_t;

// Build a 10-byte accelerometer calibration block.
// zero/one are 10-bit values (8-bit value << 2 | lsbs).
void wm_calib_build(uint8_t out[WM_CALIB_LEN],
                    const uint16_t zero[3], const uint16_t one[3]);

// (sum of bytes 0..8 + 0x55) & 0xFF
uint8_t wm_calib_checksum(const uint8_t block[WM_CALIB_LEN]);

// Resting-flat accel values (zero-g X/Y, one-g Z) from the EEPROM calibration.
// Uses the block at 0x16, then 0x20; falls back to defaults if both are invalid.
void wm_calib_neutral(const wm_mem_t *mem, uint16_t accel[3]);

// Zero everything and write the default calibration at 0x16 and 0x20.
void wm_mem_init_default(wm_mem_t *mem);

// Replace the EEPROM with a dump from a real remote (len is clamped to WM_EEPROM_SIZE).
void wm_mem_load_eeprom(wm_mem_t *mem, const uint8_t *data, size_t len);

// Read len bytes. space_byte is byte 0 of the 0x17 report (rumble bit ignored),
// addr is the 24-bit offset. Returns a WM_ERR_* code; on error nothing is copied.
// For register reads that would run past 0xFF of a slave, the tail reads 0x00.
uint8_t wm_mem_read(const wm_mem_t *mem, uint8_t space_byte, uint32_t addr,
                    uint8_t *out, uint16_t len);

// Write len (<=16) bytes. Returns a WM_ERR_* code for the 0x22 ack.
uint8_t wm_mem_write(wm_mem_t *mem, uint8_t space_byte, uint32_t addr,
                     const uint8_t *data, uint8_t len);

#ifdef __cplusplus
}
#endif
