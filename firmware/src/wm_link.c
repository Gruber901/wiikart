#include "wm_link.h"

#include <stdio.h>
#include <unistd.h>

#include "driver/uart.h"
#include "driver/uart_vfs.h"
#include "esp_err.h"
#include "sdkconfig.h"

#include "wm_frame.h"

#define LINK_UART       CONFIG_ESP_CONSOLE_UART_NUM
#define LINK_BAUD       921600   // boot messages before this point stay at 115200
#define LINK_RX_BUFFER  1024
#define LINK_TX_BUFFER  4096

static wm_frame_parser_t parser;
static uint32_t bad_frames;

void wm_link_init(void)
{
    fflush(stdout);
    fsync(fileno(stdout));
    wm_frame_parser_init(&parser);
    ESP_ERROR_CHECK(uart_driver_install(LINK_UART, LINK_RX_BUFFER, LINK_TX_BUFFER, 0, NULL, 0));
    uart_vfs_dev_use_driver(LINK_UART);
    ESP_ERROR_CHECK(uart_set_baudrate(LINK_UART, LINK_BAUD));
}

void wm_link_poll(wm_link_frame_cb on_frame, wm_link_text_cb on_text)
{
    uint8_t buf[128];
    int n;
    do {
        n = uart_read_bytes(LINK_UART, buf, sizeof(buf), 0);
        for (int i = 0; i < n; i++) {
            switch (wm_frame_feed(&parser, buf[i])) {
            case WM_FRAME_READY:
                on_frame(parser.type, parser.payload, parser.len);
                break;
            case WM_FRAME_BAD:
                bad_frames++;
                break;
            case WM_FRAME_TEXT:
                on_text((char)buf[i]);
                break;
            default:
                break;
            }
        }
    } while (n == (int)sizeof(buf));
}

void wm_link_send(uint8_t type, const uint8_t *payload, uint8_t len)
{
    uint8_t frame[WM_FRAME_MAX_PAYLOAD + WM_FRAME_OVERHEAD];
    const size_t size = wm_frame_encode(type, payload, len, frame);
    if (size) {
        uart_write_bytes(LINK_UART, frame, size);
    }
}

uint32_t wm_link_bad_frames(void)
{
    return bad_frames;
}
