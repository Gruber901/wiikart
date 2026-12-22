// WiiKart firmware entry point: ESP32 as a Wii Remote.
#include "btstack_port_esp32.h"
#include "btstack_run_loop.h"

#include "wm_bt.h"
#include "wm_link.h"

void app_main(void)
{
    wm_bt_set_identity();   // must happen before the BT controller starts

    btstack_init();
    wm_link_init();         // PC link on the USB serial port

    wm_bt_start();
    btstack_run_loop_execute();
}
