// wm_bt: Bluetooth Classic side of the fake Wii Remote (BTstack).
#pragma once

// Set the cloned BD address. Must run before btstack_init().
void wm_bt_set_identity(void);

// Configure GAP, SDP and L2CAP, then power on. Call before the run loop starts.
void wm_bt_start(void);
