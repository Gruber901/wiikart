#include "wm_bt.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "btstack.h"
#include "driver/gpio.h"
#include "esp_mac.h"

#include "wm_frame.h"
#include "wm_link.h"
#include "wm_proto.h"
#include "wm_ref_data.h"

#define PSM_HID_CONTROL     0x11
#define PSM_HID_INTERRUPT   0x13
#define HID_L2CAP_MTU       185       // value a real remote negotiates
#define WM_NAME             "Nintendo RVL-CNT-01"
#define WM_CLASS_OF_DEVICE  0x002504

// 1 = keep the ESP32's factory address. 0 = clone the real remote's address.
#define WM_USE_FACTORY_ADDR 1

// Scan 22.5 ms out of every 320 ms, so a short Wii sync search finds us quickly.
#define SCAN_INTERVAL       0x0200
#define SCAN_WINDOW         0x0024

#define TICK_MS             2
#define DISCOVERABLE_MS     60000
#define REARM_DELAY_MS      100
#define SYNC_GPIO           GPIO_NUM_0  // devkit BOOT button
#define SYNC_DEBOUNCE_MS    50
#define CONSOLE_HOLD_MS     200
#define CONSOLE_TILT_STEP   16
#define LINK_TIMEOUT_MS     100       // no PC state for this long -> neutral
#define TELEMETRY_MS        50

// HIDP control-channel messages
#define HIDP_HANDSHAKE_OK           0x00
#define HIDP_HANDSHAKE_UNSUPPORTED  0x03
#define HIDP_TYPE_CONTROL           0x1
#define HIDP_TYPE_SET_REPORT        0x5

static wm_mem_t   mem;
static wm_proto_t proto;
static uint8_t    bd_addr_in_use[6];

// A real remote sends a plain inquiry response. BTstack otherwise puts the name
// in Extended Inquiry Response data, so give it an empty block.
static const uint8_t empty_eir[EXTENDED_INQUIRY_RESPONSE_DATA_LEN] = { 0 };

static btstack_packet_callback_registration_t hci_cb;
static btstack_timer_source_t tick_timer;

static uint16_t ctrl_cid;
static uint16_t intr_cid;
static bool     intr_send_requested;
static bool     ctrl_reply_pending;
static uint8_t  ctrl_reply;

static bool     discoverable;
static uint32_t discoverable_until;
static uint8_t  pin[6];               // BTstack keeps this pointer until it is sent
static bool     iac_write_pending;    // answer both general and limited inquiries
static bool     inquiry_type_pending; // switch to interlaced inquiry scan

static bool     sync_was_down;
static uint32_t sync_last_change;

// Bench console: keys typed in a plain serial monitor, ignored while the PC app runs.
static uint16_t console_buttons;
static uint32_t console_release_at;
static int      console_tilt;

// PC link
static bool     link_active;
static uint32_t last_state_ms;
static uint8_t  last_seq;
static uint8_t  wii_addr[6];
static uint32_t next_telemetry_ms;
static uint32_t next_rate_ms;
static uint16_t reports_count;
static uint16_t states_count;
static uint16_t reports_per_s;
static uint16_t states_per_s;
static uint8_t  sent_flags = 0xFF;
static uint8_t  sent_leds = 0xFF;
static uint8_t  sent_mode;

static void link_service(uint32_t now);

static uint8_t  shown_leds = 0xFF;
static uint8_t  shown_mode;
static bool     shown_continuous;

static bool time_reached(uint32_t now, uint32_t when)
{
    return (int32_t)(now - when) >= 0;
}

static void set_discoverable(bool on, uint32_t now)
{
    if (on) {
        discoverable_until = now + DISCOVERABLE_MS;
    }
    if (on != discoverable) {
        discoverable = on;
        gap_discoverable_control(on ? 1 : 0);
        printf("Discoverable: %s\n", on ? "on (60 s)" : "off");
    }
}

// The logs showed the Wii only found us after discoverable had been switched
// off and on again, which re-sends the scan-enable command after the inquiry
// settings are in place. BOOT does that explicitly: off now, on again shortly.
static bool     rearm_pending;
static uint32_t rearm_at;

static void rearm_discoverable(uint32_t now)
{
    if (discoverable) {
        set_discoverable(false, now);
    }
    rearm_pending = true;
    rearm_at = now + REARM_DELAY_MS;
}

static void reset_session(void)
{
    wm_proto_init(&proto, &mem);
    console_buttons = 0;
    console_tilt = 0;
    shown_leds = 0xFF;
    shown_mode = 0;
    shown_continuous = false;
    intr_send_requested = false;
    ctrl_reply_pending = false;
}

static void update_input(void)
{
    wm_input_t in;
    in.buttons = console_buttons;
    wm_calib_neutral(&mem, in.accel);
    int x = (int)in.accel[0] + console_tilt;
    in.accel[0] = (uint16_t)(x < 0 ? 0 : (x > 1023 ? 1023 : x));
    wm_proto_set_input(&proto, &in);
}

static void pump(void)
{
    if (!intr_cid || intr_send_requested) return;
    if (!wm_proto_report_due(&proto, btstack_run_loop_get_time_ms())) return;
    intr_send_requested = true;
    l2cap_request_can_send_now_event(intr_cid);
}

static void show_state_changes(void)
{
    if (proto.leds != shown_leds) {
        shown_leds = proto.leds;
        printf("Wii set LEDs: %c%c%c%c\n",
               (shown_leds & 1) ? '1' : '-', (shown_leds & 2) ? '2' : '-',
               (shown_leds & 4) ? '3' : '-', (shown_leds & 8) ? '4' : '-');
    }
    if (proto.mode != shown_mode || proto.continuous != shown_continuous) {
        shown_mode = proto.mode;
        shown_continuous = proto.continuous;
        printf("Report mode: 0x%02X%s\n", shown_mode, shown_continuous ? " continuous" : "");
    }
}

static void handle_control(const uint8_t *pkt, uint16_t len)
{
    if (len == 0) return;
    const uint8_t type = pkt[0] >> 4;
    if (type == HIDP_TYPE_CONTROL) return;  // e.g. virtual cable unplug: no reply

    if (type == HIDP_TYPE_SET_REPORT && (pkt[0] & 0x03) == 0x02) {
        wm_proto_handle_output(&proto, pkt, len);
        ctrl_reply = HIDP_HANDSHAKE_OK;
    } else {
        ctrl_reply = HIDP_HANDSHAKE_UNSUPPORTED;
    }
    ctrl_reply_pending = true;
    l2cap_request_can_send_now_event(ctrl_cid);
}

static void on_can_send(uint16_t cid)
{
    if (cid == ctrl_cid && ctrl_reply_pending) {
        ctrl_reply_pending = false;
        l2cap_send(ctrl_cid, &ctrl_reply, 1);
        return;
    }
    if (cid != intr_cid) return;

    intr_send_requested = false;
    wm_report_t report;
    if (wm_proto_next_report(&proto, btstack_run_loop_get_time_ms(), &report)) {
        l2cap_send(intr_cid, report.data, report.len);
        reports_count++;
    }
    pump();
}

static void on_channel_opened(const uint8_t *packet)
{
    const uint8_t status = l2cap_event_channel_opened_get_status(packet);
    const uint16_t psm = l2cap_event_channel_opened_get_psm(packet);
    if (status != ERROR_CODE_SUCCESS) {
        printf("L2CAP PSM 0x%02X open failed: 0x%02X\n", psm, status);
        return;
    }
    const uint16_t cid = l2cap_event_channel_opened_get_local_cid(packet);
    if (psm == PSM_HID_CONTROL) {
        ctrl_cid = cid;
    } else if (psm == PSM_HID_INTERRUPT) {
        intr_cid = cid;
        reset_session();
        set_discoverable(false, btstack_run_loop_get_time_ms());
        printf("HID connected\n");
        pump();
    }
}

static void on_channel_closed(uint16_t cid)
{
    if (cid == ctrl_cid) ctrl_cid = 0;
    if (cid == intr_cid) {
        intr_cid = 0;
        reset_session();
        printf("HID disconnected\n");
    }
}

static void packet_handler(uint8_t type, uint16_t channel, uint8_t *packet, uint16_t size)
{
    if (type == L2CAP_DATA_PACKET) {
        if (channel == intr_cid) {
            wm_proto_handle_output(&proto, packet, size);
            show_state_changes();
            pump();
        } else if (channel == ctrl_cid) {
            handle_control(packet, size);
            show_state_changes();
            pump();
        }
        return;
    }
    if (type != HCI_EVENT_PACKET) return;

    bd_addr_t addr;
    switch (hci_event_packet_get_type(packet)) {
    case BTSTACK_EVENT_STATE:
        if (btstack_event_state_get_state(packet) == HCI_STATE_WORKING) {
            gap_local_bd_addr(addr);
            printf("Fake Wiimote up at %s\n", bd_addr_to_str(addr));
            if (memcmp(addr, bd_addr_in_use, BD_ADDR_LEN) != 0) {
                printf("WARNING: controller did not take the requested address\n");
            }
            printf("Address mode: %s\n", WM_USE_FACTORY_ADDR ? "ESP32 factory" : "real remote clone");
            // Discoverable is switched on only after the inquiry settings below
            // have been applied (see the scan-type completion handler).
            iac_write_pending = true;
            inquiry_type_pending = true;
        }
        break;

    case HCI_EVENT_COMMAND_COMPLETE:
        if (hci_event_command_complete_get_command_opcode(packet) ==
            HCI_OPCODE_HCI_WRITE_CURRENT_IAC_LAP_TWO_IACS) {
            printf("Inquiry codes GIAC+LIAC: status 0x%02X\n",
                   hci_event_command_complete_get_return_parameters(packet)[0]);
        } else if (hci_event_command_complete_get_command_opcode(packet) ==
                   HCI_OPCODE_HCI_WRITE_INQUIRY_SCAN_TYPE) {
            printf("Interlaced inquiry scan: status 0x%02X\n",
                   hci_event_command_complete_get_return_parameters(packet)[0]);
            set_discoverable(true, btstack_run_loop_get_time_ms());
        } else if (hci_event_command_complete_get_command_opcode(packet) ==
                   HCI_OPCODE_HCI_WRITE_EXTENDED_INQUIRY_RESPONSE) {
            printf("Extended inquiry data cleared: status 0x%02X\n",
                   hci_event_command_complete_get_return_parameters(packet)[0]);
        }
        break;

    case HCI_EVENT_CONNECTION_REQUEST:
        hci_event_connection_request_get_bd_addr(packet, addr);
        printf("Connection request from %s (class 0x%06" PRIX32 ")\n", bd_addr_to_str(addr),
               hci_event_connection_request_get_class_of_device(packet));
        break;

    case HCI_EVENT_CONNECTION_COMPLETE:
        hci_event_connection_complete_get_bd_addr(packet, addr);
        if (hci_event_connection_complete_get_status(packet) == ERROR_CODE_SUCCESS) {
            memcpy(wii_addr, addr, sizeof(wii_addr));
        }
        printf("Connection to %s: status 0x%02X\n", bd_addr_to_str(addr),
               hci_event_connection_complete_get_status(packet));
        break;

    case HCI_EVENT_DISCONNECTION_COMPLETE:
        printf("Disconnected: reason 0x%02X\n", hci_event_disconnection_complete_get_reason(packet));
        break;

    case HCI_EVENT_LINK_KEY_REQUEST:
        hci_event_link_key_request_get_bd_addr(packet, addr);
        printf("Link key request from %s\n", bd_addr_to_str(addr));
        break;

    case HCI_EVENT_AUTHENTICATION_COMPLETE:
        printf("Authentication: status 0x%02X\n", hci_event_authentication_complete_get_status(packet));
        break;

    case HCI_EVENT_PIN_CODE_REQUEST:
        // Sync-button pairing: PIN = requesting host's address, byte-reversed.
        hci_event_pin_code_request_get_bd_addr(packet, addr);
        reverse_bd_addr(addr, pin);
        printf("PIN request from %s\n", bd_addr_to_str(addr));
        gap_pin_code_response_binary(addr, pin, sizeof(pin));
        break;

    case L2CAP_EVENT_INCOMING_CONNECTION:
        l2cap_accept_connection(l2cap_event_incoming_connection_get_local_cid(packet));
        break;

    case L2CAP_EVENT_CHANNEL_OPENED:
        on_channel_opened(packet);
        break;

    case L2CAP_EVENT_CHANNEL_CLOSED:
        on_channel_closed(l2cap_event_channel_closed_get_local_cid(packet));
        break;

    case L2CAP_EVENT_CAN_SEND_NOW:
        on_can_send(l2cap_event_can_send_now_get_local_cid(packet));
        break;

    default:
        break;
    }
}

static void poll_sync_button(uint32_t now)
{
    const bool down = gpio_get_level(SYNC_GPIO) == 0;
    if (down == sync_was_down || !time_reached(now, sync_last_change + SYNC_DEBOUNCE_MS)) return;
    sync_was_down = down;
    sync_last_change = now;
    if (down) {
        printf("BOOT pressed\n");
        if (!intr_cid) rearm_discoverable(now);
    }
}

static void tick(btstack_timer_source_t *ts)
{
    const uint32_t now = btstack_run_loop_get_time_ms();

    link_service(now);
    if (iac_write_pending && hci_can_send_command_packet_now()) {
        iac_write_pending = false;
        hci_send_cmd(&hci_write_current_iac_lap_two_iacs, 2,
                     GAP_IAC_LIMITED_INQUIRY, GAP_IAC_GENERAL_INQUIRY);
    } else if (inquiry_type_pending && hci_can_send_command_packet_now()) {
        inquiry_type_pending = false;
        hci_send_cmd(&hci_write_inquiry_scan_type, 1);
    }
    poll_sync_button(now);
    if (rearm_pending && time_reached(now, rearm_at)) {
        rearm_pending = false;
        set_discoverable(true, now);
    }
    if (discoverable && time_reached(now, discoverable_until)) {
        set_discoverable(false, now);
    }
    if (!link_active && console_buttons && time_reached(now, console_release_at)) {
        console_buttons = 0;
        update_input();
    }
    pump();

    btstack_run_loop_set_timer(ts, TICK_MS);
    btstack_run_loop_add_timer(ts);
}

// M1 bench console: press keys in the serial monitor.
static void console_key(char c)
{
    uint16_t button = 0;
    switch (c) {
    case 'a': button = WM_BTN_A; break;
    case 'b': button = WM_BTN_B; break;
    case '1': button = WM_BTN_ONE; break;
    case '2': button = WM_BTN_TWO; break;
    case '+': button = WM_BTN_PLUS; break;
    case '-': button = WM_BTN_MINUS; break;
    case 'h': button = WM_BTN_HOME; break;
    // Screen directions for a remote held sideways (Mario Kart): the D-pad is
    // rotated, so physical Right is up on screen, Left is down, Up is left.
    case 'i': button = WM_BTN_RIGHT; break;
    case 'k': button = WM_BTN_LEFT; break;
    case 'j': button = WM_BTN_UP; break;
    case 'l': button = WM_BTN_DOWN; break;
    case 'q': console_tilt -= CONSOLE_TILT_STEP; break;
    case 'e': console_tilt += CONSOLE_TILT_STEP; break;
    case 'r': console_tilt = 0; break;
    case 's': rearm_discoverable(btstack_run_loop_get_time_ms()); return;
    default: return;
    }
    if (button) {
        console_buttons = button;
        console_release_at = btstack_run_loop_get_time_ms() + CONSOLE_HOLD_MS;
    }
    update_input();
    pump();
}

static void on_link_text(char c)
{
    if (!link_active) {
        console_key(c);
    }
}

static void on_link_frame(uint8_t type, const uint8_t *payload, uint8_t len)
{
    const uint32_t now = btstack_run_loop_get_time_ms();
    wm_state_msg_t msg;

    switch (type) {
    case WM_FRAME_STATE:
        if (!wm_frame_parse_state(payload, len, &msg)) return;
        if (!link_active) {
            link_active = true;
            console_buttons = 0;
            console_tilt = 0;
            printf("PC link active\n");
        }
        last_state_ms = now;
        last_seq = msg.seq;
        states_count++;
        wm_proto_set_input(&proto, &msg.input);
        pump();
        break;

    case WM_FRAME_SYNC:
        if (!intr_cid) rearm_discoverable(now);
        break;

    case WM_FRAME_RECONNECT:
        printf("Reconnect is not implemented yet: use BOOT + Wii SYNC\n");
        break;

    case WM_FRAME_DISCONNECT:
        if (intr_cid) l2cap_disconnect(intr_cid);
        if (ctrl_cid) l2cap_disconnect(ctrl_cid);
        break;

    default:
        break;
    }
}

static uint8_t telemetry_flags(void)
{
    uint8_t flags = 0;
    if (intr_cid)              flags |= WM_TELEM_HID;
    if (proto.continuous)      flags |= WM_TELEM_CONTINUOUS;
    if (proto.rumble)          flags |= WM_TELEM_RUMBLE;
    if (proto.ir_enabled)      flags |= WM_TELEM_IR;
    if (proto.speaker_enabled) flags |= WM_TELEM_SPEAKER;
    if (link_active)           flags |= WM_TELEM_LINK;
    if (discoverable)          flags |= WM_TELEM_DISCOVERABLE;
    return flags;
}

static void send_telemetry(uint8_t flags)
{
    const uint32_t bad = wm_link_bad_frames();
    wm_telemetry_t t = {
        .flags = flags,
        .leds = proto.leds,
        .mode = proto.mode,
        .last_seq = last_seq,
        .reports_per_s = reports_per_s,
        .states_per_s = states_per_s,
        .bad_frames = (uint16_t)(bad > 0xFFFF ? 0xFFFF : bad),
    };
    memcpy(t.wii_addr, wii_addr, sizeof(t.wii_addr));

    uint8_t payload[WM_TELEMETRY_LEN];
    wm_frame_build_telemetry(&t, payload);
    wm_link_send(WM_FRAME_TELEMETRY, payload, sizeof(payload));
    sent_flags = flags;
    sent_leds = proto.leds;
    sent_mode = proto.mode;
}

static void link_service(uint32_t now)
{
    wm_link_poll(on_link_frame, on_link_text);

    // Watchdog: a crashed or closed PC app must never leave the accelerator held.
    if (link_active && time_reached(now, last_state_ms + LINK_TIMEOUT_MS)) {
        link_active = false;
        console_buttons = 0;
        console_tilt = 0;
        update_input();
        pump();
        printf("PC link lost: controls released\n");
    }

    if (time_reached(now, next_rate_ms)) {
        next_rate_ms = now + 1000;
        reports_per_s = reports_count;
        states_per_s = states_count;
        reports_count = 0;
        states_count = 0;
    }

    const uint8_t flags = telemetry_flags();
    if (time_reached(now, next_telemetry_ms) || flags != sent_flags ||
        proto.leds != sent_leds || proto.mode != sent_mode) {
        next_telemetry_ms = now + TELEMETRY_MS;
        send_telemetry(flags);
    }
}

void wm_bt_set_identity(void)
{
    esp_err_t err;
#if WM_USE_FACTORY_ADDR
    err = esp_read_mac(bd_addr_in_use, ESP_MAC_BT);
#else
    memcpy(bd_addr_in_use, wm_ref_bd_addr, sizeof(bd_addr_in_use));
    err = esp_iface_mac_addr_set(bd_addr_in_use, ESP_MAC_BT);
#endif
    if (err != ESP_OK) {
        printf("Setting BT address failed: %s\n", esp_err_to_name(err));
    }
}

void wm_bt_start(void)
{
    wm_mem_init_default(&mem);
    wm_mem_load_eeprom(&mem, wm_ref_eeprom, WM_EEPROM_SIZE);
    reset_session();

    const gpio_config_t sync_cfg = {
        .pin_bit_mask = 1ULL << SYNC_GPIO,
        .mode = GPIO_MODE_INPUT,
        .pull_up_en = GPIO_PULLUP_ENABLE,
    };
    gpio_config(&sync_cfg);

    // Legacy PIN pairing, like the real remote.
    gap_ssp_set_enable(0);
    gap_secure_connections_enable(false);
    gap_set_security_mode(GAP_SECURITY_MODE_2);
    gap_set_security_level(LEVEL_0);
    gap_set_bondable_mode(1);

    gap_set_local_name(WM_NAME);
    gap_set_extended_inquiry_response(empty_eir);
    gap_set_class_of_device(WM_CLASS_OF_DEVICE);
    gap_set_default_link_policy_settings(LM_LINK_POLICY_ENABLE_ROLE_SWITCH |
                                         LM_LINK_POLICY_ENABLE_SNIFF_MODE);
    gap_set_allow_role_switch(true);
    hci_set_master_slave_policy(HCI_ROLE_SLAVE);  // the console stays master
    gap_inquiry_set_scan_activity(SCAN_INTERVAL, SCAN_WINDOW);
    gap_set_page_scan_activity(SCAN_INTERVAL, SCAN_WINDOW);

    l2cap_init();
#ifdef ENABLE_BLE
    sm_init();  // required by BTstack's cross-transport key handling
#endif

    sdp_init();
    uint8_t err = sdp_register_service(wm_ref_sdp_hid);
    if (err == ERROR_CODE_SUCCESS) err = sdp_register_service(wm_ref_sdp_pnp);
    if (err != ERROR_CODE_SUCCESS) {
        printf("SDP registration failed: 0x%02X\n", err);
    }

    l2cap_register_service(packet_handler, PSM_HID_CONTROL, HID_L2CAP_MTU, LEVEL_0);
    l2cap_register_service(packet_handler, PSM_HID_INTERRUPT, HID_L2CAP_MTU, LEVEL_0);

    hci_cb.callback = packet_handler;
    hci_add_event_handler(&hci_cb);

    btstack_run_loop_set_timer_handler(&tick_timer, tick);
    btstack_run_loop_set_timer(&tick_timer, TICK_MS);
    btstack_run_loop_add_timer(&tick_timer);

    hci_power_control(HCI_POWER_ON);
}
