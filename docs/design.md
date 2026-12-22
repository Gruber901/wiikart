# WiiKart — Phase 1 & 2 Plan

Play Mario Kart Wii on a real Wii, driven from a PC keyboard, using an
ESP32-WROOM-32 that pretends to be a Wii Remote over Bluetooth Classic.
Phase 3 (autopilot) builds on the logging designed in here.

```
PC (Python)  --USB serial 921600-->  ESP32 (fake Wiimote)  --BT Classic HID-->  Wii
  keyboard, HUD, logging               dumb packer: state -> HID reports
  <-- telemetry (LEDs, rumble, mode) --
```

**Design rule:** the ESP32 stays dumb. The PC decides *what* the Wiimote is
doing (buttons + raw accelerometer values); the ESP32 only speaks the
Wiimote protocol. Mapping/tuning changes never require reflashing, and the
PC log records exactly what was sent (needed for Phase 3).

---

## 0. Decisions / unknowns to settle first

| Question | Why it matters |
|---|---|
| Do you have a real Wiimote? | Clone its BD address + EEPROM (calibration). Biggest de-risk for the Wii accepting us. |
| Wii model: original RVL-001 (has GameCube ports) or Family/Mini? | GC ports = a wired Plan B (see Risks). |
| PC OS? | Linux makes the bench-test host (hid-wiimote / xwiishow) trivial. Windows: use a Linux live USB or a Raspberry Pi as the test host. |
| ESP-IDF version | Plan assumes ESP-IDF v5.x + BTstack. |

If no real Wiimote: use a Nintendo OUI for the address (e.g. `00:17:AB`,
`00:19:1D`, `00:1F:32` — verify against the IEEE OUI list) and Dolphin's
default EEPROM/calibration.

---

## 1. Repo layout

```
wiikart/
  docs/design.md
  firmware/                    PlatformIO project (framework = espidf)
    platformio.ini             envs: esp32dev (firmware), native (unit tests)
    third_party/btstack/       vendored BTstack v1.8.3
    components/
      btstack_config/          our btstack_config.h
      wmcore/                  pure C, no BT deps (also a PlatformIO lib for native tests)
        wm_proto.c/.h          parse output reports, build input reports
        wm_mem.c/.h            EEPROM image + register spaces (0xA2/0xA4/0xA6/0xB0)
    src/
      main.c                   init: BT address, NVS, tasks
      wm_bt.c/.h               BTstack: GAP, SDP, HID device (PSM 0x11/0x13), pairing, reconnect
      wm_link.c/.h             UART framing from/to PC
      wm_state.h               shared controller state (single writer, mutex/critical section)
    test/                      Unity tests for wmcore (`pio test -e native`)
    ref/                       real-Wiimote captures: SDP record, eeprom.bin, btmon logs
  host/
    wiikart/
      link.py                  serial framing, CRC, watchdog heartbeat
      wiimote.py               state model: button bits, tilt -> accel, gesture macros
      keyboard.py              key map, steering smoothing
      ui.py                    pygame window: focus capture + HUD (LEDs, rumble, link stats)
      logger.py                timestamped log of every packet sent
    config.toml                key bindings + tuning constants
    tools/
      dump_eeprom.py           (if real Wiimote) dump 0x0000–0x16FF via hidraw
      fake_wii_init.py         replay the Wii's init sequence against the ESP32 from a PC
```

Keep `wm_proto` and `wm_mem` free of BTstack/FreeRTOS includes so they can be
unit-tested on the PC. That's where most protocol bugs will be.

---

## 2. Phase 1 — ESP32 as a Wiimote

### 2.1 Toolchain (Milestone M0)

**Built with PlatformIO** (`firmware/platformio.ini`, `framework = espidf`):

1. PlatformIO Core (VS Code extension or `pip install platformio`). The env pins
   `espressif32@7.0.0` with ESP-IDF **6.0.0** (`framework-espidf@4.60000.0`).
   IDF 5.5 packages don't work with this platform's builder (it needs IDF 6 files).
   The top-level CMake also disables the IDF component manager, which breaks under PlatformIO.
2. BTstack **v1.8.3** is vendored in `firmware/third_party/btstack`. Since BTstack
   v1.7 there is no `integrate_btstack.py`. The top-level `CMakeLists.txt` sets
   `BTSTACK_ROOT` and includes `BTstack_project.cmake`, which adds the port's
   `btstack` component. Our own `components/btstack_config` overrides the port's config.
3. `sdkconfig.defaults` turns Bluedroid off and leaves the controller in **dual mode**.
   BTstack's component only compiles `src/classic` when `CONFIG_BTDM_CTRL_MODE_BTDM` is
   set, so BR/EDR-only mode can't be used without patching it.
4. `src/` temporarily holds BTstack's **`hid_keyboard_demo`** (it's an HID *device*
   example, the same role we need). Use `pio run -t upload`, then `pio device monitor`,
   then pair it with a PC and type.
5. Host unit tests for `components/wmcore`: `pio test -e native`. These need a host
   gcc on PATH (on Windows: MSYS2 `mingw-w64-ucrt-x86_64-gcc`).

**Done when:** the demo types characters on a PC.

> BTstack is free for non-commercial/open-source use; fine for this hobby project.

### 2.2 Identity (Milestone M1a)

- **BD address:** set before BT init. Either `esp_iface_mac_addr_set(mac, ESP_MAC_BT)`
  (IDF 5.x) or `esp_base_mac_addr_set()` with base = desired − 2. Print the
  address at boot to confirm.
- **Name:** `Nintendo RVL-CNT-01`.
- **Class of Device:** `0x002504`.
- **SDP:** replace the keyboard demo's HID record with the Wiimote's HID
  SDP record + HID descriptor. Reference: Dolphin
  `Source/Core/Core/IOS/USB/Bluetooth/WiimoteHIDAttr.cpp` (and/or a dump from
  your real remote via `sdptool records <addr>`).
- **Pairing:** disable SSP (`gap_ssp_set_enable(0)`) → legacy PIN pairing.
  On `HCI_EVENT_PIN_CODE_REQUEST`, reply with the **requesting host's
  BD address, byte-reversed, as a 6-byte binary PIN** (this is what the Wii
  uses for red-button sync). If BTstack lacks a binary-PIN helper, send
  `hci_pin_code_request_reply` directly with `hci_send_cmd`.
- **Allow role switch**; the Wii may ask to be master.
- **Sync button:** the devkit's BOOT button (GPIO0) → enter discoverable +
  connectable for ~20 s (like the real red sync button). Also triggerable
  from the PC.

### 2.3 Protocol (Milestone M1b)

All reports travel on the **interrupt channel (PSM 0x13)**.
Host→remote data is prefixed `0xA2`, remote→host `0xA1`.

**Output reports to handle (Wii → us).** Byte 0 bit 0 of *every* output
report = rumble; bit 1 = "acknowledge requested".

| ID | Meaning | Our action |
|---|---|---|
| 0x10 | rumble | store rumble bit → telemetry |
| 0x11 | LEDs (high nibble) | store → telemetry (player number) |
| 0x12 | reporting mode `[TT MM]`, TT bit 2 = continuous | switch input report format |
| 0x13 / 0x1A | IR camera enable | store flag; ack if requested |
| 0x14 / 0x19 | speaker enable / mute | store flag; ack if requested |
| 0x15 | status request | send 0x20 |
| 0x16 | write memory `[AA AA AA SS D×16]` | write to `wm_mem`; **always** reply 0x22 |
| 0x17 | read memory `[AA AA AA SS SS]` | reply with 0x21 chunks of ≤16 bytes |
| 0x18 | speaker data | **drop cheaply** (MKW streams audio here, don't let it stall the loop) |

Address byte 0 bit 2 set = register space, clear = EEPROM.

**Input reports (us → Wii):**

- `0x20` status: `[BB BB LF 00 00 VV]`. LF: bit1 = extension connected (0 for now), bit3 = IR enabled, bits 4–7 = LEDs. VV = battery (e.g. 0xC0).
- `0x21` read data: `[BB BB SE AA AA D×16]`. S = size−1 (high nibble), E = error (low nibble: 0 ok, 7 nothing there, 8 bad address). AA AA = low 16 bits of the chunk address.
- `0x22` ack: `[BB BB RR EE]`.
- Data reports: implement **all** of 0x30–0x37 and 0x3D generically from (buttons, accel, IR, ext) so whatever mode the game asks for works. IR "no dot" = `0xFF` bytes; ext = zeros.

**Core button bits** (BB = 2 bytes):

```
byte0: b0 D-Left  b1 D-Right  b2 D-Down  b3 D-Up  b4 Plus   (b5-6 accel X LSBs)
byte1: b0 Two     b1 One      b2 B       b3 A     b4 Minus  (b5 accel Y b1, b6 accel Z b1)  b7 Home
```

Accel in 0x31 = 3 bytes (X, Y, Z upper 8 bits of 10-bit values), with LSBs
tucked into the button bytes as above.

**Memory (`wm_mem`):**

- EEPROM: 0x1700-byte array (0x0000–0x16FF; beyond → error 8). Fill from a
  real-remote dump if available; otherwise zeros + a valid calibration block.
- Calibration at 0x0016 (repeated at 0x0020): zero-g X/Y/Z, LSBs, one-g X/Y/Z,
  LSBs, …, checksum = (sum of first 9 bytes + 0x55) & 0xFF. Defaults:
  zero-g ≈ 0x80, one-g ≈ 0x9A (8-bit), matching Dolphin.
- Register reads of 0xA4xxxx (extension) and 0xA6xxxx (MotionPlus) with
  nothing attached → error 7. Writes to 0xB0xxxx (IR camera) → store and ack OK.
- When unsure, **match Dolphin's `WiimoteEmu` behavior** (`Source/Core/Core/HW/WiimoteEmu/`).

**Report timing:** send data reports on BTstack's can-send-now event at a
fixed ~100 Hz (every 10 ms), and immediately on button change. Never queue
more than one pending report; always send the freshest state.

**Done when (M1):** a Linux PC with BlueZ connects to the ESP32, the
`hid-wiimote` kernel driver binds to it, and `xwiishow` shows buttons and
accel changing from PC-commanded state. `fake_wii_init.py` (status request,
calibration read, mode 0x31, LED set) runs clean.

### 2.4 First contact with the Wii (Milestone M2)

1. Wii on, open the SD door, press red sync. Press BOOT on the ESP32.
2. Watch the HCI log: inquiry → connection → PIN request → L2CAP 0x11 then 0x13 → 0x11 LED report → 0x15/0x17 reads.
3. **Done when:** the Wii sets a player LED (0x11 arrives) and buttons work.

**Wii Menu caveat:** the Wii Menu is mostly pointer-driven and we have no IR
yet. For now, boot into MKW with a real remote or GameCube controller, then
connect the ESP32. (IR pointer emulation is a Phase 2 stretch goal.)

### 2.5 Reconnect after power cycle (Milestone M3)

- Persist the Wii's address + link key (BTstack TLV backed by NVS).
- On BOOT-button short press or PC command: page the Wii and open L2CAP
  0x11 then 0x13 ourselves (the real remote initiates reconnection).
- **Done when:** a power-cycled Wii accepts the ESP32 without re-syncing.

### 2.6 Debugging kit (set up during M0, use always)

- BTstack HCI dump over UART → convert with BTstack's
  `tool/create_packet_log.py` → open in **Wireshark**.
- Real-Wiimote reference logs: connect your real remote to a Linux PC,
  capture with `btmon`, and diff against the ESP32's session.
- Host-side unit tests for `wm_proto` / `wm_mem`, with test vectors taken from
  wiibrew + Dolphin.

---

## 3. PC ↔ ESP32 serial link

USB-UART at 921600 baud. Little-endian. Every frame is
`A5 5A | type u8 | len u8 | payload | crc16` (CRC-16/CCITT-FALSE over type, len
and payload). Implemented in `host/wiikart/link.py`.

UART0 is the devkit's only USB port, so boot output and logs share it with the
link. Firmware logs stay plain text between frames, and the host shows them in
the HUD. Bytes outside a frame sent to the ESP32 act as bench-console keys while
no PC state is arriving. The app switches UART0 to 921600 after boot.
`pio device monitor` and the host app can't hold the port at the same time.

**PC → ESP (`STATE`, sent at 200 Hz):**

```
A5 5A | type=0x01 | seq u8 | buttons u16 (Wiimote bit layout) |
ax u16 | ay u16 | az u16  (10-bit raw) | flags u8 | crc
```

Other types: `0x02 SYNC` (enter discoverable), `0x03 RECONNECT`, `0x04 DISCONNECT`.
Reserve a type for extension bytes (Classic Controller later).

**ESP → PC (`TELEMETRY`, ~20 Hz and on change):** connection state, Wii
address, LEDs, rumble, reporting mode, IR/speaker flags, reports sent/sec,
dropped/bad-CRC frames.

**Watchdog:** if no valid `STATE` arrives for 100 ms, the ESP32 drops to
neutral (no buttons, level accel). No stuck accelerator when Python crashes.

---

## 4. Phase 2 — Keyboard play

### 4.1 Mario Kart Wii, sideways Wiimote (no extension)

| Action | Wiimote input | Default key |
|---|---|---|
| Accelerate | 2 | W / Up |
| Brake / reverse | 1 | S / Down |
| Drift / hop | B | Space |
| Use item | D-pad (any) | E |
| Hold item behind (tap to toggle) | D-pad held | R |
| Throw item backward | D-pad screen-down | X |
| A button | A | G |
| Trick / wheelie | shake (accel spike) | Q |
| Steer | tilt (accel) | A / D (Left / Right) |
| Half steer | half tilt | Hold A or D, then press the other one: half turn the first way |
| Soft drift | half tilt against the drift | While drifting, press the other steering key (`drift_other_key` in `config.toml`) |
| Pause | + | Enter |
| Home | Home | Esc |
| Menus | D-pad / 2 = confirm / 1 = back | arrows, Enter, Backspace |

All bindings live in `config.toml`.

### 4.2 Tilt → accelerometer

- Steering value `s ∈ [-1, 1]` → angle `θ = s · θ_max` (start θ_max ≈ 45°, tune).
- Sideways neutral has gravity along the remote's X axis. Steering rotates it
  toward Y: `a = g·(cos θ · ±X̂ + sin θ · ±Ŷ)`, small Z.
- **Signs are determined empirically.** Make them config flags and check
  against Dolphin's sideways-remote tilt emulation. Convert to raw counts
  with the calibration values you put in EEPROM.
- Add ±1–2 LSB noise; a perfectly constant accelerometer can look odd.

### 4.3 Steering feel (digital keys → analog)

- Ramp toward the target at a configurable rate (full lock in ~120 ms),
  return to center faster (~60 ms).
- Modifier key = half-steer, for gentle corrections.
- Stretch: mouse-X steering or a gamepad stick, for true analog.

### 4.4 Gesture macros

- **Trick/wheelie:** a timed accel profile (~2.5–3 g spike for ~60–100 ms,
  then back to neutral) on one keypress. Tune the axis, magnitude and duration
  in-game until it fires reliably without triggering when not wanted.

### 4.5 HUD (pygame)

The window must have focus (or use pynput for global capture). It shows the
live steering bar, held buttons, player LEDs, rumble indicator, link
rate/latency, and connection state, plus sync/reconnect buttons.

### 4.6 Logging (sets up Phase 3)

Every `STATE` sent is logged as `t_monotonic_ns, seq, buttons, ax, ay, az, steer, keys`.
Use a binary or CSV file per session with a session metadata header (track,
character, notes). Phase 3 will line these up with capture-card frames by
timestamp.

### 4.7 Phase 2 milestones

- **K1** Serial link + CRC + watchdog, verified with a loopback test and by
  watching `xwiishow` on the Linux bench host.
- **K2** Keyboard → buttons in MKW menus.
- **K3** Tilt steering works in a race; tune θ_max and signs.
- **K4** Drift, item and trick macros reliable; ramp rates tuned.
- **K5** Logging on by default; finish a full Grand Prix on keyboard.
- **Stretch:** IR pointer from mouse (report 0x33/0x37 with two fake dots),
  so the Wii Menu is usable; Classic Controller extension for analog
  steering (extension ID at 0xA400FA, calibration, and the unencrypted init
  path via writes 0x55→0xA400F0 / 0x00→0xA400FB; follow Dolphin).

---

## 5. Risks and fallbacks

| Risk | Mitigation |
|---|---|
| **Wii refuses the emulated remote.** Others report the Wii rejecting emulators even with a copied address, SDP records, name and class, until a real remote had paired. The ESP32 controller's LMP version/manufacturer also differs from the real Broadcom chip and can't easily be changed. | Clone your real Wiimote's address; do one red-button sync; diff HCI logs against a real remote; try the name `Nintendo RVL-CNT-01-TR`. **Plan B:** if the Wii has GameCube ports, emulate a GC controller (wired Joybus) from a microcontroller instead. MKW supports GC controllers, and the PC side of this plan barely changes. |
| BTstack has no convenient legacy binary PIN | Raw HCI `PIN_Code_Request_Reply`. |
| Role switch failures | Allow role switch; check the HCI log. |
| Speaker data floods the link | Drop 0x18 payloads in the BT callback without copying. |
| Wii Menu needs the pointer | Use a real remote / GC pad to launch the game; IR emulation is a stretch goal. |
| Stuck inputs | Watchdog → neutral after 100 ms. |
| Signs/axes for tilt wrong | Config flags; test in the MKW controller-check screen. |

---

## 6. Suggested order of work for Claude Code sessions

1. Scaffold the repo; ESP-IDF + BTstack; flash `hid_keyboard_demo` (M0).
2. `wm_proto` + `wm_mem` with host unit tests (no hardware needed).
3. Identity + SDP + PIN handling; bench-test against Linux `hid-wiimote` (M1).
4. `link.py` + `wm_link.c` + watchdog (K1).
5. Wii sync (M2) → reconnect (M3).
6. Keyboard + tilt + HUD + logging (K2–K5).

## 7. Phase 3 — autopilot from a video (as built)

The computer drives a track by replaying a steering timeline traced from another
racer's gameplay video, with no live camera. While it drives you nudge the steering
with the normal steering keys; the nudge is saved and replayed at the same spot on
the next lap.

```
video file --extract_timeline.py--> timelines/<track>.json --F9 in the app--> steer + buttons
                                         ^                                       |
                                         +-- your nudges, saved at each lap line --+
```

- `wiikart/tracing.py`: follows the racer's minimap icon by color template matching
  (searching only near the last position), turns the path into a steering curve, finds lap
  lines from returns to the start, adds drift events for long hard turns, and fills unknown
  stretches from the same spot on other laps.
- `wiikart/timeline.py`: the timeline file, plus a learned correction curve for one lap,
  indexed by how far through the lap a moment is, so a nudge on lap 1 also applies to laps 2 and 3.
- `wiikart/autopilot.py`: playback with a lap-line resync. Holding a steering key adds a nudge
  (ramped, capped); nudges are saved a little earlier than made, at each lap line.
- `tools/extract_timeline.py`: the command-line tool. It writes the timeline plus a
  `.preview.png` (path coloured by steering) to check by eye.
- In the app: `F9` start, `F10` cancel, `A`/`D` (or `J`/`L`) nudge the steering, the other steering key
  mid-nudge for a gentler nudge, `/` lap line. Any other driving key, losing focus, or closing the window
  hands control back at once. Tuning is in `[autopilot]` in `config.toml`.

Limits: open-loop, so small errors add up and nothing watches the kart. The steering scale
is a guess, tricks are not in the video, and a VS race video has items, so its pace differs
from a Time Trial. The lap marks exist to correct that drift.

## References

- wiibrew.org: Wiimote protocol pages (reports, memory, calibration, extensions)
- Dolphin source: `Source/Core/Core/HW/WiimoteEmu/`, `Source/Core/Core/IOS/USB/Bluetooth/`
- BTstack: `example/hid_keyboard_demo.c`, `src/classic/hid_device.h`, `port/esp32/`
- BitBuilt "Wiimote Emulator" thread (Wii acceptance quirks)
