# WiiKart

[![Tests](https://github.com/Gruber901/wiikart/actions/workflows/ci.yml/badge.svg)](https://github.com/Gruber901/wiikart/actions/workflows/ci.yml)

An AI that plays Mario Kart Wii on a real, unmodified Wii. It watches the TV through a phone camera and drives
through a cheap ESP32 board that the Wii believes is a Wii Remote.

On Luigi Circuit it finished 5 of 5 races against computer opponents with no human help.

<!-- Demo clip goes here: TV, phone and ESP32 in one shot. -->

```mermaid
flowchart LR
    TV[Wii on the TV] -->|picture| Phone[Phone camera]
    Phone -->|video| PC[PC: neural network]
    PC -->|USB: buttons and tilt| ESP[ESP32]
    ESP -->|Bluetooth, as a Wii Remote| Wii[Wii]
    Wii --> TV
```

## How it works

- **Pretending to be a Wii Remote.** The [firmware](firmware) introduces itself to the Wii the way a real remote
  does and answers its Bluetooth requests. Steering a Wii Remote means tilting it, so the PC works out what the
  motion sensor would read at each angle and sends those numbers.
- **Seeing the road.** You click the TV's four corners once, and the software flattens the camera's angled view.
  The network gets the last four frames at 160x90, plus which track it is on.
- **Learning by copying.** The app records my races along with my exact controls, and the network learns to
  copy them. It picks one of 15 steering amounts, and whether to accelerate, brake, drift or do a trick.
- **Learning from rescues.** I can grab control when the AI is about to crash. Those rescues become training data
  for situations that clean laps never reach.
- **Using items.** A second small network reads the item, place and lap from the screen, and a set of rules
  decides when to use the item.
- **Failing safely.** If the ESP32 hears nothing from the PC for 100 ms, it lets go of every button.

### In progress: reinforcement learning in Dolphin

Copying a human limits the AI to human driving, so a second driver practises by trial and error in the Dolphin
emulator. The current work is transferring what it learns to the real Wii, by filming Dolphin on the TV
and training a camera driver to make the same choices. The goal is a top-3 finish in a 150cc Grand Prix; the
[roadmap](docs/roadmap.md) has the plan.

## Results

| Test | Result |
|---|---|
| Real Wii, Luigi Circuit, first TV | 5 of 5 races finished with no takeovers |
| Real Wii, Luigi Circuit, after changing TVs | 1 race not finished, then two 2nd places |
| Dolphin only, Luigi Circuit Time Trial | 93.8 s with reinforcement learning, against 121 s for the driver it started from |

What to know about these numbers:

- Luigi Circuit is the only track with logged results on a real Wii.
- The two TV tests used different models, so they are not a fair comparison.
- The setup is sensitive. Changing the TV was enough to break the first model.
- Models that scored better in offline tests sometimes drove worse on the Wii, so real races decide.

## Try it

This is a personal project, published so you can see how it works. It was built and tested on one Windows PC, one
ESP32 and one Wii, so expect to adjust things for yours.

### What you need

- An ESP32-WROOM-32 development board. Newer variants such as the ESP32-S3 lack Bluetooth Classic and won't work.
- A Wii and your own copy of Mario Kart Wii.
- A Windows PC with Python 3.14 and [PlatformIO](https://platformio.org/). The AI was run on an NVIDIA graphics card.
- For the AI: a phone on a tripod, running an app that makes it a webcam.

### 1. Get the code

```powershell
git clone --recurse-submodules https://github.com/Gruber901/wiikart.git
cd wiikart
```

If you already cloned without the submodule, run `git submodule update --init`.

### 2. Flash the ESP32

```powershell
cd firmware
pio run -e esp32dev -t upload
```

### 3. Drive from the keyboard

```powershell
cd ..\host
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m wiikart
```

To pair, press the red sync button on the Wii, then the BOOT button on the ESP32 (or F5 in the app). Steer with `A`
and `D`, accelerate with `W`, drift with `Space`. All keys are in [config.toml](host/config.toml).

### 4. Let the AI drive

```powershell
python -m venv .venv-ml
.venv-ml\Scripts\python -m pip install -r requirements-ml.txt
```

Download the models from the [latest release](https://github.com/Gruber901/wiikart/releases/latest) and put them here:

| File | Location |
|---|---|
| `driver.pt` | `host/models/driver.pt` |
| `hud.pt` | `host/models/hud.pt` |
| `slow.pt` | `host/models/slow.pt` |
| `dolphin_driver.pt` | `host/models/rl/luigi_drift_2/best_1600.pt` (Dolphin only) |

Then start the app with `.venv\Scripts\python -m wiikart --ai`. Press `F4` to mark the TV's corners, `F7` to
hand over to the AI and `F10` to take back control. `F6` records your own races for training.

### Dolphin (optional)

The simulator needs [Felk's scripting build of Dolphin](https://github.com/Felk/dolphin) and your own legally
obtained copy of the US version of the game. Point to them with the environment variables `WIIKART_DOLPHIN` and
`WIIKART_GAME`; training several copies at once also uses `WIIKART_DOLPHIN_USERS`. Save states are not included, so
make your own at the race countdown with [tools/sim.py](host/tools/sim.py).

## Tests

The two Python environments each run the tests they have the packages for:

```powershell
cd host
.venv\Scripts\python -m pytest
.venv-ml\Scripts\python -m pytest --ignore=tests/test_app_smoke.py --ignore=tests/test_link.py --ignore=tests/test_wiimote.py
```

The protocol code has its own tests, which need `gcc` on your PATH: `pio test -e native` in `firmware/`.

## Where things are

| Folder | Contents |
|---|---|
| `firmware/src`, `firmware/components` | ESP32 firmware and the Wii Remote protocol |
| `host/wiikart` | PC app: keyboard control, serial link, on-screen display |
| `host/wiikart/ml` | Camera, neural networks, item rules, recording |
| `host/wiikart/sim` | Dolphin bridge and reinforcement learning |
| `host/tools` | Training, labelling and checking scripts |
| `docs` | [Design](docs/design.md) and [roadmap](docs/roadmap.md) |

## Who did what

I came up with the project, made the decisions, ran every hardware test and drove the training races.
[Claude Code](https://claude.com/claude-code), an AI coding assistant, wrote most of the code and helped plan and
debug it.

## Credits and licence

Built on [BTstack](https://github.com/bluekitchen/btstack), with protocol details from
[WiiBrew](https://wiibrew.org/wiki/Wiimote) and the [Dolphin](https://github.com/dolphin-emu/dolphin) source code.

The code written for this project is under the [MIT licence](LICENSE). BTstack is not: its licence forbids
commercial use, and that applies to the built firmware too. See [THIRD_PARTY.md](THIRD_PARTY.md).

This project is not affiliated with or endorsed by Nintendo.
