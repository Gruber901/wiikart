# Third-party software

The MIT licence in [LICENSE](LICENSE) covers the code written for this project. It does not cover the following.

## BTstack

- Source: <https://github.com/bluekitchen/btstack>, v1.8.3, included as a git submodule in
  `firmware/third_party/btstack`
- Copyright (C) 2009 BlueKitchen GmbH
- Licence: [`firmware/third_party/btstack/LICENSE`](https://github.com/bluekitchen/btstack/blob/v1.8.3/LICENSE)

BTstack's licence allows use for personal benefit only, not for any commercial purpose. The firmware is built
with BTstack, so **the firmware as a whole cannot be used commercially** without a separate licence from
BlueKitchen. The PC software in `host/` does not use BTstack.

`firmware/components/btstack_config/include/btstack_config.h` is adapted from BTstack's ESP32 port and stays under
BTstack's licence.

## Downloaded when you build or install

ESP-IDF, PlatformIO, PyTorch, OpenCV, NumPy, pygame-ce, pySerial and pytest are not included here and keep
their own licences.

## Nintendo

This project is not affiliated with or endorsed by Nintendo. Wii, Wii Remote and Mario Kart are trademarks of
Nintendo. No game files are included.
