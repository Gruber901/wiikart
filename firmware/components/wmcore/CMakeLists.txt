# Pure-C Wii Remote protocol core. No BTstack / FreeRTOS includes allowed here,
# so it also builds for `pio test -e native` (see library.json).
idf_component_register(
    SRCS "src/wm_proto.c" "src/wm_mem.c" "src/wm_frame.c"
    INCLUDE_DIRS "include")
