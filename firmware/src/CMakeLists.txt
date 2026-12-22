idf_component_register(
    SRCS "main.c" "wm_bt.c" "wm_link.c" "wm_ref_data.c"
    INCLUDE_DIRS "."
    REQUIRES btstack esp_phy bt wmcore esp_driver_gpio esp_driver_uart esp_hw_support)
