cmake_minimum_required(VERSION 3.16.0)

# BTstack is vendored in third_party/btstack (v1.8.3). Its ESP32 port components
# (btstack, btstack_config) are found through BTSTACK_ROOT. Our own
# components/btstack_config overrides the port's copy (project components win).
set(BTSTACK_ROOT "${CMAKE_CURRENT_LIST_DIR}/third_party/btstack")
set(ENV{BTSTACK_ROOT} "${BTSTACK_ROOT}")

# No managed components are needed (BTstack's idf_component.yml only lists
# ESP32-P4 deps), and the IDF 5.5.5 component manager under PlatformIO fails
# on its second pass ("Cannot parse CMake requirements line"). Turn it off.
set(ENV{IDF_COMPONENT_MANAGER} 0)

include($ENV{IDF_PATH}/tools/cmake/project.cmake)

idf_build_set_property(BTSTACK_ROOT "${BTSTACK_ROOT}")
include("${BTSTACK_ROOT}/port/esp32/components/btstack/cmake/BTstack_project.cmake")

project(wiikart)
