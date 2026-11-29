cmake_minimum_required(VERSION 3.16)
project(lepaute_mcu C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)

# MCU deployment: static memory only (no heap), pure C99.
add_compile_definitions(LEPAUTE_STATIC_MEM)

enable_testing()

# Shared core kernels compiled once as a small static library used by both the
# demo and the acceptance test (this pulls in the real-geometry kernels too).
add_library(lepaute_mcu_core STATIC
    ../core/src/se3.c
    ../core/src/optimization.c
    ../core/src/realgeom.c
)

target_include_directories(lepaute_mcu_core PUBLIC
    include
    ../core/include
)

target_compile_options(lepaute_mcu_core PRIVATE
    -Os
    -Wall
)

target_link_libraries(lepaute_mcu_core PUBLIC m)

# MCU demo: SE(3) refinement + the real-geometry block.
add_executable(lepaute_mcu
    src/main.c
    src/lepaute.c
    src/lepaute_realgeom.c
)

target_compile_options(lepaute_mcu PRIVATE
    -Os
    -Wall
)

target_link_libraries(lepaute_mcu PRIVATE lepaute_mcu_core)

if(NOT APPLE)
    target_link_options(lepaute_mcu PRIVATE -Wl,--gc-sections)
    target_compile_options(lepaute_mcu PRIVATE -ffunction-sections -fdata-sections)
endif()

# Plain-C acceptance test (no gtest):
#   selftest of all six primitives + direct kernel checks + Sim(3) refinement.
add_executable(test_realgeom_mcu
    tests/test_realgeom_mcu.c
    src/lepaute.c
    src/lepaute_realgeom.c
)

target_compile_options(test_realgeom_mcu PRIVATE
    -Os
    -Wall
)

target_link_libraries(test_realgeom_mcu PRIVATE lepaute_mcu_core)

add_test(NAME MCURealGeometry COMMAND test_realgeom_mcu)
