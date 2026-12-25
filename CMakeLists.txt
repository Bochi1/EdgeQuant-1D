cmake_minimum_required(VERSION 3.16)
project(EdgeQuant1D LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(edgequant_core STATIC
    cpp/src/model_fp32.cpp
    cpp/src/model_int8.cpp
)
target_include_directories(edgequant_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include
)

if(MSVC)
    target_compile_options(edgequant_core PRIVATE /W4)
else()
    target_compile_options(edgequant_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(test_golden_fp32 cpp/tests/test_golden_fp32.cpp)
target_link_libraries(test_golden_fp32 PRIVATE edgequant_core)

add_executable(test_golden_int8 cpp/tests/test_golden_int8.cpp)
target_link_libraries(test_golden_int8 PRIVATE edgequant_core)

add_executable(bench_fp32 cpp/apps/bench_fp32.cpp)
target_link_libraries(bench_fp32 PRIVATE edgequant_core)

add_executable(bench_compare cpp/apps/bench_compare.cpp)
target_link_libraries(bench_compare PRIVATE edgequant_core)

if(MINGW)
    foreach(tgt test_golden_fp32 test_golden_int8 bench_fp32 bench_compare)
        target_link_options(${tgt} PRIVATE -static)
    endforeach()
endif()

enable_testing()
add_test(
    NAME GoldenFP32
    COMMAND test_golden_fp32
            ${CMAKE_SOURCE_DIR}/artifacts/weights_fp32.bin
            ${CMAKE_SOURCE_DIR}/artifacts/golden_fp32.bin
)
add_test(
    NAME GoldenINT8
    COMMAND test_golden_int8
            ${CMAKE_SOURCE_DIR}/artifacts/weights_int8.bin
            ${CMAKE_SOURCE_DIR}/artifacts/golden_int8.bin
)
