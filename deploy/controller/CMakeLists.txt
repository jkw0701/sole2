cmake_minimum_required(VERSION 3.16)
project(sole_controller CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(UNITREE_SDK2 "" CACHE PATH "Folder of unitree_sdk2")
set(ONNXRUNTIME "" CACHE PATH "Folder of an unpacked ONNX Runtime release for this processor")
if(NOT EXISTS "${UNITREE_SDK2}/include/unitree")
  message(FATAL_ERROR "Pass -DUNITREE_SDK2=<folder of unitree_sdk2>")
endif()
if(NOT EXISTS "${ONNXRUNTIME}/include/onnxruntime_cxx_api.h")
  message(FATAL_ERROR "Pass -DONNXRUNTIME=<folder of onnxruntime-linux-*>")
endif()

find_package(Eigen3 REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(Threads REQUIRED)
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
add_subdirectory("${UNITREE_SDK2}" unitree_sdk2 EXCLUDE_FROM_ALL)

add_library(brain INTERFACE)
target_include_directories(brain INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}" "${ONNXRUNTIME}/include")
target_link_libraries(brain INTERFACE Eigen3::Eigen nlohmann_json::nlohmann_json Threads::Threads
                                      "${ONNXRUNTIME}/lib/libonnxruntime.so.1")
target_compile_options(brain INTERFACE -Wall -Wextra)

add_executable(sole_ctrl main.cpp)
target_link_libraries(sole_ctrl brain unitree_sdk2)

# For the tests on a PC only.
add_executable(replay EXCLUDE_FROM_ALL replay.cpp)
target_link_libraries(replay brain)
add_executable(dds_bridge EXCLUDE_FROM_ALL dds_bridge.cpp)
target_link_libraries(dds_bridge brain unitree_sdk2)
