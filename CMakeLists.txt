cmake_minimum_required(VERSION 3.16)
project(open_vins LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
endif()

option(ENABLE_ARUCO "Enable OpenCV contrib ArUco tag tracker" OFF)
option(ILLIXR_INTEGRATION "Build ILLIXR shared plugin" OFF)

add_definitions(-D_USE_MATH_DEFINES -DNOMINMAX)

if(MSVC)
    add_compile_options(/utf-8 /bigobj /O2 /FIcassert)
else()
    add_compile_options(-O3 -Wno-deprecated-declarations -include cassert)
    if(WIN32)
        # MinGW-w64 large template object support
        add_compile_options(-Wa,-mbig-obj)
    endif()
endif()

# 1. Eigen3 (prefer bundled header-only 3rdparty/eigen3, fallback to system Eigen3)
if(EXISTS "${CMAKE_SOURCE_DIR}/3rdparty/eigen3/Eigen/Dense")
    set(EIGEN3_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/3rdparty/eigen3")
    message(STATUS "Using bundled Eigen3: ${EIGEN3_INCLUDE_DIR}")
else()
    find_package(Eigen3 REQUIRED)
    if(TARGET Eigen3::Eigen AND NOT EIGEN3_INCLUDE_DIR)
        get_target_property(EIGEN3_INCLUDE_DIR Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
    endif()
    message(STATUS "Using system Eigen3: ${EIGEN3_INCLUDE_DIR}")
endif()

# 2. Boost header-only C++17 compatibility shim (or system Boost if explicitly requested)
if(EXISTS "${CMAKE_SOURCE_DIR}/3rdparty/boost_compat/boost/thread.hpp")
    set(BOOST_COMPAT_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/3rdparty/boost_compat")
    message(STATUS "Using header-only C++17 Boost shim: ${BOOST_COMPAT_INCLUDE_DIR}")
endif()

# 3. OpenCV (auto-detect bundled MinGW64 OpenCV on Windows if OpenCV_DIR not set)
if(WIN32 AND NOT OpenCV_DIR AND EXISTS "${CMAKE_SOURCE_DIR}/3rdparty/opencv-mingw64/OpenCVConfig.cmake")
    set(OpenCV_DIR "${CMAKE_SOURCE_DIR}/3rdparty/opencv-mingw64" CACHE PATH "Path to OpenCVConfig.cmake" FORCE)
endif()
find_package(OpenCV QUIET COMPONENTS core imgproc highgui videoio imgcodecs calib3d features2d video)
if(NOT OpenCV_FOUND)
    find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui videoio imgcodecs calib features objdetect video)
endif()

if(${OpenCV_VERSION_MAJOR} GREATER_EQUAL 4)
    add_definitions(-DUSING_OPENCV4)
endif()

if(ENABLE_ARUCO)
    add_definitions(-DENABLE_ARUCO)
endif()

find_package(Threads REQUIRED)

include_directories(
    ${CMAKE_SOURCE_DIR}
    ${EIGEN3_INCLUDE_DIR}
    ${BOOST_COMPAT_INCLUDE_DIR}
    ${OpenCV_INCLUDE_DIRS}
)

set(thirdparty_libraries
    ${OpenCV_LIBS}
    Threads::Threads
)

message(STATUS "Build type : ${CMAKE_BUILD_TYPE}")
message(STATUS "OpenCV ver : ${OpenCV_VERSION} (${OpenCV_DIR})")

add_subdirectory(ov_core)
add_subdirectory(ov_msckf)
