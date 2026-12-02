cmake_minimum_required(VERSION 3.16)
project(ov_msckf)

include_directories(${ov_core_SOURCE_DIR}/src/)

set(OV_MSCKF_SRCS
    src/sim/Simulator.cpp
    src/state/State.cpp
    src/state/StateHelper.cpp
    src/state/Propagator.cpp
    src/core/VioManager.cpp
    src/update/UpdaterHelper.cpp
    src/update/UpdaterMSCKF.cpp
    src/update/UpdaterSLAM.cpp
    src/update/UpdaterZeroVelocity.cpp
)

add_library(ov_msckf_lib STATIC ${OV_MSCKF_SRCS})
target_link_libraries(ov_msckf_lib PUBLIC ov_core_lib ${thirdparty_libraries})
target_include_directories(ov_msckf_lib PUBLIC src)
set_property(TARGET ov_msckf_lib PROPERTY CXX_STANDARD 17)

# 1. Original standalone EuRoC dataset runner
add_executable(run_illixr_msckf src/run_illixr_msckf.cpp)
target_link_libraries(run_illixr_msckf PRIVATE ov_msckf_lib ${thirdparty_libraries})
set_property(TARGET run_illixr_msckf PROPERTY CXX_STANDARD 17)

# 2. Native Windows & RK3566 Linux ROS-Free Runner + Real-Time Visualizer (sim / euroc / live)
add_executable(run_openvins_win src/run_openvins_win.cpp)
target_link_libraries(run_openvins_win PRIVATE ov_msckf_lib ${thirdparty_libraries})
set_property(TARGET run_openvins_win PROPERTY CXX_STANDARD 17)

# 3. Checkerboard Calibration Pattern Generator & Display
add_executable(gen_chessboard src/gen_chessboard.cpp)
target_link_libraries(gen_chessboard PRIVATE ${thirdparty_libraries})
if(WIN32)
    target_link_libraries(gen_chessboard PRIVATE gdi32)
endif()
set_property(TARGET gen_chessboard PROPERTY CXX_STANDARD 17)

# 4. Step 1: Side-by-Side Stereo Camera Photo Capture Tool
add_executable(capture_stereo_win src/capture_stereo_win.cpp)
target_link_libraries(capture_stereo_win PRIVATE ${thirdparty_libraries})
set_property(TARGET capture_stereo_win PROPERTY CXX_STANDARD 17)

# 5. Step 2: Stereo Camera Intrinsic/Extrinsic Calibrator from Captured Photos
add_executable(calibrate_stereo_win src/calibrate_stereo_win.cpp)
target_link_libraries(calibrate_stereo_win PRIVATE ${thirdparty_libraries})
set_property(TARGET calibrate_stereo_win PROPERTY CXX_STANDARD 17)

# 6. Step 3: Camera-IMU Spatial & Temporal Extrinsic Calibrator (Live Stereo + WitMotion IMU)
add_executable(calibrate_cam_imu_win src/calibrate_cam_imu_win.cpp)
target_link_libraries(calibrate_cam_imu_win PRIVATE ov_core_lib ${thirdparty_libraries})
set_property(TARGET calibrate_cam_imu_win PROPERTY CXX_STANDARD 17)
