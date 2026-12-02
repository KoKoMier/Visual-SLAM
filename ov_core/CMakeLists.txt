cmake_minimum_required(VERSION 3.16)
project(ov_core)

set(OV_CORE_SRCS
    src/dummy.cpp
    src/init/InertialInitializer.cpp
    src/sim/BsplineSE3.cpp
    src/track/TrackBase.cpp
    src/track/TrackDescriptor.cpp
    src/track/TrackKLT.cpp
    src/track/TrackSIM.cpp
    src/types/Landmark.cpp
    src/feat/Feature.cpp
    src/feat/FeatureInitializer.cpp
)

if(ENABLE_ARUCO)
    list(APPEND OV_CORE_SRCS src/track/TrackAruco.cpp)
endif()

add_library(ov_core_lib STATIC ${OV_CORE_SRCS})
target_link_libraries(ov_core_lib PUBLIC ${thirdparty_libraries})
target_include_directories(ov_core_lib PUBLIC src)
set_property(TARGET ov_core_lib PROPERTY CXX_STANDARD 17)
