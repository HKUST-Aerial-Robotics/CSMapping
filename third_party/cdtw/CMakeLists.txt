cmake_minimum_required(VERSION 3.18)
project(cdtw_python LANGUAGES CXX)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
find_package(Eigen3 3.3 CONFIG REQUIRED)

set(CDTW_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src)
pybind11_add_module(cdtw_python MODULE NO_EXTRAS
    ${CDTW_SOURCE_DIR}/bindings.cpp
    ${CDTW_SOURCE_DIR}/CurveCDTW.cpp
    ${CDTW_SOURCE_DIR}/geom.cpp
    ${CDTW_SOURCE_DIR}/clustering/matching_range.cpp
    ${CDTW_SOURCE_DIR}/IntegralFrechet/Cell.cpp
    ${CDTW_SOURCE_DIR}/IntegralFrechet/IntegralFrechet.cpp
    ${CDTW_SOURCE_DIR}/IntegralFrechet/MatchingBand.cpp
    ${CDTW_SOURCE_DIR}/IntegralFrechet/metrics/L1.cpp
    ${CDTW_SOURCE_DIR}/IntegralFrechet/metrics/LInfinity_NoShortcuts.cpp
    ${CDTW_SOURCE_DIR}/utils/io.cpp
)
set_target_properties(cdtw_python PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
target_include_directories(cdtw_python PRIVATE ${CDTW_SOURCE_DIR})
target_link_libraries(cdtw_python PRIVATE Eigen3::Eigen)

install(TARGETS cdtw_python LIBRARY DESTINATION . RUNTIME DESTINATION .)
