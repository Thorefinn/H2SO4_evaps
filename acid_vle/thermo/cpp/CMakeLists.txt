cmake_minimum_required(VERSION 3.18)
project(acid_vle_thermo VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(ACID_VLE_BUILD_PYTHON "Build pybind11 Python extension target acid_vle_cpp" ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Eigen3 QUIET NO_MODULE)
if(NOT Eigen3_FOUND)
    find_path(EIGEN3_INCLUDE_DIR NAMES Eigen/Dense PATHS /usr/include/eigen3 /usr/local/include/eigen3 REQUIRED)
endif()

find_package(OpenMP REQUIRED)

set(ACID_VLE_CORE_SOURCES
    src/utils.cpp
    src/vapour_pressure.cpp
    src/gas_phase.cpp
    src/properties.cpp
    src/activity_helpers.cpp
    src/activity_pdh.cpp
    src/activity_enrtl.cpp
    src/activity_model.cpp
    src/reaction.cpp
    src/vle_solver.cpp
)

# ==============================================================================
# Target 1: acid_vle_core — Standalone OpenFOAM-ready C++17 library (Zero Python)
# ==============================================================================
add_library(acid_vle_core SHARED ${ACID_VLE_CORE_SOURCES})
target_include_directories(acid_vle_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
if(Eigen3_FOUND)
    target_link_libraries(acid_vle_core PUBLIC Eigen3::Eigen)
else()
    target_include_directories(acid_vle_core SYSTEM PUBLIC ${EIGEN3_INCLUDE_DIR})
endif()
target_link_libraries(acid_vle_core PUBLIC OpenMP::OpenMP_CXX)
target_compile_options(acid_vle_core PRIVATE -O3 -fno-math-errno -Wall -Wextra -Wno-unused-parameter)

# ==============================================================================
# Target 2: acid_vle_cpp — Thin pybind11 Scalar + OpenMP Batch Python Extension
# ==============================================================================
if(ACID_VLE_BUILD_PYTHON)
    find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
        OUTPUT_VARIABLE _PYBIND11_CMAKEDIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _PYBIND11_RES
    )
    if(_PYBIND11_RES EQUAL 0 AND EXISTS "${_PYBIND11_CMAKEDIR}")
        list(APPEND CMAKE_PREFIX_PATH "${_PYBIND11_CMAKEDIR}")
    endif()
    find_package(pybind11 CONFIG REQUIRED)

    pybind11_add_module(acid_vle_cpp bindings/pybind_module.cpp)
    target_link_libraries(acid_vle_cpp PRIVATE acid_vle_core OpenMP::OpenMP_CXX)
    target_compile_options(acid_vle_cpp PRIVATE -O3 -fno-math-errno -Wall -Wextra -Wno-unused-parameter)
    set_target_properties(acid_vle_cpp PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
endif()
