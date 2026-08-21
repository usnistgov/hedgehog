cmake_minimum_required(VERSION 3.16)

project(hedgehog VERSION 3.3.3 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)

set(CMAKE_VERBOSE_MAKEFILE ON)

if (MSVC)
    add_definitions(-DNOMINMAX)
endif (MSVC)

include(FetchContent) # Used to download GTEST

option(TEST_HEDGEHOG "Downloads google unit test API and runs google test scripts to test Hedgehog core and api" OFF)
option(HH_CX "Enable compile-time library for Hedgehog" OFF)
option(ENABLE_CHECK_CUDA "Enable extra checks for CUDA library if found" ON)
set(ENABLE_NVTX "OFF" CACHE STRING "NVTX Profiler backend: OFF, CUDA (Nsight), or HH (Custom rdtsc engine)")
set_property(CACHE ENABLE_NVTX PROPERTY STRINGS "OFF" "CUDA" "HH")
option(BUILD_MAIN "Compiles main function for testing changes to API" ON)

set(CACHE_LINE_SIZE 64)

find_package(TBB QUIET COMPONENTS tbb)
find_package(Threads REQUIRED)
find_package(CUDAToolkit QUIET)

link_libraries(Threads::Threads)

if (NOT CACHE_LINE_SIZE)
    set(CACHE_LINE_SIZE 64)
endif (NOT CACHE_LINE_SIZE)

# Create version.h file in api folder
configure_file(inputs_cmake/version.h.in "${PROJECT_SOURCE_DIR}/hedgehog/version.h")
configure_file(inputs_cmake/constants.h.in "${PROJECT_SOURCE_DIR}/hedgehog/constants.h")

if (HH_CX)
    message("Hedgehog CX enabled")
    add_definitions(-DHH_ENABLE_HH_CX)
endif (HH_CX)

if (CUDAToolkit_FOUND)
    message("CUDA found: ${CUDAToolkit_INCLUDE_DIRS}")
    if (ENABLE_CHECK_CUDA) 
        message("CUDA check enabled")
        add_definitions(-DHH_ENABLE_CHECK_CUDA)
    else (ENABLE_CHECK_CUDA)
        message("CUDA check disabled")
    endif (ENABLE_CHECK_CUDA)
    include_directories(CUDAToolkit_INCLUDE_DIRS)
    link_libraries(CUDA::cudart CUDA::cuda_driver CUDA::cupti)
else (CUDAToolkit_FOUND)
    message("CUDA not found, all features will not be available.")
endif (CUDAToolkit_FOUND)

if (ENABLE_NVTX STREQUAL "CUDA")
    if (NOT CUDAToolkit_FOUND)
        message(FATAL_ERROR "ENABLE_NVTX=CUDA requested, but CUDA Toolkit was not found.")
    endif()

    message(STATUS "NVTX Backend: CUDA (nsys/ncu)")
    if (TARGET CUDA::nvtx3)
        link_libraries(CUDA::nvtx3)
    elseif (TARGET CUDA::nvToolsExt)
        link_libraries(CUDA::nvToolsExt)
    endif()
    if (NOT WIN32)
        link_libraries(dl)
    endif()
    add_definitions(-DHH_USE_NVTX)

elseif (ENABLE_NVTX STREQUAL "HH")
    message(STATUS "NVTX Backend: Hedgehog Custom Profiler")
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/)
    add_definitions(-DHH_USE_NVTX_CUSTOM)

elseif (ENABLE_NVTX STREQUAL "OFF")
    message(STATUS "NVTX Backend: Disabled")

endif (ENABLE_NVTX STREQUAL "CUDA")

# Gtest
if (TEST_HEDGEHOG)
    message("Fetch Gtest")
    if (POLICY CMP0135)
        FetchContent_Declare(
                googletest
                URL https://github.com/google/googletest/archive/03597a01ee50ed33e9dfd640b249b4be3799d395.zip
                DOWNLOAD_EXTRACT_TIMESTAMP true
        )
    else ()
        FetchContent_Declare(
                googletest
                URL https://github.com/google/googletest/archive/03597a01ee50ed33e9dfd640b249b4be3799d395.zip
        )
    endif ()

    # For Windows: Prevent overriding the parent project's compiler/linker settings
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    enable_testing()

    file(GLOB_RECURSE test_hedgehog_header tests/*.h)
    add_executable(gtest_hedgehog ${test_hedgehog_header} tests/test_hedgehog.cc)

    if (MSVC)
        target_compile_options(gtest_hedgehog PRIVATE /bigobj)
    endif (MSVC)

    target_link_libraries(gtest_hedgehog gtest_main)

    if(TBB_FOUND)
        target_link_libraries(gtest_hedgehog tbb)
    endif (TBB_FOUND)

    include(GoogleTest)
    gtest_discover_tests(gtest_hedgehog)
endif (TEST_HEDGEHOG)


if (BUILD_MAIN)
    message(STATUS "Build main")

    if (MSVC)
        set(CMAKE_CXX_FLAGS "/EHsc -Wall")
    else (MSVC)
        set(CMAKE_CXX_FLAGS "-Wall -Wextra -Wconversion -Wshadow -Werror -pedantic -pipe -v")
    endif (MSVC)

    file(GLOB_RECURSE hedgehog_header hedgehog/*.h)

    add_executable(hedgehog_main main.cc ${hedgehog_header})

    if(TBB_FOUND)
        target_link_libraries(hedgehog_main tbb)
    endif (TBB_FOUND)

endif (BUILD_MAIN)


# Add a dummy target to make the export work
add_library(hedgehog INTERFACE)
target_include_directories(
        hedgehog
        INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/hedgehog>
        $<INSTALL_INTERFACE:include>
)
add_library(hedgehog::hedgehog ALIAS hedgehog)

# Install the target
install(TARGETS hedgehog EXPORT hedgehogTargets)

configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/hedgehogConfig.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/hedgehogConfig.cmake"
        @ONLY
)

install(
        FILES
        "${CMAKE_CURRENT_BINARY_DIR}/hedgehogConfig.cmake"
        DESTINATION
        "${CMAKE_INSTALL_PREFIX}/share/hedgehog"
)

install(
        EXPORT
        hedgehogTargets
        NAMESPACE
        hedgehog::
        DESTINATION
        "${CMAKE_INSTALL_PREFIX}/share/hedgehog"
        FILE hedgehogTargets.cmake
)


install(DIRECTORY hedgehog
        DESTINATION include
        COMPONENT headers)
