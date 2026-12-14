cmake_minimum_required(VERSION 3.20)
project(pysad_cpp VERSION 0.1.0 LANGUAGES CXX)

if(APPLE)
    enable_language(OBJCXX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(APPLE)
    set(CMAKE_OBJCXX_STANDARD 20)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
    set(CMAKE_OBJCXX_EXTENSIONS OFF)
endif()

option(SAD_ENABLE_COVERAGE "Enable LLVM source-based coverage + MC/DC" OFF)
option(SAD_ENABLE_ASAN_UBSAN "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(SAD_ENABLE_TSAN "Enable ThreadSanitizer" OFF)
option(SAD_BUILD_TESTS "Build standalone C++ tests" ON)
option(SAD_BUILD_PYTHON "Build nanobind Python extension module (M1+)" OFF)

if(SAD_ENABLE_ASAN_UBSAN AND SAD_ENABLE_TSAN)
    message(FATAL_ERROR "SAD_ENABLE_ASAN_UBSAN and SAD_ENABLE_TSAN cannot both be ON")
endif()

find_package(Threads REQUIRED)

set(SAD_CORE_SOURCES
    src/core.cpp
    src/simd.cpp
)

if(APPLE)
    list(APPEND SAD_CORE_SOURCES src/metal_backend.mm)
else()
    list(APPEND SAD_CORE_SOURCES src/metal_stub.cpp)
endif()

add_library(sad_kernels STATIC ${SAD_CORE_SOURCES})
add_library(sad::kernels ALIAS sad_kernels)
set_target_properties(sad_kernels PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(sad_kernels
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_compile_features(sad_kernels PUBLIC cxx_std_20)
target_link_libraries(sad_kernels PUBLIC Threads::Threads)

# Strict warning flags and explicit IEEE-754 compliance (global ban on -ffast-math).
set(SAD_COMPILE_FLAGS "")
set(SAD_LINK_FLAGS "")

if(MSVC)
    list(APPEND SAD_COMPILE_FLAGS /W4 /fp:precise)
    if(NOT DEFINED SKBUILD)
        list(APPEND SAD_COMPILE_FLAGS /WX)
    endif()
else()
    list(APPEND SAD_COMPILE_FLAGS -Wall -Wextra -fno-fast-math)
    if(NOT DEFINED SKBUILD)
        list(APPEND SAD_COMPILE_FLAGS -Werror)
    endif()
endif()

if(SAD_ENABLE_COVERAGE)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        list(APPEND SAD_COMPILE_FLAGS -fprofile-instr-generate -fcoverage-mapping -fcoverage-mcdc)
        list(APPEND SAD_LINK_FLAGS -fprofile-instr-generate -fcoverage-mapping)
    else()
        list(APPEND SAD_COMPILE_FLAGS --coverage)
        list(APPEND SAD_LINK_FLAGS --coverage)
    endif()
endif()

if(SAD_ENABLE_ASAN_UBSAN)
    list(APPEND SAD_COMPILE_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer -fno-optimize-sibling-calls)
    list(APPEND SAD_LINK_FLAGS -fsanitize=address,undefined)
endif()

if(SAD_ENABLE_TSAN)
    list(APPEND SAD_COMPILE_FLAGS -fsanitize=thread -fno-omit-frame-pointer)
    list(APPEND SAD_LINK_FLAGS -fsanitize=thread)
endif()

target_compile_options(sad_kernels PRIVATE ${SAD_COMPILE_FLAGS})
target_link_options(sad_kernels PUBLIC ${SAD_LINK_FLAGS})

if(APPLE)
    set_source_files_properties(src/metal_backend.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
    find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)
    find_library(METAL_FRAMEWORK Metal REQUIRED)
    find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
    target_link_libraries(sad_kernels PUBLIC
        ${ACCELERATE_FRAMEWORK}
        ${METAL_FRAMEWORK}
        ${FOUNDATION_FRAMEWORK}
    )
endif()

if(SAD_BUILD_TESTS)
    enable_testing()
    add_executable(test_m0_core tests/cpp/test_m0_core.cpp)
    target_link_libraries(test_m0_core PRIVATE sad_kernels)
    target_compile_options(test_m0_core PRIVATE ${SAD_COMPILE_FLAGS})
    target_link_options(test_m0_core PRIVATE ${SAD_LINK_FLAGS})
    add_test(NAME test_m0_core COMMAND test_m0_core)

    add_executable(test_m1_models tests/cpp/test_m1_models.cpp)
    target_link_libraries(test_m1_models PRIVATE sad_kernels)
    target_compile_options(test_m1_models PRIVATE ${SAD_COMPILE_FLAGS})
    target_link_options(test_m1_models PRIVATE ${SAD_LINK_FLAGS})
    add_test(NAME test_m1_models COMMAND test_m1_models)

    add_executable(test_coverage_edges tests/cpp/test_coverage_edges.cpp)
    target_link_libraries(test_coverage_edges PRIVATE sad_kernels)
    target_compile_options(test_coverage_edges PRIVATE ${SAD_COMPILE_FLAGS})
    target_link_options(test_coverage_edges PRIVATE ${SAD_LINK_FLAGS})
    add_test(NAME test_coverage_edges COMMAND test_coverage_edges)

    add_executable(test_m2_part1 tests/cpp/test_m2_part1.cpp)
    target_link_libraries(test_m2_part1 PRIVATE sad_kernels)
    target_compile_options(test_m2_part1 PRIVATE ${SAD_COMPILE_FLAGS})
    target_link_options(test_m2_part1 PRIVATE ${SAD_LINK_FLAGS})
    add_test(NAME test_m2_part1 COMMAND test_m2_part1)

    add_executable(test_m2_part2 tests/cpp/test_m2_part2.cpp)
    target_link_libraries(test_m2_part2 PRIVATE sad_kernels)
    target_compile_options(test_m2_part2 PRIVATE ${SAD_COMPILE_FLAGS})
    target_link_options(test_m2_part2 PRIVATE ${SAD_LINK_FLAGS})
    add_test(NAME test_m2_part2 COMMAND test_m2_part2)

    add_executable(test_m2_transforms tests/cpp/test_m2_transforms.cpp)
    target_link_libraries(test_m2_transforms PRIVATE sad_kernels)
    target_compile_options(test_m2_transforms PRIVATE ${SAD_COMPILE_FLAGS})
    target_link_options(test_m2_transforms PRIVATE ${SAD_LINK_FLAGS})
    add_test(NAME test_m2_transforms COMMAND test_m2_transforms)

    add_executable(test_m3_damp_sand tests/cpp/test_m3_damp_sand.cpp)
    target_link_libraries(test_m3_damp_sand PRIVATE sad_kernels)
    target_compile_options(test_m3_damp_sand PRIVATE ${SAD_COMPILE_FLAGS})
    target_link_options(test_m3_damp_sand PRIVATE ${SAD_LINK_FLAGS})
    add_test(NAME test_m3_damp_sand COMMAND test_m3_damp_sand)

    add_executable(test_m3_expose_stl tests/cpp/test_m3_expose_stl.cpp)
    target_link_libraries(test_m3_expose_stl PRIVATE sad_kernels)
    target_compile_options(test_m3_expose_stl PRIVATE ${SAD_COMPILE_FLAGS})
    target_link_options(test_m3_expose_stl PRIVATE ${SAD_LINK_FLAGS})
    add_test(NAME test_m3_expose_stl COMMAND test_m3_expose_stl)

    add_executable(bench_native benchmarks/bench_native.cpp)
    target_link_libraries(bench_native PRIVATE sad_kernels)
    target_compile_options(bench_native PRIVATE ${SAD_COMPILE_FLAGS})
    target_link_options(bench_native PRIVATE ${SAD_LINK_FLAGS})
endif()

if(SAD_BUILD_PYTHON)
    find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
    if(NOT DEFINED nanobind_DIR)
        execute_process(
            COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
            OUTPUT_STRIP_TRAILING_WHITESPACE
            OUTPUT_VARIABLE nanobind_ROOT
        )
    endif()
    find_package(nanobind CONFIG REQUIRED)
    nanobind_add_module(_pysad_cpp src/bindings.cpp)
    target_link_libraries(_pysad_cpp PRIVATE sad_kernels)
    target_compile_options(_pysad_cpp PRIVATE ${SAD_COMPILE_FLAGS})
    target_link_options(_pysad_cpp PRIVATE ${SAD_LINK_FLAGS})
    if(DEFINED SKBUILD)
        install(TARGETS _pysad_cpp LIBRARY DESTINATION pysad_cpp)
        message(STATUS "Building nanobind module _pysad_cpp for scikit-build-core install")
    else()
        set(SAD_PYTHON_OUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/python/pysad_cpp")
        set_target_properties(_pysad_cpp PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY "${SAD_PYTHON_OUT_DIR}"
            LIBRARY_OUTPUT_DIRECTORY_RELEASE "${SAD_PYTHON_OUT_DIR}"
            LIBRARY_OUTPUT_DIRECTORY_DEBUG "${SAD_PYTHON_OUT_DIR}"
            LIBRARY_OUTPUT_DIRECTORY_RELWITHDEBINFO "${SAD_PYTHON_OUT_DIR}"
            LIBRARY_OUTPUT_DIRECTORY_MINSIZEREL "${SAD_PYTHON_OUT_DIR}"
        )
        message(STATUS "Building nanobind module _pysad_cpp -> ${SAD_PYTHON_OUT_DIR}")
    endif()
endif()

# Standalone C++ CMake package export (find_package(sad_kernels CONFIG REQUIRED))
if(NOT DEFINED SKBUILD)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)
    target_include_directories(sad_kernels PUBLIC
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    install(TARGETS sad_kernels
        EXPORT sad_kernelsTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
    install(DIRECTORY include/sad DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    install(EXPORT sad_kernelsTargets
        FILE sad_kernelsTargets.cmake
        NAMESPACE sad::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/sad_kernels
    )
    configure_package_config_file(
        cmake/sad_kernelsConfig.cmake.in
        "${CMAKE_CURRENT_BINARY_DIR}/sad_kernelsConfig.cmake"
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/sad_kernels
    )
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/sad_kernelsConfig.cmake"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/sad_kernels
    )
endif()
