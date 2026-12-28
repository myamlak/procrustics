cmake_minimum_required(VERSION 3.25)

# Standalone boundary: no dependencies beyond the standard library, no PCH,
# no foreign targets, paths or types.
project(procrustics VERSION 0.16.0 LANGUAGES CXX)

if (CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(PROCRUSTICS_TOP_LEVEL ON)
else()
    set(PROCRUSTICS_TOP_LEVEL OFF)
endif()

option(PROCRUSTICS_BUILD_TESTS "Build the procrustics test suite (gtest, FetchContent)"
    ${PROCRUSTICS_TOP_LEVEL})

# ON by default: a gate that is off until someone opts in is not a gate.
option(PROCRUSTICS_WERROR "Treat warnings in procrustics's own code as errors" ON)

# The long gates (the SPC/Fw water-cluster rows) are compiled only on request
# and run in the nightly workflow, never in the default test run.
option(PROCRUSTICS_LONG_TESTS "Build the long-running gates into the test suite" OFF)

add_library(procrustics
    src/coordinates.cpp
    src/finite_difference.cpp
    src/harmonic.cpp
    src/optimizer.cpp
    src/status.cpp
    src/symmetric_eigen.cpp
    src/thermochemistry.cpp
    src/vpt2.cpp
    src/root_following.cpp
)
add_library(procrustics::procrustics ALIAS procrustics)

target_include_directories(procrustics PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)

target_compile_features(procrustics PUBLIC cxx_std_23)

# TARGET-SCOPED on purpose: directory scope would also gate the fetched
# GoogleTest targets.
if (MSVC)
    target_compile_options(procrustics PRIVATE /W4)
    if (PROCRUSTICS_WERROR)
        target_compile_options(procrustics PRIVATE /WX)
    endif()
else()
    target_compile_options(procrustics PRIVATE -Wall -Wextra)
    if (PROCRUSTICS_WERROR)
        target_compile_options(procrustics PRIVATE -Werror)
    endif()
endif()

# The install and export surface: an out-of-tree consumer configures against
# a clean prefix with find_package(procrustics). A library that is only ever
# consumed with add_subdirectory would not need this; the consumer job in CI
# exists so that this file cannot drift.
include(GNUInstallDirs)

install(TARGETS procrustics
    EXPORT procrusticsTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

install(EXPORT procrusticsTargets
    FILE procrusticsTargets.cmake
    NAMESPACE procrustics::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/procrustics)

include(CMakePackageConfigHelpers)

configure_package_config_file(cmake/procrusticsConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/procrusticsConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/procrustics)

write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/procrusticsConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMinorVersion)

install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/procrusticsConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/procrusticsConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/procrustics)

# The zero-warning Doxygen gate. Only a top-level build owns the docs: a
# vendored tree must not require Doxygen from its consumer.
if (PROCRUSTICS_TOP_LEVEL)
    find_package(Doxygen QUIET)
    if (DOXYGEN_FOUND)
        add_custom_target(procrustics-docs
            COMMAND ${DOXYGEN_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/Doxyfile
            WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
            COMMENT "procrustics API reference (zero-warning gate)"
            VERBATIM)
    endif()
endif()

if (PROCRUSTICS_BUILD_TESTS)
    enable_testing()

    include(FetchContent)
    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.zip
        URL_HASH SHA256=40d4ec942217dcc84a9ebe2a68584ada7d4a33a8ee958755763278ea1c5e18ff)
    FetchContent_MakeAvailable(googletest)

    add_executable(procrustics-tests
        tests/contract_test.cpp
        tests/coordinates_metric_test.cpp
        tests/coordinates_test.cpp
        tests/coordinates_tric_test.cpp
        tests/finite_difference_test.cpp
        tests/force_fields.cpp
        tests/force_fields_test.cpp
        tests/harmonic_test.cpp
        tests/model_surfaces.cpp
        tests/model_surfaces_test.cpp
        tests/optimizer_test.cpp
        tests/rotation_tables.cpp
        tests/surface_test.cpp
        tests/symmetric_eigen_test.cpp
        tests/symmetry_test.cpp
        tests/thermochemistry_test.cpp
        tests/vpt2_test.cpp
        tests/root_following_test.cpp)
    target_include_directories(procrustics-tests PRIVATE tests ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(procrustics-tests PRIVATE procrustics gtest gtest_main)
    if (PROCRUSTICS_LONG_TESTS)
        target_compile_definitions(procrustics-tests PRIVATE PROCRUSTICS_LONG_TESTS=1)
    endif()

    set(_procrustics_header_check_sources)
    foreach(_header
            coordinates finite_difference harmonic optimizer root_following status surface
            thermochemistry vpt2)
        set(_header_check "${CMAKE_CURRENT_BINARY_DIR}/header_self_containment_${_header}.cpp")
        file(WRITE "${_header_check}" "#include <procrustics/${_header}.hpp>\n")
        list(APPEND _procrustics_header_check_sources "${_header_check}")
    endforeach()
    add_library(procrustics-header-self-containment OBJECT ${_procrustics_header_check_sources})
    target_include_directories(procrustics-header-self-containment PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_features(procrustics-header-self-containment PRIVATE cxx_std_23)
    if (MSVC)
        target_compile_options(procrustics-header-self-containment PRIVATE /W4)
        if (PROCRUSTICS_WERROR)
            target_compile_options(procrustics-header-self-containment PRIVATE /WX)
        endif()
    else()
        target_compile_options(procrustics-header-self-containment PRIVATE -Wall -Wextra)
        if (PROCRUSTICS_WERROR)
            target_compile_options(procrustics-header-self-containment PRIVATE -Werror)
        endif()
    endif()
    add_dependencies(procrustics-tests procrustics-header-self-containment)

    include(GoogleTest)
    gtest_discover_tests(procrustics-tests)
endif()
