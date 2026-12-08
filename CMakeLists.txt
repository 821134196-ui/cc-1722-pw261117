cmake_minimum_required(VERSION 3.10)
project(advecdiff CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_compile_options(-Wall -Wextra -Wpedantic)

add_executable(advecdiff
    src/main.cpp
    src/config.cpp
    src/solver.cpp
)

add_executable(test_solver
    tests/test_solver.cpp
    src/config.cpp
    src/solver.cpp
)
target_include_directories(test_solver PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

enable_testing()
add_test(NAME cxx_unit_tests COMMAND test_solver)
