cmake_minimum_required(VERSION 3.25)

project(tensor_foundry_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_PREFIX_PATH)
    set(CMAKE_PREFIX_PATH "/opt/libtorch")
endif()

find_package(Torch REQUIRED)

set(
        TENSOR_FOUNDRY_HEADERS
        include/config.h
        include/data/synthetic_data.h
        include/models/tensor_model.h
        include/models/factorized_model.h
        include/models/mlp_model.h
        include/models/model_factory.h
        include/training/trainer.h
        include/visualization/mlp_visualizer.h
)

set(
        TENSOR_FOUNDRY_SOURCES
        src/config.cpp
        src/data/synthetic_data.cpp
        src/models/factorized_model.cpp
        src/models/mlp_model.cpp
        src/models/model_factory.cpp
        src/training/trainer.cpp
        src/visualization/mlp_visualizer.cpp
)

add_library(tensor_foundry_core)

target_sources(
        tensor_foundry_core
        PRIVATE
        ${TENSOR_FOUNDRY_SOURCES}
        ${TENSOR_FOUNDRY_HEADERS}
)

target_include_directories(
        tensor_foundry_core
        PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(TARGET Torch::Torch)
    target_link_libraries(
            tensor_foundry_core
            PUBLIC
            Torch::Torch
    )
else()
    target_link_libraries(
            tensor_foundry_core
            PUBLIC
            ${TORCH_LIBRARIES}
    )
endif()

target_compile_features(
        tensor_foundry_core
        PUBLIC
        cxx_std_20
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(
            tensor_foundry_core
            PRIVATE
            -Wall
            -Wextra
            -Wpedantic
    )
endif()

add_executable(tensor_foundry_app src/main.cpp)

target_link_libraries(
        tensor_foundry_app
        PRIVATE
        tensor_foundry_core
)

set_target_properties(
        tensor_foundry_app
        PROPERTIES
        CXX_STANDARD 20
        BUILD_RPATH "/opt/libtorch/lib"
        INSTALL_RPATH "/opt/libtorch/lib"
)

add_executable(tensor_foundry_visualize_mlp src/visualize_mlp.cpp)

target_link_libraries(
        tensor_foundry_visualize_mlp
        PRIVATE
        tensor_foundry_core
)

set_target_properties(
        tensor_foundry_visualize_mlp
        PROPERTIES
        CXX_STANDARD 20
        BUILD_RPATH "/opt/libtorch/lib"
        INSTALL_RPATH "/opt/libtorch/lib"
)
