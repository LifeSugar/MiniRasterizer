cmake_minimum_required(VERSION 3.10)
project(MiniRasterizer)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find required packages
find_package(SDL2 CONFIG REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)

include_directories(./include)

add_executable(Rasterizer 
    main.cpp 
    rasterizer.hpp 
    rasterizer.cpp 
    global.hpp 
    stb_impl.cpp
    Triangle.hpp 
    Triangle.cpp 
    Texture.hpp 
    Texture.cpp 
    Shader.hpp 
    OBJ_Loader.h
)

target_link_libraries(Rasterizer 
    $<TARGET_NAME_IF_EXISTS:SDL2::SDL2main>
    $<IF:$<TARGET_EXISTS:SDL2::SDL2>,SDL2::SDL2,SDL2::SDL2-static>
    Eigen3::Eigen
)

# Add Eigen3 include directories for compatibility with eigen3/ prefix
target_include_directories(Rasterizer PRIVATE 
    ${EIGEN3_INCLUDE_DIR}/..
)

# Set working directory for VS debugger to project root
set_target_properties(Rasterizer PROPERTIES
    VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

# Optional: Enable strict compilation warnings
# target_compile_options(Rasterizer PUBLIC -Wall -Wextra -pedantic)
