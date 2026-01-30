cmake_minimum_required(VERSION 3.10)
project(MiniRasterizer)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Try to find OpenCV through vcpkg toolchain (primary method)
find_package(OpenCV REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)

if(NOT OpenCV_FOUND)
    message(FATAL_ERROR "OpenCV not found. Please ensure VCPKG_ROOT environment variable is set correctly.")
endif()

include_directories(./include)

add_executable(Rasterizer 
    main.cpp 
    rasterizer.hpp 
    rasterizer.cpp 
    global.hpp 
    Triangle.hpp 
    Triangle.cpp 
    Texture.hpp 
    Texture.cpp 
    Shader.hpp 
    OBJ_Loader.h
)

target_link_libraries(Rasterizer 
    ${OpenCV_LIBS}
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

# Copy models directory to build directory
add_custom_command(TARGET Rasterizer POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
    "${CMAKE_SOURCE_DIR}/models"
    "$<TARGET_FILE_DIR:Rasterizer>/models"
    COMMENT "Copying models directory to build directory"
)

# Optional: Enable strict compilation warnings
# target_compile_options(Rasterizer PUBLIC -Wall -Wextra -pedantic)
