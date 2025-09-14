cmake_minimum_required(VERSION 3.18)
project(my_torch_ops)

find_package(Torch REQUIRED)
find_package(Python3 COMPONENTS Development REQUIRED)

# Source files
set(SRC
    my_ops/torch_bindings.cpp
    my_ops/my_op.cpp
)

# Build shared library
add_library(my_ops SHARED ${SRC})
target_link_libraries(my_ops "${TORCH_LIBRARIES}" Python3::Python)
set_property(TARGET my_ops PROPERTY CXX_STANDARD 17)

# Compilation flags for debugging
set_target_properties(my_ops PROPERTIES
    COMPILE_FLAGS "-g -O0"
)



