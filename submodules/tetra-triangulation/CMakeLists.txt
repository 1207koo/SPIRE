cmake_minimum_required(VERSION 3.19)
project(tetra_triangulation LANGUAGES CXX CUDA)

find_package(Python COMPONENTS Interpreter Development REQUIRED)
list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
find_package(Torch REQUIRED MODULE)
find_package(CGAL REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(tetranerf_cpp_extension
    src/triangulation.cpp
    src/py_binding.cpp)
target_include_directories(tetranerf_cpp_extension PRIVATE
    ${TORCH_INCLUDE_DIRS} ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_link_directories(tetranerf_cpp_extension PRIVATE ${TORCH_LIBRARY_DIRS})
target_link_libraries(tetranerf_cpp_extension PRIVATE ${TORCH_LIBRARIES} CGAL::CGAL)
target_compile_definitions(tetranerf_cpp_extension PRIVATE
    _GLIBCXX_USE_CXX11_ABI=${TORCH_CXX11_ABI})
target_compile_features(tetranerf_cpp_extension PRIVATE cxx_std_17)
set_target_properties(tetranerf_cpp_extension PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tetranerf/utils/extension")
