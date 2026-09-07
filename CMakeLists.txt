cmake_minimum_required(VERSION 3.16)

# change this to your desired addon name
# make sure, that the name matches exactly the argument of PYBIND11_MODULE()
set(addon_name ngs_amgx)

find_program(AMGX_AR NAMES ar llvm-ar llvm-ar-22 llvm-ar-21 REQUIRED)
find_program(AMGX_RANLIB NAMES ranlib llvm-ranlib llvm-ranlib-22 llvm-ranlib-21 REQUIRED)
foreach(_lang C CXX CUDA)
  set(CMAKE_${_lang}_COMPILER_AR "${AMGX_AR}" CACHE FILEPATH "Archiver" FORCE)
  set(CMAKE_${_lang}_COMPILER_RANLIB "${AMGX_RANLIB}" CACHE FILEPATH "Ranlib" FORCE)
endforeach()
set(CMAKE_AR "${AMGX_AR}" CACHE FILEPATH "Archiver" FORCE)
set(CMAKE_RANLIB "${AMGX_RANLIB}" CACHE FILEPATH "Ranlib" FORCE)

project(${addon_name})
enable_language(CUDA)   # the gather/scatter kernels of the device path
include(ngsolve_addon.cmake)

# change the source file arguments to your source files
add_ngsolve_addon(${addon_name}
  src/python_export.cpp
  src/amgx_preconditioner.cpp
  src/amgx_device.cu
)

# AMGX headers and build outputs
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
  set(CMAKE_C_COMPILER_LAUNCHER ${CCACHE_PROGRAM})
  set(CMAKE_CXX_COMPILER_LAUNCHER ${CCACHE_PROGRAM})
set(CMAKE_CUDA_COMPILER_LAUNCHER ${CCACHE_PROGRAM})
endif()

# AMGX adds --Werror cross-execution-space-call; disable warnings-as-errors
set(AMGX_NVCC_WERROR OFF CACHE BOOL "Treat NVCC warnings as errors" FORCE)

set(AMGX_BUILD_SHARED OFF CACHE BOOL "Build the AMGX shared library" FORCE)
set(AMGX_BUILD_EXAMPLES OFF CACHE BOOL "Build the AMGX example binaries" FORCE)
set(AMGX_BUILD_TESTS OFF CACHE BOOL "Build the AMGX unit-test targets" FORCE)

set(AMGX_NO_RPATH True CACHE BOOL "Don't build RPATH" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build shared libs" FORCE)
add_subdirectory(AMGX AMGX_build)
find_package(CUDAToolkit REQUIRED)
target_include_directories(${addon_name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/AMGX/include)
target_link_libraries(${addon_name} PRIVATE amgx CUDA::cudart CUDA::cuda_driver)

# install the compiled python module and __init__.py ( don't change this )
set(install_dir ${ADDON_INSTALL_DIR_PYTHON}/${addon_name})
install(TARGETS ${addon_name} DESTINATION ${install_dir})
install(FILES src/__init__.py DESTINATION ${install_dir})

# generate stub files for autocomplete in IDEs
# this must be done at the very end (such that the stubgen generation happens after the python modules are installed)
ngsolve_generate_stub_files(${addon_name})
