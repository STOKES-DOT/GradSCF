cmake_minimum_required(VERSION 3.20)
project(gradscf_native LANGUAGES C CXX)
option(GRADSCF_LIBCINT_DIAGNOSTICS "Enable private libcint call counters" OFF)
option(GRADSCF_CUDA "Build CUDA grid, J/K, slab and RI kernels" OFF)
option(GRADSCF_CUDA_PLUGIN "Build only the separately installed CUDA extension" OFF)
if(GRADSCF_CUDA_PLUGIN)
  set(GRADSCF_CUDA ON)
endif()

set(GRADSCF_LIBINTX_SOURCE "" CACHE PATH "LibintX source tree for optional CUDA direct J/K and derivatives")
if(GRADSCF_LIBINTX_SOURCE AND NOT GRADSCF_CUDA)
  message(FATAL_ERROR "GRADSCF_LIBINTX_SOURCE requires GRADSCF_CUDA=ON")
endif()

if(GRADSCF_CUDA)
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "GradSCF CUDA kernels require Linux")
  endif()
  enable_language(CUDA)
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.1)
    message(FATAL_ERROR "GradSCF CUDA kernels require CUDA Toolkit 12.1 or newer")
  endif()
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_VISIBILITY_PRESET hidden)
endif()

if(NOT JAX_INCLUDE_DIR)
  message(FATAL_ERROR "Set JAX_INCLUDE_DIR using jax.ffi.include_dir()")
endif()
set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

add_library(gradscf_integrals SHARED)
target_include_directories(gradscf_integrals PRIVATE "${JAX_INCLUDE_DIR}")
find_package(Threads REQUIRED)
target_link_libraries(gradscf_integrals PRIVATE Threads::Threads)

# Keep CPU sources, BLAS and the CUDA toolchain independent for binary installs.
if(GRADSCF_CUDA_PLUGIN)
  set_target_properties(gradscf_integrals PROPERTIES OUTPUT_NAME gradscf_cuda)
else()
  # The vendor tree is read-only source; generated headers stay in the build tree.
  set(cint_VERSION 6.1.3)
  set(cint_SOVERSION 6)
  set(HAVE_EXPL 1)
  set(HAVE_SQRTL 1)
  set(HAVE_FABSL 1)
  configure_file(vendor/libcint/include/cint.h.in generated/cint.h)
  configure_file(vendor/libcint/src/cint_config.h.in generated/cint_config.h)
  configure_file(include/config.h generated/config.h COPYONLY)

  set(CINT_SOURCES
    cart2sph cint1e cint2e cint2c2e cint3c2e cint_bas fblas g1e g2e misc optimizer fmt
    rys_wheeler eigh rys_roots find_roots g1e_grids g3c1e g2c2e g3c2e)
  list(TRANSFORM CINT_SOURCES PREPEND "vendor/libcint/src/")
  list(TRANSFORM CINT_SOURCES APPEND ".c")
  target_sources(gradscf_integrals PRIVATE
    ${CINT_SOURCES} vendor/libcint/src/autocode/intor1.c
    vendor/libcint/src/autocode/int3c2e.c
    vendor/libcint/src/autocode/grad1.c vendor/libcint/src/autocode/grad2.c
    vendor/libcint/src/autocode/hess.c
    vendor/libcint/extensions/eri/fill_int2e.c csrc/ffi.cc csrc/geometry.cc csrc/geometry_hessian.cc csrc/geometry_higher.cc csrc/coefficients.cc csrc/exponents.cc csrc/compact.cc
    csrc/packed_eri.cc csrc/density_fitting.cc csrc/ri_geometry.cc csrc/direct_jk.cc csrc/direct_jk_geometry.cc csrc/packed_jk.cc csrc/eri_basis.cc csrc/diagnostics.cc csrc/ao_grid.cc csrc/becke_grid.cc
    vendor/libcint/extensions/ecp/gto/nr_ecp.c vendor/libcint/extensions/ecp/np_helper/np_helper.c csrc/ecp.cc)
  target_include_directories(gradscf_integrals PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/generated"
    vendor/libcint/src vendor/libcint/include vendor/libcint/extensions/ecp)

  if(GRADSCF_LIBCINT_DIAGNOSTICS)
    target_compile_definitions(gradscf_integrals PRIVATE GRADSCF_LIBCINT_DIAGNOSTICS=1)
  endif()
  if(APPLE)
    set_property(TARGET gradscf_integrals APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/exports.macos")
    find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)
    target_link_libraries(gradscf_integrals PRIVATE m ${ACCELERATE_FRAMEWORK})
  else()
    if(GRADSCF_BLAS_LIBRARY)
      if(NOT EXISTS "${GRADSCF_BLAS_LIBRARY}")
        message(FATAL_ERROR "GRADSCF_BLAS_LIBRARY does not exist")
      endif()
      set(BLAS_LIBRARIES "${GRADSCF_BLAS_LIBRARY}")
    else()
      find_package(BLAS REQUIRED)
    endif()
    target_link_libraries(gradscf_integrals PRIVATE m ${BLAS_LIBRARIES})
  endif()
  target_compile_options(gradscf_integrals PRIVATE
    $<$<COMPILE_LANGUAGE:C>:-Wno-deprecated-non-prototype>)
endif()

if(GRADSCF_CUDA)
  find_package(CUDAToolkit REQUIRED)
  target_sources(gradscf_integrals PRIVATE
    csrc/ao_grid_cuda.cu csrc/becke_grid_cuda.cu csrc/ri_exchange.cu
    csrc/libintx_jk.cu csrc/libintx_slab.cu csrc/libintx_ri.cu csrc/libintx_jk_ffi.cc)
  target_include_directories(gradscf_integrals PRIVATE "${CUDAToolkit_INCLUDE_DIRS}")
  target_compile_options(gradscf_integrals PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
  # Static cudart keeps the wheel independent of the build host toolkit path.
  target_link_libraries(gradscf_integrals PRIVATE CUDA::cudart_static)
  set_target_properties(gradscf_integrals PROPERTIES SKIP_BUILD_RPATH ON)
endif()
if(GRADSCF_LIBINTX_SOURCE)
  # Use the upstream Boys tables without building unrelated engines or tests.
  # Check the consumed source files even for a tarball without Git metadata.
  function(check_libintx_file relative expected)
    set(source "${GRADSCF_LIBINTX_SOURCE}/src/libintx/${relative}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source}")
    file(SHA256 "${source}" digest)
    if(NOT digest STREQUAL expected)
      message(FATAL_ERROR "LibintX ${relative} does not match 098ffa5e5df425ae78e4ed1302e3b4ec2735fe45")
    endif()
  endfunction()
  check_libintx_file(boys/boys.cc 4d51c180eeba5d4f4d27685a7c8b42b6a57541389fd3353aa1464629997413c2)
  check_libintx_file(cuda/boys.cc 18b3838537b7b06daca705a8dc812c66c078dc9e390ebc859886ac2a88e6b9ae)
  check_libintx_file(boys/boys.h cc65f79c994a7c60d9e92a504810d18c53d0f9e282200dd021171d04476a042b)
  check_libintx_file(boys/reference.h 984bd19f7804d04b89d61a1e41ae265325843bfcfce900f91d8e8c5dc71a5437)
  check_libintx_file(boys/chebyshev.h 9a6c1caea913dfbef7eb5e3b5631707f3fbfc4895d1f7b8f9b129826e2af6de6)
  check_libintx_file(boys/asymptotic.h 23a25dfa86d86dafc097215f2fa002f409088c5f9068afe1d1d781a3f0e24960)
  check_libintx_file(boys/cuda/chebyshev.h 00c2f2f15eab3aad3d5ad1cbfff00955249587528e070362933bc938142a7e3b)
  check_libintx_file(forward.h 5fec0430e0624cdc0bf95e3e67da313d18176faf8b447d1ace0290f54fcc4633)
  check_libintx_file(cuda/forward.h c50eed12987298bcd8b907d323458b138e6b355a4c6d5d81a18853384deab030)
  check_libintx_file(interpolate/chebyshev.h b7f3a5fd0f65937eb78dc6c642e94022d840672db452a56cca94045dbb3fb3b0)

  target_sources(gradscf_integrals PRIVATE
    "${GRADSCF_LIBINTX_SOURCE}/src/libintx/boys/boys.cc"
    "${GRADSCF_LIBINTX_SOURCE}/src/libintx/cuda/boys.cc")
  target_compile_definitions(gradscf_integrals PRIVATE GRADSCF_USE_LIBINTX_BOYS=1)
  set_target_properties(gradscf_integrals PROPERTIES CUDA_STANDARD 20)
  target_include_directories(gradscf_integrals PRIVATE
    "${GRADSCF_LIBINTX_SOURCE}/src"
    "${GRADSCF_LIBINTX_SOURCE}/include" "${GRADSCF_LIBINTX_SOURCE}/include/eigen3")
endif()

# Link-local vendor symbols cannot interpose with a separately imported PySCF.
if(APPLE)
  target_link_options(gradscf_integrals PRIVATE
    "LINKER:-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/exports.macos")
elseif(UNIX)
  set_property(TARGET gradscf_integrals APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/exports.map")
  target_link_options(gradscf_integrals PRIVATE
    "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map"
    "LINKER:-z,defs")
else()
  message(FATAL_ERROR "Native integral build currently supports Linux and macOS")
endif()
if(GRADSCF_OUTPUT_DIR)
  set_target_properties(gradscf_integrals PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${GRADSCF_OUTPUT_DIR}")
endif()
