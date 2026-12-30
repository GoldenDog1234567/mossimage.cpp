# Only the Pascal kernel family needs two targets: sm_60 uses scalar integer products, sm_61 uses DP4A
# (sm_61 SASS also runs on sm_62). The shared SIMT kernels in sm75.cmake need only sm_60.
set(_mi_sm60_sources ${MOSSINFER_SOURCES})
list(FILTER _mi_sm60_sources INCLUDE REGEX ".*/src/kernels/sm60/[^/]*\\.cu$")
if(_mi_sm60_sources)
  get_target_property(_mi_core_sources mossinfer_core SOURCES)
  list(REMOVE_ITEM _mi_core_sources ${_mi_sm60_sources})
  set_property(TARGET mossinfer_core PROPERTY SOURCES ${_mi_core_sources})
  unset(_mi_core_sources)
  if(MOSSINFER_SM60)
    add_library(mossinfer_sm60 OBJECT ${_mi_sm60_sources})
    set_target_properties(mossinfer_sm60 PROPERTIES CUDA_ARCHITECTURES "60-real;61-real" POSITION_INDEPENDENT_CODE ON
                          CUDA_SEPARABLE_COMPILATION OFF CUDA_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
    target_include_directories(mossinfer_sm60 PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
    target_include_directories(mossinfer_sm60 SYSTEM PRIVATE ${CMAKE_SOURCE_DIR}/third_party/cutlass/include
                               ${CMAKE_SOURCE_DIR}/third_party/cutlass/tools/util/include)
    target_compile_options(mossinfer_sm60 PRIVATE --expt-relaxed-constexpr -lineinfo ${MOSSINFER_CUDA_HOST_WARN})
    target_sources(mossinfer_core PRIVATE $<TARGET_OBJECTS:mossinfer_sm60>)
    target_compile_definitions(mossinfer_core PRIVATE MOSSINFER_HAVE_SM60=1)
    set_property(SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/gdn/chunk_rule.cu
                 APPEND PROPERTY COMPILE_DEFINITIONS MOSSINFER_HAVE_SM60=1)
  endif()
endif()
unset(_mi_sm60_sources)
