# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

# Be compatible with older version of CMake
find_vulkan(${TVM_TIRX_USE_VULKAN} ${TVM_TIRX_USE_KHRONOS_SPIRV})

if(TVM_TIRX_USE_VULKAN_QCOM_COOPERATIVE_MATRIX AND NOT TVM_TIRX_USE_VULKAN)
  message(FATAL_ERROR "QCOM cooperative matrices require TVM_TIRX_USE_VULKAN")
endif()

if(TVM_TIRX_USE_VULKAN)
  if(NOT Vulkan_FOUND)
    message(FATAL_ERROR "Cannot find Vulkan, TVM_TIRX_USE_VULKAN=" ${TVM_TIRX_USE_VULKAN})
  endif()
  include_directories(SYSTEM ${Vulkan_INCLUDE_DIRS})
  include(CheckCXXSourceCompiles)
  include(CMakePushCheckState)
  cmake_push_check_state(RESET)
  set(CMAKE_REQUIRED_INCLUDES ${Vulkan_INCLUDE_DIRS})
  if(TVM_TIRX_USE_VULKAN_QCOM_COOPERATIVE_MATRIX)
    set(CMAKE_REQUIRED_DEFINITIONS -DTVM_VULKAN_REQUIRE_QCOM_HEADERS=1)
  endif()
  if(TVM_TIRX_USE_VULKAN_QCOM_COOPERATIVE_MATRIX OR
     NOT CMAKE_SYSTEM_NAME STREQUAL "Android")
    set(_qcom_spirv_check "")
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Android")
      set(_qcom_spirv_check "#include <spirv.hpp>
        static_assert(spv::OpTypeCooperativeMatrixKHR > 0);
        static_assert(spv::OpCompositeConstructCoopMatQCOM > 0);
        static_assert(spv::CapabilityWorkgroupMemoryExplicitLayout16BitAccessKHR > 0);")
    endif()
    unset(TVM_VULKAN_QCOM_COOPERATIVE_MATRIX_HEADERS CACHE)
    check_cxx_source_compiles("#ifdef TVM_VULKAN_REQUIRE_QCOM_HEADERS
    #include <vulkan/vulkan.h>
    #endif
    ${_qcom_spirv_check}
    int main() {
      #ifdef TVM_VULKAN_REQUIRE_QCOM_HEADERS
      VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix{};
      VkPhysicalDeviceCooperativeMatrixConversionFeaturesQCOM conversion{};
      VkPhysicalDeviceVulkanMemoryModelFeatures memory{};
      VkPhysicalDeviceSubgroupSizeControlFeatures subgroup{};
      matrix.cooperativeMatrix = conversion.cooperativeMatrixConversion =
        memory.vulkanMemoryModel = subgroup.computeFullSubgroups = VK_TRUE;
      #endif
      return 0;
    }" TVM_VULKAN_QCOM_COOPERATIVE_MATRIX_HEADERS)
    if(TVM_TIRX_USE_VULKAN_QCOM_COOPERATIVE_MATRIX AND
       NOT TVM_VULKAN_QCOM_COOPERATIVE_MATRIX_HEADERS)
      message(FATAL_ERROR "QCOM Vulkan builds require headers declaring "
        "VK_KHR_cooperative_matrix, VK_QCOM_cooperative_matrix_conversion, "
        "Vulkan memory model and subgroup size control, plus matching SPIR-V headers "
        "for host codegen. Set Vulkan_INCLUDE_DIRS to suitable include directories.")
    endif()
  endif()
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Android")
    set(TVM_SPIRV_KHR_COOPERATIVE_MATRIX ${TVM_VULKAN_QCOM_COOPERATIVE_MATRIX_HEADERS})
    set(TVM_SPIRV_QCOM_COOPERATIVE_MATRIX_CONVERSION
      ${TVM_VULKAN_QCOM_COOPERATIVE_MATRIX_HEADERS})
    set(TVM_SPIRV_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT
      ${TVM_VULKAN_QCOM_COOPERATIVE_MATRIX_HEADERS})
  endif()
  cmake_pop_check_state()
endif()

# Android builds only the device runtime; SPIRV-Tools belongs to the host compiler.
if(TVM_TIRX_USE_VULKAN AND NOT CMAKE_SYSTEM_NAME STREQUAL "Android")
  if(TVM_TIRX_USE_SPIRV_KHR_INTEGER_DOT_PRODUCT)
    add_definitions(-DTVM_SPIRV_KHR_INTEGER_DOT_PRODUCT=1)
    message(STATUS "Enable SPIRV_KHR_INTEGER_DOT_PRODUCT")
  endif()
  if(TVM_SPIRV_KHR_COOPERATIVE_MATRIX)
    add_definitions(-DTVM_SPIRV_KHR_COOPERATIVE_MATRIX=1)
  endif()
  if(TVM_SPIRV_QCOM_COOPERATIVE_MATRIX_CONVERSION)
    add_definitions(-DTVM_SPIRV_QCOM_COOPERATIVE_MATRIX_CONVERSION=1)
  endif()
  if(TVM_SPIRV_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT)
    add_definitions(-DTVM_SPIRV_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT=1)
  endif()
  message(STATUS "Build with Vulkan support")
  file(GLOB COMPILER_VULKAN_SRCS CONFIGURE_DEPENDS src/backend/vulkan/codegen/build_vulkan.cc
    src/backend/vulkan/codegen/codegen_spirv.cc
    src/backend/vulkan/codegen/intrin_rule_spirv.cc
    src/backend/vulkan/codegen/ir_builder.cc
    src/backend/vulkan/codegen/spirv_support.cc
    src/backend/vulkan/codegen/spirv_utils.cc
  )
  list(APPEND COMPILER_SRCS ${COMPILER_VULKAN_SRCS})
  list(APPEND TVM_LINKER_LIBS ${Vulkan_SPIRV_TOOLS_LIBRARY})
  add_definitions(-DTVM_ENABLE_SPIRV=1)
endif()

if(TVM_TIRX_USE_VULKAN)
  message(STATUS "Build vulkan device runtime")

  file(GLOB RUNTIME_VULKAN_SRCS CONFIGURE_DEPENDS src/backend/vulkan/runtime/*.cc)

  add_library(tvm_runtime_vulkan_objs OBJECT ${RUNTIME_VULKAN_SRCS})
  target_link_libraries(tvm_runtime_vulkan_objs PUBLIC tvm_tirx_header)
  set_target_properties(tvm_runtime_vulkan_objs PROPERTIES POSITION_INDEPENDENT_CODE ON)
  add_library(tvm_runtime_vulkan SHARED $<TARGET_OBJECTS:tvm_runtime_vulkan_objs>)
  install(TARGETS tvm_runtime_vulkan DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT tvm_tirx)
  list(APPEND TVM_RUNTIME_BACKEND_LIBS tvm_runtime_vulkan)
  target_link_libraries(tvm_runtime_vulkan PUBLIC tvm_runtime PRIVATE ${Vulkan_LIBRARY})
  tvm_tirx_configure_target(tvm_runtime_vulkan_objs)
  tvm_tirx_configure_target(tvm_runtime_vulkan)
endif(TVM_TIRX_USE_VULKAN)
