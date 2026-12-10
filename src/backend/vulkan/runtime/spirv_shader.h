/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

#ifndef TVM_RUNTIME_VULKAN_SPIRV_SHADER_H_
#define TVM_RUNTIME_VULKAN_SPIRV_SHADER_H_

#include <tvm/ffi/error.h>
#include <tvm/ffi/function.h>
#include <tvm/runtime/base.h>
#include <tvm/runtime/device_api.h>
#include <tvm/support/io.h>
#include <tvm/support/serializer.h>

#include <array>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tvm {
namespace runtime {
namespace spirv {

struct SPIRVShader {
  /*! \brief header flag */
  uint32_t flag{0};
  /*! \brief Data segment */
  std::vector<uint32_t> data;

  // TVM emits one entry point with LocalSize, or LocalSizeId with uint32 constants.
  // Return zeros for missing/unsupported modes or a malformed instruction stream.
  std::array<uint32_t, 3> GetLocalSize() const {
    if (data.size() < 5 || data[0] != 0x07230203) return {};
    std::array<uint32_t, 3> local_size{};
    bool uses_ids = false;
    std::unordered_set<uint32_t> uint32_types;
    std::unordered_map<uint32_t, uint32_t> constants;
    for (size_t i = 5; i < data.size();) {
      uint32_t word_count = data[i] >> 16;
      if (word_count == 0 || word_count > data.size() - i) return {};
      // Runtime-only Android builds do not require SPIR-V headers.
      constexpr uint32_t kOpExecutionMode = 16;
      constexpr uint32_t kLocalSize = 17;
      constexpr uint32_t kOpExecutionModeId = 331;
      constexpr uint32_t kLocalSizeId = 38;
      constexpr uint32_t kOpTypeInt = 21;
      constexpr uint32_t kOpConstant = 43;
      uint32_t opcode = data[i] & 0xffff;
      if (word_count == 6 && ((opcode == kOpExecutionMode && data[i + 2] == kLocalSize) ||
                              (opcode == kOpExecutionModeId && data[i + 2] == kLocalSizeId))) {
        local_size = {data[i + 3], data[i + 4], data[i + 5]};
        uses_ids = opcode == kOpExecutionModeId;
      } else if (opcode == kOpTypeInt && word_count == 4 && data[i + 2] == 32 && data[i + 3] == 0) {
        uint32_t id = data[i + 1];
        if (!id || id >= data[3] || constants.count(id) || !uint32_types.insert(id).second) {
          return {};
        }
      } else if (opcode == kOpConstant && word_count == 4 && uint32_types.count(data[i + 1])) {
        uint32_t id = data[i + 2];
        if (!id || id >= data[3] || uint32_types.count(id) ||
            !constants.emplace(id, data[i + 3]).second) {
          return {};
        }
      }
      i += word_count;
    }
    if (uses_ids) {
      for (auto& size : local_size) {
        auto constant = constants.find(size);
        if (constant == constants.end()) return {};
        size = constant->second;
      }
    }
    return local_size;
  }

  void Save(support::Stream* writer) const {
    writer->Write(flag);
    writer->Write(data);
  }
  bool Load(support::Stream* reader) {
    if (!reader->Read(&flag)) return false;
    if (!reader->Read(&data)) return false;
    return true;
  }
};

}  // namespace spirv

using spirv::SPIRVShader;
}  // namespace runtime
}  // namespace tvm

namespace tvm {
namespace support {
template <>
struct Serializer<::tvm::runtime::spirv::SPIRVShader> {
  static constexpr bool enabled = true;
  static void Write(Stream* strm, const ::tvm::runtime::spirv::SPIRVShader& data) {
    data.Save(strm);
  }
  static bool Read(Stream* strm, ::tvm::runtime::spirv::SPIRVShader* data) {
    return data->Load(strm);
  }
};
}  // namespace support
}  // namespace tvm
#endif  // TVM_RUNTIME_VULKAN_SPIRV_SHADER_H_
