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

"""Native SPIR-V codegen checks; no Vulkan device is required."""

import re
import shutil
import struct
import subprocess
import tempfile

import pytest
import tvm_ffi

import tvm_tirx
from tvm_tirx.script import tirx as T


def _build_module(func, **attrs):
    target = tvm_tirx.target.Target(
        {
            "kind": "vulkan",
            "vulkan_api_version": (1 << 22) | (1 << 12),
            "max_spirv_version": 0x10300,
            "supports_float16": True,
            "supports_16bit_buffer": True,
            "supports_khr_cooperative_matrix": True,
            "thread_warp_size": 32,
            **attrs,
        }
    )
    build = tvm_ffi.get_global_func("target.build.vulkan", allow_missing=True)
    if build is None:
        pytest.skip("Vulkan codegen is not built")
    return build(tvm_tirx.IRModule({"main": func}), target)


def _build(func, **attrs):
    return _build_module(func, **attrs).inspect_source()


def _spirv_binary(module):
    from tvm_tirx.runtime import _ffi_api

    packed = _ffi_api.ModulePackImportsToC(module, False, "")
    data = bytes(int(value, 16) for value in re.findall(r"0x([0-9a-f]{2})", packed))
    magic = struct.pack("<I", 0x07230203)
    assert data.count(magic) == 1
    offset = data.index(magic)
    word_count = struct.unpack_from("<Q", data, offset - 8)[0]
    return data[offset : offset + word_count * 4]


def test_implicit_workgroup_array_keeps_interface_and_local_structs():
    @T.function
    def main(A_data: T.Ptr(T.float32), C_data: T.Ptr(T.float32)):
        T.func_attr({"calling_conv": 2, "global_symbol": "main", "tirx.noalias": True})
        A = T.decl_tensor(A_data, ty_args=[T.Tensor((64,), "float32")])
        C = T.decl_tensor(C_data, ty_args=[T.Tensor((64,), "float32")])
        tx = T.launch_thread("threadIdx.x", 64)
        shared = T.alloc_tensor(ty_args=[T.Tensor((64,), "float32", scope="shared")])
        local = T.alloc_tensor(ty_args=[T.Tensor((1,), "float32", scope="local")])
        local[0] = A[tx]
        shared[tx] = local[0]
        T.gpu_storage_sync("shared")
        C[tx] = shared[tx]

    module = _build_module(
        main,
        supports_khr_cooperative_matrix=False,
        supports_storage_buffer_storage_class=True,
        max_spirv_version=0x10500,
        vulkan_api_version=(1 << 22) | (2 << 12),
    )
    source = module.inspect_source()
    pointers = dict(re.findall(r"(%\w+) = OpTypePointer Workgroup (%\w+)", source))
    assert len(pointers) >= 1
    for pointee in pointers.values():
        if re.search(rf"{pointee} = OpTypeArray\b", source):
            break
    else:
        pytest.fail("Implicit Workgroup variables must point directly to arrays")
    assert re.search(r"OpTypePointer Function %_struct_", source)
    assert re.search(r"OpTypePointer StorageBuffer %_struct_", source)
    assert "OpMemoryModel Logical GLSL450" in source
    assert "WorkgroupMemoryExplicitLayout" not in source
    validator = shutil.which("spirv-val")
    if validator is None:
        pytest.skip("SPIRV-Tools is not installed")
    with tempfile.NamedTemporaryFile(suffix=".spv") as binary:
        binary.write(_spirv_binary(module))
        binary.flush()
        subprocess.run([validator, "--target-env", "vulkan1.2", binary.name], check=True)


def _conversion(
    dtype="float16",
    lanes=1,
    scope="wmma.matrix_a",
    k=None,
    extent=None,
    array_dtype=None,
    m=8,
    n=16,
):
    k = (
        k
        if k is not None
        else (32 if dtype.startswith(("int", "uint")) else 16 if dtype == "float16" else 8)
    )
    rows, cols = (
        (k, n) if scope == "wmma.matrix_b" else (m, n if scope == "wmma.accumulator" else k)
    )
    length = rows if scope == "wmma.matrix_b" else cols
    extent = extent if extent is not None else length // lanes
    array_dtype = array_dtype or (dtype if lanes == 1 else f"{dtype}x{lanes}")
    shape = f"{m}, {n}, {k}"

    @T.function
    def main():
        T.func_attr({"calling_conv": 2, "global_symbol": "main", "tirx.noalias": True})
        _tx = T.launch_thread("threadIdx.x", 32)
        fragment = T.alloc_tensor(
            ty_args=[T.Tensor((rows * cols,), dtype, scope=scope)],
            annotations={"fragment_shape": shape},
        )
        values = T.alloc_tensor(ty_args=[T.Tensor((extent,), array_dtype, scope="local")])
        T.gpu_construct_coopmat_qcom(fragment.data, m, n, k, values.data)
        T.gpu_deconstruct_coopmat_qcom(fragment.data, m, n, k, values.data)

    return main


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("lanes", [1, 2, 4])
@pytest.mark.parametrize(
    "scope,use", [("wmma.matrix_a", 0), ("wmma.matrix_b", 1), ("wmma.accumulator", 2)]
)
def test_qcom_conversion(dtype, lanes, scope, use):
    source = _build(
        _conversion(dtype, lanes, scope), supports_qcom_cooperative_matrix_conversion=True
    )
    assert 'OpExtension "SPV_QCOM_cooperative_matrix_conversion"' in source
    assert "OpCapability CooperativeMatrixConversionQCOM" in source
    assert "OpMemoryModel Logical Vulkan" in source
    assert "OpCompositeConstructCoopMatQCOM" in source
    assert "OpCompositeExtractCoopMatQCOM" in source
    assert re.search(rf"OpTypeCooperativeMatrixKHR .* %uint_{use}\b", source)
    assert "OpBitcast" not in source


@pytest.mark.parametrize("lanes", [1, 2, 4])
@pytest.mark.parametrize(
    "dtype,scope",
    [
        ("int8", "wmma.matrix_a"),
        ("int8", "wmma.matrix_b"),
        ("uint8", "wmma.matrix_a"),
        ("uint8", "wmma.matrix_b"),
        ("int32", "wmma.accumulator"),
        ("uint32", "wmma.accumulator"),
    ],
)
def test_qcom_integer_conversion(dtype, lanes, scope):
    source = _build(
        _conversion(dtype, lanes, scope),
        supports_qcom_cooperative_matrix_conversion=True,
        supports_int8=True,
        supports_8bit_buffer=True,
        supports_storage_buffer_storage_class=True,
    )
    assert "OpCompositeConstructCoopMatQCOM" in source
    assert "OpCompositeExtractCoopMatQCOM" in source
    assert (
        f"OpTypeInt {8 if dtype.endswith('8') else 32} {int(not dtype.startswith('u'))}" in source
    )


def _multiply(dtype="float16", out_dtype=None, layout="row_major", b_dtype=None):
    out_dtype = out_dtype or dtype
    b_dtype = b_dtype or dtype
    k = 32 if dtype in ("int8", "uint8") else 16
    zero = tvm_tirx.tirx.const(0, out_dtype)
    shape = f"16, 16, {k}"

    @T.function
    def main():
        T.func_attr({"calling_conv": 2, "global_symbol": "main", "tirx.noalias": True})
        _tx = T.launch_thread("threadIdx.x", 32)
        data = T.alloc_tensor(ty_args=[T.Tensor((16 * k,), dtype, scope="shared")])
        output = T.alloc_tensor(ty_args=[T.Tensor((256,), out_dtype, scope="shared")])
        a = T.alloc_tensor(
            ty_args=[T.Tensor((16 * k,), dtype, scope="wmma.matrix_a")],
            annotations={"fragment_shape": shape},
        )
        b = T.alloc_tensor(
            ty_args=[T.Tensor((k * 16,), b_dtype, scope="wmma.matrix_b")],
            annotations={"fragment_shape": shape},
        )
        c = T.alloc_tensor(
            ty_args=[T.Tensor((256,), out_dtype, scope="wmma.accumulator")],
            annotations={"fragment_shape": shape},
        )
        data[0] = T.Cast(dtype, 0)
        T.gpu_storage_sync("shared")
        T.gpu_load_matrix_sync(a.data, 16, 16, k, 0, data.ptr_to([0]), k, layout)
        T.gpu_load_matrix_sync(b.data, 16, 16, k, 0, data.ptr_to([0]), 16, layout)
        T.gpu_fill_fragment(c.data, 16, 16, k, 0, zero)
        T.gpu_mma_sync(c.data, 0, a.data, 0, b.data, 0, c.data, 0)
        T.gpu_store_matrix_sync(c.data, 16, 16, k, 0, output.ptr_to([0]), 16, layout)
        T.evaluate(output[0])

    return main


def test_matrix_load_writes_fragment():
    module = tvm_tirx.IRModule({"main": _multiply()})
    lowered = tvm_tirx.tirx.transform.RemoveNoOp()(module)
    loads = []

    def collect(call):
        if call.op.same_as(tvm_tirx.ir.Op.get("tirx.gpu_load_matrix_sync")):
            loads.append(call)

    tvm_ffi.structural_walk(lowered, (tvm_tirx.ir.Call, collect), order="post")
    assert len(loads) == 2, "Matrix loads write their destination fragments and must not be deleted"


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("layout", ["row_major", "col_major"])
@pytest.mark.parametrize("version", [0x10300, 0x10400, 0x10500, 0x10600])
def test_khr_matrix(dtype, layout, version):
    source = _build(
        _multiply(dtype, layout=layout),
        max_spirv_version=version,
        supports_cooperative_matrix=True,
        vulkan_api_version=(1 << 22) | ((3 if version == 0x10600 else 2) << 12),
    )
    assert f"; Version: 1.{(version >> 8) & 0xFF}" in source
    assert source.count("OpTypeCooperativeMatrixKHR") == 3
    for op in ["Load", "Store", "MulAdd"]:
        assert f"OpCooperativeMatrix{op}KHR" in source
    for op in ["OpLoad", "OpStore", "OpCooperativeMatrixLoadKHR", "OpCooperativeMatrixStoreKHR"]:
        assert re.search(rf"{op} .*NonPrivatePointer", source)
    layout_id = 0 if layout == "row_major" else 1
    assert re.search(rf"OpCooperativeMatrixLoadKHR .* %int_{layout_id} %int_16\b", source)
    assert "CooperativeMatrixNV" not in source
    assert "CooperativeMatrixConversionQCOM" not in source
    assert ("OpExecutionModeId" in source) == (version == 0x10600)


def test_khr_barrier_availability_visibility():
    source = _build(_multiply())
    # AcquireRelease | WorkgroupMemory | MakeAvailable | MakeVisible.
    assert "OpConstant %int 24840" in source
    assert re.search(r"OpControlBarrier .* %int_24840\b", source)


@pytest.mark.parametrize("dtype", ["int8", "uint8"])
@pytest.mark.parametrize("out_dtype", ["int32", "uint32"])
def test_khr_integer_multiply(dtype, out_dtype):
    source = _build(
        _multiply(dtype, out_dtype),
        supports_int8=True,
        supports_8bit_buffer=True,
        supports_storage_buffer_storage_class=True,
    )
    assert "OpCapability Int8" in source
    assert "OpCapability StorageBuffer8BitAccess" in source
    assert f"OpTypeInt 8 {int(dtype == 'int8')}" in source
    for matrix in ("A", "B"):
        assert (f"Matrix{matrix}SignedComponentsKHR" in source) == (dtype == "int8")
    for matrix in ("C", "Result"):
        assert (f"Matrix{matrix}SignedComponentsKHR" in source) == (out_dtype == "int32")


@pytest.mark.parametrize("version", [0x10400, 0x10500])
def test_fp16_workgroup_explicit_layout_block(version):
    @T.function
    def main():
        T.func_attr({"calling_conv": 2, "global_symbol": "main", "tirx.noalias": True})
        _tx = T.launch_thread("threadIdx.x", 1)
        a = T.alloc_tensor(ty_args=[T.Tensor((1024,), "float16", scope="shared")])
        b = T.alloc_tensor(ty_args=[T.Tensor((1024,), "float16", scope="shared")])
        a[0] = T.float16(1)
        b[0] = a[0]
        T.evaluate(b[0])

    module = _build_module(
        main,
        max_spirv_version=version,
        vulkan_api_version=(1 << 22) | (2 << 12),
        supports_workgroup_memory_explicit_layout=True,
        supports_workgroup_memory_explicit_layout_16bit_access=True,
    )
    source = module.inspect_source()
    assert source.count("OpVariable %_ptr_Workgroup") == 1
    assert "OpCapability WorkgroupMemoryExplicitLayoutKHR" in source
    assert "OpCapability WorkgroupMemoryExplicitLayout16BitAccessKHR" in source
    assert 'OpExtension "SPV_KHR_workgroup_memory_explicit_layout"' in source
    root_type = re.search(r"OpDecorate (%\w+) Block", source).group(1)
    assert re.search(rf"OpMemberDecorate {root_type} 0 Offset 0\b", source)
    assert re.search(rf"OpMemberDecorate {root_type} 1 Offset 2048\b", source)
    assert source.count("ArrayStride 2") == 2
    entry_point = next(line for line in source.splitlines() if "OpEntryPoint" in line)
    root_variable = re.search(r"(%\w+) = OpVariable %_ptr_Workgroup", source).group(1)
    assert root_variable in entry_point
    assert "%a" not in entry_point and "%b" not in entry_point

    spirv_val = shutil.which("spirv-val")
    if spirv_val:
        with tempfile.NamedTemporaryFile(suffix=".spv") as output:
            output.write(_spirv_binary(module))
            output.flush()
            subprocess.run([spirv_val, "--target-env", "vulkan1.2", output.name], check=True)


def test_fp16_workgroup_explicit_layout_requires_all_features():
    source = _build(
        _multiply(),
        max_spirv_version=0x10400,
        supports_workgroup_memory_explicit_layout=True,
        supports_workgroup_memory_explicit_layout_16bit_access=False,
    )
    assert "WorkgroupMemoryExplicitLayout" not in source
    assert "SPV_KHR_workgroup_memory_explicit_layout" not in source
    assert source.count("OpVariable %_ptr_Workgroup") == 2


def test_workgroup_explicit_layout_availability_does_not_force_spirv_1_4():
    source = _build(
        _multiply(),
        max_spirv_version=0x10300,
        supports_workgroup_memory_explicit_layout=True,
        supports_workgroup_memory_explicit_layout_16bit_access=True,
    )
    assert "; Version: 1.3" in source
    assert "WorkgroupMemoryExplicitLayout" not in source
    assert source.count("OpVariable %_ptr_Workgroup") == 2


@pytest.mark.parametrize("limit,passes", [(72, False), (80, True)])
def test_workgroup_explicit_layout_budget_includes_padding(limit, passes):
    @T.function
    def main():
        T.func_attr({"calling_conv": 2, "global_symbol": "main", "tirx.noalias": True})
        _tx = T.launch_thread("threadIdx.x", 1)
        _a = T.alloc_tensor(ty_args=[T.Tensor((4,), "float16", scope="shared")])
        _b = T.alloc_tensor(ty_args=[T.Tensor((4,), "float32x4", scope="shared")])
        T.evaluate(0)

    attrs = {
        "max_spirv_version": 0x10400,
        "max_shared_memory_per_block": limit,
        "supports_workgroup_memory_explicit_layout": True,
        "supports_workgroup_memory_explicit_layout_16bit_access": True,
    }
    if not passes:
        with pytest.raises(RuntimeError, match="uses 80 bytes"):
            _build(main, **attrs)
        return
    source = _build(main, **attrs)
    root_type = re.search(r"OpDecorate (%\w+) Block", source).group(1)
    assert re.search(rf"OpMemberDecorate {root_type} 0 Offset 0\b", source)
    assert re.search(rf"OpMemberDecorate {root_type} 1 Offset 16\b", source)


@pytest.mark.parametrize("limit,passes", [(88, False), (96, True)])
def test_workgroup_explicit_layout_budget_includes_trailing_alignment(limit, passes):
    @T.function
    def main():
        T.func_attr({"calling_conv": 2, "global_symbol": "main", "tirx.noalias": True})
        _tx = T.launch_thread("threadIdx.x", 1)
        _a = T.alloc_tensor(ty_args=[T.Tensor((4,), "float16", scope="shared")])
        _b = T.alloc_tensor(ty_args=[T.Tensor((4,), "float32x4", scope="shared")])
        _c = T.alloc_tensor(ty_args=[T.Tensor((4,), "float16", scope="shared")])
        T.evaluate(0)

    attrs = {
        "max_spirv_version": 0x10400,
        "max_shared_memory_per_block": limit,
        "supports_workgroup_memory_explicit_layout": True,
        "supports_workgroup_memory_explicit_layout_16bit_access": True,
    }
    if not passes:
        with pytest.raises(RuntimeError, match="uses 96 bytes"):
            _build(main, **attrs)
        return
    source = _build(main, **attrs)
    root_type = re.search(r"OpDecorate (%\w+) Block", source).group(1)
    assert re.search(rf"OpMemberDecorate {root_type} 2 Offset 80\b", source)


def test_workgroup_explicit_layout_vector_alignment():
    @T.function
    def main():
        T.func_attr({"calling_conv": 2, "global_symbol": "main", "tirx.noalias": True})
        _tx = T.launch_thread("threadIdx.x", 1)
        _a = T.alloc_tensor(ty_args=[T.Tensor((4,), "float16x2", scope="shared")])
        _b = T.alloc_tensor(ty_args=[T.Tensor((4,), "float16x4", scope="shared")])
        T.evaluate(0)

    source = _build(
        main,
        max_spirv_version=0x10400,
        supports_workgroup_memory_explicit_layout=True,
        supports_workgroup_memory_explicit_layout_16bit_access=True,
    )
    root_type = re.search(r"OpDecorate (%\w+) Block", source).group(1)
    assert "ArrayStride 4" in source and "ArrayStride 8" in source
    assert re.search(rf"OpMemberDecorate {root_type} 0 Offset 0\b", source)
    assert re.search(rf"OpMemberDecorate {root_type} 1 Offset 16\b", source)


def test_workgroup_explicit_layout_rejects_8bit_mixture():
    @T.function
    def main():
        T.func_attr({"calling_conv": 2, "global_symbol": "main", "tirx.noalias": True})
        _tx = T.launch_thread("threadIdx.x", 1)
        _a = T.alloc_tensor(ty_args=[T.Tensor((4,), "float16", scope="shared")])
        _b = T.alloc_tensor(ty_args=[T.Tensor((4,), "int8", scope="shared")])
        T.evaluate(0)

    with pytest.raises(ValueError, match="8-bit values in an explicit-layout Workgroup block"):
        _build(
            main,
            max_spirv_version=0x10400,
            supports_int8=True,
            supports_8bit_buffer=True,
            supports_storage_buffer_storage_class=True,
            supports_workgroup_memory_explicit_layout=True,
            supports_workgroup_memory_explicit_layout_16bit_access=True,
        )


def test_workgroup_explicit_layout_rejects_sub_byte_mixture():
    @T.function
    def main():
        T.func_attr({"calling_conv": 2, "global_symbol": "main", "tirx.noalias": True})
        _tx = T.launch_thread("threadIdx.x", 1)
        _a = T.alloc_tensor(ty_args=[T.Tensor((4,), "float16", scope="shared")])
        _b = T.alloc_tensor(ty_args=[T.Tensor((4,), "bool", scope="shared")])
        T.evaluate(0)

    with pytest.raises(ValueError, match="Boolean values in an explicit-layout Workgroup block"):
        _build(
            main,
            max_spirv_version=0x10400,
            supports_workgroup_memory_explicit_layout=True,
            supports_workgroup_memory_explicit_layout_16bit_access=True,
        )


def test_workgroup_explicit_layout_rejects_layout_overflow():
    @T.function
    def main():
        T.func_attr({"calling_conv": 2, "global_symbol": "main", "tirx.noalias": True})
        _tx = T.launch_thread("threadIdx.x", 1)
        _a = T.alloc_tensor(ty_args=[T.Tensor((4,), "float16", scope="shared")])
        _b = T.alloc_tensor(ty_args=[T.Tensor((1 << 29,), "float32x4", scope="shared")])
        T.evaluate(0)

    with pytest.raises(ValueError, match="32-bit SPIR-V layout limit"):
        _build(
            main,
            max_spirv_version=0x10400,
            supports_workgroup_memory_explicit_layout=True,
            supports_workgroup_memory_explicit_layout_16bit_access=True,
        )


@pytest.mark.parametrize("layout_available", [False, True])
def test_nv_contract(layout_available):
    source = _build(
        _multiply(out_dtype="float32"),
        supports_khr_cooperative_matrix=False,
        supports_cooperative_matrix=True,
        supports_workgroup_memory_explicit_layout=layout_available,
        supports_workgroup_memory_explicit_layout_16bit_access=layout_available,
    )
    assert "; Version: 1.0" in source
    assert "OpMemoryModel Logical GLSL450" in source
    assert "OpTypeCooperativeMatrixNV" in source
    assert "OpCooperativeMatrixMulAddNV" in source
    assert "CooperativeMatrixKHR" not in source
    assert "WorkgroupMemoryExplicitLayout" not in source
    assert source.count("OpVariable %_ptr_Workgroup") == 2
    assert re.search(r"OpControlBarrier .* %int_264\b", source)


@pytest.mark.parametrize("layout_available", [False, True])
def test_default_contract(layout_available):
    @T.function
    def main():
        T.func_attr({"calling_conv": 2, "global_symbol": "main", "tirx.noalias": True})
        T.evaluate(0)

    source = _build(
        main,
        supports_khr_cooperative_matrix=False,
        supports_workgroup_memory_explicit_layout=layout_available,
        supports_workgroup_memory_explicit_layout_16bit_access=layout_available,
    )
    assert "; Version: 1.0" in source
    assert "OpMemoryModel Logical GLSL450" in source
    assert "CooperativeMatrix" not in source


@pytest.mark.parametrize("uses_matrix", [False, True])
def test_khr_shader_metadata_tracks_usage(uses_matrix):
    @T.function
    def ordinary():
        T.func_attr({"calling_conv": 2, "global_symbol": "main", "tirx.noalias": True})
        _tx = T.launch_thread("threadIdx.x", 1)
        T.evaluate(0)

    module = _build_module(_multiply() if uses_matrix else ordinary)
    from tvm_tirx.runtime import _ffi_api

    packed = _ffi_api.ModulePackImportsToC(module, False, "")
    data = bytes(int(value, 16) for value in re.findall(r"0x([0-9a-f]{2})", packed))
    magic = struct.pack("<I", 0x07230203)
    assert data.count(magic) == 1
    offset = data.index(magic)
    # SPIRVShader serializes flag:uint32, word count:uint64, then SPIR-V words.
    flag = struct.unpack_from("<I", data, offset - 12)[0]
    assert bool(flag & (1 << 1)) == uses_matrix


@pytest.mark.parametrize(
    "attrs,message",
    [
        ({"supports_khr_cooperative_matrix": False}, "requires supports_khr"),
        ({"max_spirv_version": 0x10000}, "require max_spirv_version"),
        ({"max_spirv_version": 0x10700}, "support SPIR-V 1.3 through 1.6"),
        ({"max_spirv_version": 0x10600}, "SPIR-V 1.6 requires Vulkan 1.3"),
        ({"supports_qcom_cooperative_matrix_conversion": False}, "does not support QCOM"),
        ({"thread_warp_size": 1}, "power-of-two thread_warp_size"),
        ({"thread_warp_size": 24}, "power-of-two thread_warp_size"),
    ],
)
def test_qcom_target_errors(attrs, message):
    with pytest.raises(ValueError, match=message):
        _build(_conversion(), **{"supports_qcom_cooperative_matrix_conversion": True, **attrs})


@pytest.mark.parametrize(
    "args,message",
    [
        ({"extent": 1}, "array is too small"),
        ({"array_dtype": "float32"}, "matching FP16/FP32"),
        ({"k": 8}, "requires K=16"),
        ({"dtype": "int32"}, "8-bit integer inputs"),
        ({"dtype": "int8", "k": 16}, "K=32 for INT8"),
        ({"m": 64}, "exceed thread_warp_size"),
        ({"scope": "wmma.matrix_b", "n": 64}, "exceed thread_warp_size"),
        ({"scope": "wmma.accumulator", "n": 64}, "exceed thread_warp_size"),
    ],
)
def test_qcom_type_errors(args, message):
    with pytest.raises(ValueError, match=message):
        _build(
            _conversion(**args),
            supports_qcom_cooperative_matrix_conversion=True,
            supports_int8=True,
            supports_8bit_buffer=True,
            supports_storage_buffer_storage_class=True,
        )


def test_khr_fp16_fp32_mixed_precision():
    source = _build(_multiply(out_dtype="float32"))
    assert re.search(r"OpTypeCooperativeMatrixKHR %half .* %uint_0\b", source)
    assert re.search(r"OpTypeCooperativeMatrixKHR %half .* %uint_1\b", source)
    assert re.search(r"OpTypeCooperativeMatrixKHR %float .* %uint_2\b", source)
    assert "OpCooperativeMatrixMulAddKHR" in source
    assert "SignedComponentsKHR" not in source


def test_khr_unsupported_mixed_precision_rejected():
    with pytest.raises(ValueError, match="Unsupported KHR"):
        _build(_multiply("float32", "float16"))


@pytest.mark.parametrize(
    "dtype,b_dtype,out_dtype",
    [
        ("float16", "float32", "float32"),
        ("int8", "uint8", "int32"),
    ],
)
def test_khr_mismatched_inputs_rejected(dtype, b_dtype, out_dtype):
    with pytest.raises(ValueError, match="Unsupported KHR"):
        _build(
            _multiply(dtype, out_dtype, b_dtype=b_dtype),
            supports_int8=True,
            supports_8bit_buffer=True,
            supports_storage_buffer_storage_class=True,
        )


def test_spirv_1_6_ordinary_shader():
    @T.function
    def main():
        T.func_attr({"calling_conv": 2, "global_symbol": "main", "tirx.noalias": True})
        _tx = T.launch_thread("threadIdx.x", 8)
        T.evaluate(0)

    source = _build(
        main,
        max_spirv_version=0x10600,
        vulkan_api_version=(1 << 22) | (3 << 12),
        supports_khr_cooperative_matrix=False,
    )
    assert "; Version: 1.6" in source
    assert "OpMemoryModel Logical GLSL450" in source
    assert re.search(r"OpExecutionModeId .* LocalSizeId %uint_8 %uint_1 %uint_1", source)
    assert "CooperativeMatrix" not in source
