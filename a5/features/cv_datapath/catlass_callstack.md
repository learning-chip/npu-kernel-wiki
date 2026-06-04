# Ascend 950 Examples: `copy_matrix_cc_to_ub` and `copy_ubuf_to_cbuf`

Checked at commits:
- https://gitcode.com/cann/catlass/commit/b5aaaeceeec84b0f02b6e5d2b98446632d2f5b0a?ref=master
- https://gitcode.com/cann/asc-devkit/commit/95adb8723b8aad24bbd393b5e7d4eff2c77f8b51?ref=master

This note summarizes **Catlass `examples/*ascend950*`** kernels that ultimately call the A5 C–V direct intrinsics implemented in `asc-devkit/impl/basic_api/dav_3510/`. Build with `-DCATLASS_ARCH=3510` (and `__NPU_ARCH__ == 3510`) so these paths are selected.

**Not covered here:** `copy_cbuf_to_ubuf` (L1 → UB). No Catlass example uses it; the public `DataCopyL12UBIntf` is disabled on arch 3510.

**Also not covered:** The other 13 ascend950 examples use **L0C → GM** (`copy_matrix_cc_to_gm`) and/or **GM ↔ UB** (`copy_gm_to_ubuf_align_v2` / `copy_ubuf_to_gm_align_v2`), not the two intrinsics below.

---

## Overview

| Intrinsic | Role | Example count | Example IDs |
|-----------|------|---------------|-------------|
| `copy_matrix_cc_to_ub` | Cube L0C → Vector UB (Fixpipe) | 6 | 46, 47, 49 (QK+PV), 51, 57, 62 |
| `copy_ubuf_to_cbuf` | Vector UB → Cube L1 | 2 | 49 (softmax P→L1), 61 |

Example **49** uses **both** intrinsics (matmul tiles + FA softmax epilogue).

---

## Shared call stack: `copy_matrix_cc_to_ub`

All six matmul-style examples wire **`PackedTileCopyTlaToUB`** → **`CopyL0CToUBTla`** → **`AscendC::Fixpipe`** with `CFG_ROW_MAJOR_UB` (`config.isToUB == true`).

```
<example>.cpp  (or fai_kernel.h)
└─ Device / FA kernel
   └─ BlockMmadTla  (or BlockMmadPingpongPerGroupPerBlockTla, FA BlockMmadQK/PV, …)
      └─ copyL0CToDst(tensorC, tensorL0C [, unitFlag])
         └─ Gemm::Tile::CopyL0CToUBTla<Arch::Ascend950, …>::operator()
            catlass/include/catlass/gemm/tile/ascend950/copy_l0c_to_ub.hpp
            └─ AscendC::Fixpipe<ElementDst, ElementSrc, CFG_ROW_MAJOR_UB>(ubDst, l0cSrc, intriParams)
               └─ asc-devkit/impl/basic_api/kernel_operator_fixpipe_intf_impl.h  (__NPU_ARCH__ == 3510)
                  └─ FixpipeL0C2UBImpl(...)
                     asc-devkit/impl/basic_api/dav_3510/kernel_operator_fixpipe_impl.h
                     └─ FixpipeL0cToUB(...)
                        └─ copy_matrix_cc_to_ub(...)
```

---

## Shared call stack: `copy_ubuf_to_cbuf`

Both paths use **`CopyUb2L1Tla`**, which issues **`AscendC::DataCopy`** from UB (`VECCALC`) to L1 (`A1`).

```
<example> kernel / epilogue
└─ Epilogue::Tile::CopyUb2L1Tla<Arch::Ascend950, …>::operator()(dstL1, srcUb)
   catlass/include/catlass/epilogue/tile/copy_ub_to_l1_tla.hpp
   └─ AscendC::DataCopy(dstL1, srcUb, DataCopyParams)
      └─ asc-devkit/impl/basic_api/kernel_operator_data_copy_intf_impl.h
         DataCopy(LocalTensor dst=L1, LocalTensor src=UB, DataCopyParams)
         └─ DataCopyUB2L1Impl(...)
            asc-devkit/impl/basic_api/dav_3510/kernel_operator_data_copy_impl.h
            └─ CopyUbufToCbuf(...)
               └─ copy_ubuf_to_cbuf(...)
```

On mixed AIC/AIV kernels, `DataCopyUB2L1Impl` may use a KFC/GM relay when `__MIX_CORE_AIC_RATION__ == 1`; the Catlass entry point is still `CopyUb2L1Tla`.

---

## Per-example summary

### `copy_matrix_cc_to_ub` only

| Example | Source file | Kernel / block | Notes |
|---------|-------------|----------------|-------|
| **46** `ascend950_matmul_fixpipe_opti` | `examples/46_ascend950_matmul_fixpipe_opti/matmul_fixpipe_opti.cpp` | `KernelMatmulMixFixpipeOpti` + `BlockMmadTla` | `PackedTileCopyTlaToUB`; optional `SPLIT_M`. Epilogue then **UB→GM** via `CopyUb2GmTla` (different intrinsic). |
| **47** `ascend950_grouped_matmul_slice_m_per_token_dequant` | `examples/47_…/grouped_matmul_slice_m_per_token_dequant_tla.cpp` | Grouped matmul + per-token dequant kernel | `PackedTileCopyTlaToUB`, `CopyL0CToUBMode::SPLIT_M`. |
| **51** `ascend950_quant_matmul_per_group_per_block_tla` | `examples/51_…/quant_matmul_per_group_per_block.cpp` | `BlockMmadPingpongPerGroupPerBlockTla` | Requires `PackedTileCopyTlaToUB` + `SPLIT_M`. |
| **57** `ascend950_matmul_full_dequant` | `examples/57_…/matmul_full_dequant.cpp` | `KernelMatmulDequant` + `BlockMmadTla` | `PackedTileCopyTlaToUB` + `SPLIT_M`. |
| **62** `ascend950_broadcast_matmul_perblock_quant` | `examples/62_…/broadcast_matmul_perblock_quant_tla.cpp` | Broadcast quant matmul kernel | `PackedTileCopyTlaToUB` on tile copy alias. |

### `copy_ubuf_to_cbuf` only

| Example | Source file | Call site | Notes |
|---------|-------------|-----------|-------|
| **61** `ascend950_svd_quant_matmul` | `examples/61_…/svd_quant_matmul.cpp` → `Gemm::Kernel::SvdQuantMatmulTla` | `catlass/include/catlass/gemm/kernel/svd_quant_matmul_tla.hpp` | `CopyUb2L1A` (`CopyUb2L1Tla`): moves smoothed/quant **X from UB to L1** before `Mmad1` (`copyUb2L1A(l1ATensorTile, tensorTileSmoothX)` / `tensorTileX`). Mmad tiles use `PackedTileCopyTla` → **GM**, not L0C→UB. |

### Both intrinsics

| Example | `copy_matrix_cc_to_ub` | `copy_ubuf_to_cbuf` |
|---------|------------------------|---------------------|
| **49** `ascend950_flash_attention_infer` | `fai_kernel.h`: `TileCopyQK`, `TileCopyPV` (`PackedTileCopyTlaToUB`, `SPLIT_M`) on QK and PV matmuls | `block_epilogue_fa_softmax_ascend950.hpp`: `CopyUb2L1Tla` after online softmax — `copyUb2L1P(vf1OutL1, vf1OutUb)` (~L211–213) |

**49 entry:** `examples/49_ascend950_flash_attention_infer/fai.cpp` → `FAInferKernel` in `fai_kernel.h` → `EpilogueOnlineSoftmax` (`BlockEpilogue` + `block_epilogue_fa_softmax_ascend950.hpp`).

---

## Related APIs (same repo, not in table above)

| API | Intrinsic | Used by these examples? |
|-----|-----------|-------------------------|
| `PackedTileCopyTla` / `PackedMxTileCopyTla` | `copy_matrix_cc_to_gm` | Default for most other ascend950 examples (43, 48, 50, 53–56, 58–60, 63) |
| `CopyUb2GmTla` | `copy_ubuf_to_gm_align_v2` | e.g. **46** fixpipe epilogue, many GM store paths |
| `CopyGmToL1` / `TileCopyTla` GM→L1 | `copy_gm_to_cbuf_align_v2` | All cube matmul examples (including those in this doc) |

---

## References

- Tile L0C→UB: `catlass/include/catlass/gemm/tile/ascend950/copy_l0c_to_ub.hpp`
- Tile UB→L1: `catlass/include/catlass/epilogue/tile/copy_ub_to_l1_tla.hpp`
- FA softmax epilogue: `catlass/include/catlass/epilogue/block/block_epilogue_fa_softmax_ascend950.hpp`
- Intrinsics: `asc-devkit/impl/basic_api/dav_3510/kernel_operator_fixpipe_impl.h`, `kernel_operator_data_copy_impl.h`
- Packed tile alias: `catlass/include/catlass/gemm/tile/tile_copy.hpp` (`PackedTileCopyTlaToUB`)
