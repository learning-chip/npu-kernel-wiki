# ops-transformer (attention + mhc): `copy_matrix_cc_to_ub` and `copy_ubuf_to_cbuf`

Checked at commits:
- https://gitcode.com/teamoon/ops-transformer/commit/e92f5d7b2c582aecf60e12b690ecac92150e6e52?ref=master
- https://gitcode.com/cann/asc-devkit/commit/95adb8723b8aad24bbd393b5e7d4eff2c77f8b51?ref=master

This note summarizes **ops-transformer** kernels under `attention/` and `mhc/` that, on **Ascend 950** (`ascend950` product / `arch35` kernel trees, `__NPU_ARCH__ == 3510`), ultimately reach the A5 C–V direct intrinsics in `asc-devkit/impl/basic_api/dav_3510/`.

**Not every op or tiling uses both intrinsics.** Many ascend950 builds are vector-only, use **L0C → GM** Fixpipe instead of L0C → UB, or never cross the CV UB↔L1 path.

**Not covered here:** `copy_cbuf_to_ubuf` (L1 → UB). No attention/mhc ascend950 path in this survey calls it for the FA-style CV handoff.

**Also not covered:** Older arch (`arch22`, `arch20`, `arch38`, …) and non-950 targets — those use different dav implementations or legacy `ub_to_l1` helpers.

---

## Overview

| Intrinsic | Role | ops-transformer usage (ascend950) |
|-----------|------|-----------------------------------|
| `copy_matrix_cc_to_ub` | Cube L0C → Vector UB (Fixpipe, `config.isToUB == true`) | Mixed AIC/AIV FA-family ops, sparse/indexer cube blocks, BSA matmul tiles, `mhc_pre_sinkhorn` cube |
| `copy_ubuf_to_cbuf` | Vector UB → Cube L1 | FA-family vector epilogues (`P` / `dS` / KV dequant → L1 for BMM2/BMM3), FAG grads; **not** used in other mhc ops |

| Category | `copy_matrix_cc_to_ub` | `copy_ubuf_to_cbuf` | Both |
|----------|------------------------|---------------------|------|
| **attention/** (ascend950) | See § L0C→UB only + § Both | See § UB→L1 only + § Both | FA infer/train family, FAG, sparse FA, kv-quant / mixed-quant SFA, `flash_attn` |
| **mhc/** (ascend950) | `mhc_pre_sinkhorn` only | — | — |

---

## Shared call stack: `copy_matrix_cc_to_ub`

Typical ops-transformer entry: cube block after `Mmad` → `Fixpipe<…, PFA_CFG_ROW_MAJOR_UB>` (or `QLI_CFG_ROW_MAJOR_UB`, `CFG_ROW_MAJOR_UB`, `FixpipeMmCopyOutToUB`) with `FixpipeParamsC310<ROW_MAJOR>`.

```
<op>.cpp / *_apt.cpp
└─ arch35 kernel (e.g. FlashAttentionScoreKernel*, SFAKernel*, LIKernel, BsaKernel, MhcPreSinkhorn*Core)
   └─ Cube block / service (IterateBmm1, CopyOut, ComputeMm*, MmadBase::CopyOut, BsaBlockMmad, …)
      └─ Fixpipe<T, U, {CO2Layout::ROW_MAJOR, true}>(ubDst, l0cSrc, fixpipeParams)
         │  e.g. PFA_CFG_ROW_MAJOR_UB in attention/common/op_kernel/FixpipeOut.h
         └─ asc-devkit/impl/basic_api/kernel_operator_fixpipe_intf_impl.h  (__NPU_ARCH__ == 3510)
            └─ FixpipeL0C2UBImpl(...)
               asc-devkit/impl/basic_api/dav_3510/kernel_operator_fixpipe_impl.h
               └─ FixpipeL0cToUB(...)
                  └─ copy_matrix_cc_to_ub(...)
```

**BSA variant** (`block_sparse_attention`): `NpuArch::Gemm::Tile::CopyL0CToUBTla<AtlasA5, …>` in `copy_l0c_to_ub_a5.hpp` → same `AscendC::Fixpipe<…, CFG_ROW_MAJOR_UB>` chain.

---

## Shared call stack: `copy_ubuf_to_cbuf`

Typical entry: AIV vector block after softmax / cast → `DataCopy(l1Tensor, ubTensor, DataCopyParams)` (dst on **A1/L1**, src on **VECCALC/UB**), or wrapper `CopyUB2L1` / `CopyOutKvUb2L1`.

```
<op> vector block (ProcessVec*, FAGBlockVec, QSFAVectorService, …)
└─ CopyUB2L1 / CopyOutKvUb2L1 / DataCopy(mm2AL1Tensor, stage1CastTensor, …)
   └─ AscendC::DataCopy(dst=L1, src=UB, DataCopyParams)
      asc-devkit/impl/basic_api/kernel_operator_data_copy_intf_impl.h
      (srcHWPos==UB && dstHWPos==L1)
      └─ DataCopyUB2L1Impl(...)
         asc-devkit/impl/basic_api/dav_3510/kernel_operator_data_copy_impl.h
         └─ CopyUbufToCbuf(...)   [direct when KFC_C310_SSBUF==1 or __MIX_CORE_AIC_RATION__!=1]
            └─ copy_ubuf_to_cbuf(...)
```

On mixed AIC/AIV kernels with `__MIX_CORE_AIC_RATION__ == 1`, `DataCopyUB2L1Impl` may relay via KFC/GM; the **ops-transformer entry point is still** `DataCopy` / `CopyUB2L1` from UB-local tensors to L1 buffers.

---

## attention/: both intrinsics (FA-style CV pipeline)

These implement **QK (L0C→UB) + online softmax in UB + P/dS (UB→L1) + PV** (or equivalent) on ascend950.

| Op | Kernel entry (ascend950) | L0C→UB (cube) | UB→L1 (vector) |
|----|--------------------------|---------------|----------------|
| **flash_attention_score** | `op_kernel/arch35/*` → `common/.../flash_attention_score_kernel_*.h` | `flash_attention_score_block_cube*.h`, `flash_attention_noquant_block_cube.h`, `flash_attention_block_cube_noquant_mla.h` — `Fixpipe<…, PFA_CFG_ROW_MAJOR_UB>` | `flash_attention_score_block_vec_base*.h` — `DataCopy(mm2AL1Tensor, stage1CastTensor, …)` |
| **prompt_flash_attention** | `prompt_flash_attention_apt.cpp` → `arch35/prompt_flash_attention_entry_regbase.h` → common infer kernels above | same common cube headers | same common vec headers |
| **incre_flash_attention** | `incre_flash_attention_apt.cpp` → `arch35/incre_flash_attention_entry_regbase.h` (+ PFA arch35 includes) | same | same |
| **fused_infer_attention_score** | `fused_infer_attention_score_apt.cpp` → incre/prompt arch35 entry | same | same |
| **flash_attn** | `flash_attn.cpp` → `arch35/flash_attn_*` | `flash_attn_block_cube_noquant_gqa.h` | `flash_attn_block_vec_noquant_gqa.h` — `DataCopy(mm2AL1Tensor, …)` |
| **flash_attention_score_grad** | `flash_attention_score_grad_apt.cpp` → `arch35/flash_attention_score_grad_entry_regbase.h` | `flash_attention_score_grad_block_cube.h`, `_block_cube_quant.h` | `flash_attention_score_grad_block_vec.h`, `_block_vec_quant.h` — `CopyUB2L1` (P, dS) |
| **sparse_flash_attention** | `sparse_flash_attention.cpp` → `arch35/sparse_flash_attention_kernel_mla.h` | `sparse_flash_attention_service_cube_mla.h` | `sparse_flash_attention_service_vector_mla.h` — `DataCopy(mm2AL1Tensor, …)` (KV out uses **UB→GM**, not L1) |
| **sparse_flash_attention_grad** | `sparse_flash_attention_grad.cpp` → arch35 FAG kernel | `sparse_flash_attention_grad_block_cube.h` | `sparse_flash_attention_grad_block_vec.h` — `CopyUB2L1` |
| **kv_quant_sparse_flash_attention** | `kv_quant_sparse_flash_attention.cpp` → arch35 MLA kernel | `kv_quant_sparse_flash_attention_service_cube_mla.h` | `kv_quant_sparse_flash_attention_service_vector_mla.h` — `CopyOutKvUb2L1` + shared FA vec patterns |
| **mixed_quant_sparse_flash_mla** | `mixed_quant_sparse_flash_mla.cpp` → arch35 SCFA kernel | `mixed_quant_sparse_flash_mla_scfa_block_cube.h` | `mixed_quant_sparse_flash_mla_scfa_block_vector.h` — `CopyOutKvUb2L1` |
| **sparse_lightning_indexer_grad_kl_loss** | `sparse_lightning_indexer_grad_kl_loss.cpp` → arch35 | `sparse_lightning_indexer_grad_kl_loss_cube_block.h` | `sparse_lightning_indexer_grad_kl_loss_vector_block.h` — `DataCopy(mm1AL1Tensor, …)`, `mm3AL1Tensor` |

**Representative infer stack (flash_attention_score on ascend950):**

```
flash_attention_score.cpp / _apt.cpp
└─ arch35 FlashAttentionScoreKernel* (common/.../flash_attention_score_kernel_infer.h, etc.)
   ├─ Cube: FABlockCube* / flash_attention_score_block_cube*.h
   │     Mmad (QK/PV) → Fixpipe<…, PFA_CFG_ROW_MAJOR_UB>(ub, l0c, …)  → copy_matrix_cc_to_ub
   └─ Vec:  FABlockVec* / flash_attention_score_block_vec_base*.h
         ProcessVec1 → DataCopy(mm2AL1Tensor, stage1CastTensor, …)     → copy_ubuf_to_cbuf
```

---

## attention/: `copy_matrix_cc_to_ub` only (no `copy_ubuf_to_cbuf` on ascend950)

| Op | Notes |
|----|-------|
| **lightning_indexer** | `lightning_indexer.cpp` (`__CCE_AICORE__==310`) → `arch35/lightning_indexer_service_cube.h` — `Fixpipe<…, QLI_CFG_ROW_MAJOR_UB>` for QK→UB; top-k vector path, no FA `mm2AL1` UB→L1 |
| **quant_lightning_indexer** | Same pattern in `quant_lightning_indexer_service_cube.h` |
| **lightning_indexer_v2** | `lightning_indexer_v2_service_cube.h` — `LI_CFG_ROW_MAJOR_UB` |
| **block_sparse_attention** | `block_sparse_attention_kernel_interface.cpp` → arch35 kernels → `attn_infra/gemm/tile_common/copy_l0c_to_ub_a5.hpp` (`CopyL0CToUBTla` → `Fixpipe CFG_ROW_MAJOR_UB`); epilogue uses **UB→GM** (`copy_ub_to_gm_tla.hpp`), not UB→L1 |

---

## attention/: `copy_ubuf_to_cbuf` only

No ascend950 attention op uses **only** UB→L1 without an L0C→UB Fixpipe in the same kernel binary. UB→L1 always pairs with a cube matmul that produced scores in UB (or shares the FA template).

---

## attention/: ascend950 kernels that do **not** use these intrinsics (survey)

Examples (vector-only, GM Fixpipe, or no arch35 tree):

- **mhc-adjacent attention ops:** `recurrent_gated_delta_rule` (arch35 vector kernel, no Fixpipe UB), `ring_attention_update`, `scatter_pa_*`, `gather_pa_kv_cache`, `masked_causal_conv1d*`, `fused_causal_conv1d*`, `inplace_fused_causal_conv1d`, `attention_update`
- **No arch35 / no `PFA_CFG_ROW_MAJOR_UB`:** `sparse_flash_mla` (ascend950 config but no arch35 Fixpipe-to-UB), `fused_floyd_attention*`, `rain_fusion_attention` (L0C→GM `CFG_ROW_MAJOR`), `swin_attention_score_quant`, most **NSA** ops, **mla_prolog***, **chunk_gated_delta_rule**, **dense_lightning_indexer***, metadata/aicpu-only ops
- **Legacy arch only on 950 build:** ops without `__CCE_AICORE__==310` / arch35 includes in their entry `.cpp`

Re-check when adding a new op: grep `arch35` + `PFA_CFG_ROW_MAJOR_UB` / `CopyUB2L1` / `DataCopy(mm2AL1`.

---

## mhc/: call stacks

| Op | ascend950 | `copy_matrix_cc_to_ub` | `copy_ubuf_to_cbuf` |
|----|-----------|------------------------|---------------------|
| **mhc_pre_sinkhorn** | `mhc_pre_sinkhorn_apt.cpp` → `arch35/mhc_pre_sinkhorn_*_core_arch35.h` | `mhc_pre_sinkhorn_cube_compute_arch35.h` — `MmadBase::CopyOut` → `Fixpipe<float,float,CFG_ROW_MAJOR_UB>` | No — vector/cube use GM `DataCopy` / `DataCopyPad`, MicroAPI moves |
| **mhc_pre_sinkhorn_backward** | arch35 cores | Non-arch35 `mhc_pre_sinkhorn_cube_compute.h` uses L0C→**GM** `DataCopy` on older path; ascend950 uses same arch35 cube as forward | No |
| **mhc_sinkhorn**, **mhc_sinkhorn_backward**, **mhc_pre**, **mhc_pre_backward**, **mhc_post**, **mhc_post_backward** | `*_apt.cpp` includes arch35 SIMD/vector kernels only | No cube L0C→UB Fixpipe | No |

**mhc_pre_sinkhorn stack (L0C→UB only):**

```
mhc_pre_sinkhorn_apt.cpp
└─ MhcPreSinkhorn*Core (arch35/mhc_pre_sinkhorn_m_*_core_arch35.h)
   └─ MhcPreSinkhornCubeCompute::MmadBase → CopyOut(ub)
      mhc_pre_sinkhorn_cube_compute_arch35.h
      └─ AscendC::Fixpipe<float,float,AscendC::Impl::CFG_ROW_MAJOR_UB>(dstLocal, cL0, fixpipeParams)
         └─ … → copy_matrix_cc_to_ub
```

---

## Related APIs (same repos, different intrinsics)

| API / pattern | Intrinsic | Typical ops-transformer use |
|---------------|-----------|----------------------------|
| `Fixpipe<…, PFA_CFG_ROW_MAJOR_GM>` / `FixpipeMmCopyOutToGm` | `copy_matrix_cc_to_gm` | arch22 cubes, `mhc_pre_sinkhorn` non-UB `CopyOut(GM)`, rain_fusion BSA-style GM stores |
| `DataCopy` / `DataCopyPad` GM↔UB | `copy_gm_to_ubuf_*` / `copy_ubuf_to_gm_*` | Most mhc SIMD, indexer loads, cache ops |
| Legacy `ub_to_l1<ArchType::ASCEND_V200, …>` | Non-3510 path | `prompt_flash_attention` arch22, `incre_flash_attention` arch20 — **not** dav_3510 |

---

## References

- Shared FA helpers: `ops-transformer/attention/common/op_kernel/FixpipeOut.h`
- Arch35 cubes: `ops-transformer/attention/common/op_kernel/arch35/flash_attention_score_block_cube*.h`, `fia_block_cube_*.h`
- Arch35 vectors: `ops-transformer/attention/common/op_kernel/arch35/flash_attention_score_block_vec_base*.h`
- FAG UB→L1: `ops-transformer/attention/flash_attention_score_grad/op_kernel/arch35/flash_attention_score_grad_block_vec.h`
- BSA L0C→UB: `ops-transformer/attention/block_sparse_attention/op_kernel/attn_infra/gemm/tile_common/copy_l0c_to_ub_a5.hpp`
- mhc cube: `ops-transformer/mhc/mhc_pre_sinkhorn/op_kernel/arch35/mhc_pre_sinkhorn_cube_compute_arch35.h`
- Intrinsics: `asc-devkit/impl/basic_api/dav_3510/kernel_operator_fixpipe_impl.h`, `kernel_operator_data_copy_impl.h`
- AscendC dispatch: `asc-devkit/impl/basic_api/kernel_operator_fixpipe_intf_impl.h`, `kernel_operator_data_copy_intf_impl.h`
- Catlass analogue: `npu-kernel-wiki/a5/features/cv_datapath/catlass_callstack.md`
