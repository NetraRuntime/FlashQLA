# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]
#
# SM80 (Ampere) port of hopper/fused_fwd.py.
#
# The Hopper kernel is a 512-thread warp-specialized pipeline (3 consumer
# roles + 4 producer warps, setmaxnreg register repartitioning, named-barrier
# double buffering). None of that machinery exists or pays on SM80, but the
# winning idea does: ONE kernel walks a sequence's chunks with the recurrent
# state resident in registers (h_fragment [DK, block_DV] fp32), instead of
# the FLA-Triton multi-kernel plan that round-trips w/u/h/v_new through HBM
# per chunk. This version runs the identical per-chunk math on a single
# 256-thread group, in the same operation order as Hopper (numerics parity),
# with TileLang's implicit syncs. CP (intra-card context parallelism) is not
# ported: the sglang glue keeps auto_cp off by default.
import torch
import tilelang
import tilelang.language as T

from flash_qla.utils import prepare_chunk_offsets


MULTI_PROCESSOR_COUNT = torch.cuda.get_device_properties().multi_processor_count
TARGET_NUM_CTAS = int(MULTI_PROCESSOR_COUNT * 0.7)


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    },
)
def tilelang_fused_chunk_gdr_fwd_sm80(
    H,
    Hg,
    DK,
    DV,
    chunk_size,
    scale,
    accum_dtype,
    qkva_dtype,
    g_dtype,
    b_dtype,
    h0_dtype,
    ht_dtype,
    h_dtype,
    o_dtype,
    seqlen_dtype,
    use_initial_state,
    store_final_state,
    store_h,
    store_o,
    is_varlen,
    block_DV=64,
    threads=256,
    num_stages=2,
):
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    block_S = chunk_size

    if is_varlen:
        q_shape = (1, num_tokens, Hg, DK)
        k_shape = (1, num_tokens, Hg, DK)
        v_shape = (1, num_tokens, H, DV)
        o_shape = (1, num_tokens, H, DV)
        a_shape = (1, num_tokens, H, chunk_size)
        g_shape = (1, num_tokens, H)
        b_shape = (1, num_tokens, H)
        h_shape = (1, num_chunks, H, DK, DV)
    else:
        q_shape = (batch_size, num_tokens, Hg, DK)
        k_shape = (batch_size, num_tokens, Hg, DK)
        v_shape = (batch_size, num_tokens, H, DV)
        o_shape = (batch_size, num_tokens, H, DV)
        a_shape = (batch_size, num_tokens, H, chunk_size)
        g_shape = (batch_size, num_tokens, H)
        b_shape = (batch_size, num_tokens, H)
        h_shape = (batch_size, num_chunks, H, DK, DV)
    h0_shape = (batch_size, H, DK, DV)
    ht_shape = (batch_size, H, DK, DV)

    @T.prim_func
    def tilelang_fused_chunk_gdr_fwd_kernel(
        q: T.Tensor(q_shape, dtype=qkva_dtype),
        k: T.Tensor(k_shape, dtype=qkva_dtype),
        v: T.Tensor(v_shape, dtype=qkva_dtype),
        a: T.Tensor(a_shape, dtype=qkva_dtype),
        g: T.Tensor(g_shape, dtype=g_dtype),
        b: T.Tensor(b_shape, dtype=b_dtype),
        h0: T.Tensor(h0_shape, dtype=h0_dtype),
        cu_seqlens: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        chunk_offsets: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        o: T.Tensor(o_shape, dtype=o_dtype),
        h: T.Tensor(h_shape, dtype=h_dtype),
        ht: T.Tensor(ht_shape, dtype=ht_dtype),
    ):
        with T.Kernel(
            T.ceildiv(DV, block_DV) * batch_size * H, threads=threads
        ) as (bbhv,):
            bbh, bv = bbhv // T.ceildiv(DV, block_DV), bbhv % T.ceildiv(DV, block_DV)
            bb, bh = bbh // H, bbh % H
            bhg = bh // (H // Hg)

            batch_idx = T.alloc_var("int32")
            seq_start_idx = T.alloc_var("int32")
            seq_end_idx = T.alloc_var("int32")
            chunk_start_idx = T.alloc_var("int32")

            batch_idx = 0 if is_varlen else bb
            seq_start_idx = cu_seqlens[bb] if is_varlen else 0
            seq_end_idx = cu_seqlens[bb + 1] if is_varlen else num_tokens
            chunk_start_idx = chunk_offsets[bb] if is_varlen else 0

            num_iters = T.alloc_var("int32")
            num_iters = T.ceildiv(seq_end_idx - seq_start_idx, block_S)

            q_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            k_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            v_shared = T.alloc_shared((block_S, block_DV), dtype=qkva_dtype)
            a_shared = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            g_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")
            b_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")
            g_exp_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")
            g_rev_exp_shared = T.alloc_shared(
                (block_S), dtype=accum_dtype, scope="shared"
            )

            # Ag gets its own buffer (the Hopper kernel overwrites a_shared in
            # place, but the pipeline planner cannot double-buffer a region
            # written by both the async-load stage and a compute stage).
            ag_shared = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            h_shared = T.alloc_shared((DK, block_DV), dtype=qkva_dtype)
            w_shared = T.alloc_shared((block_S, block_DV), dtype=qkva_dtype)
            # vd_shared doubles as the V' buffer: the O gemm consumes Vd
            # before V' overwrites it (write-after-read, implicit sync).
            vd_shared = T.alloc_shared((block_S, block_DV), dtype=qkva_dtype)
            p_shared = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            # o must stage through shared before the global write: a direct
            # fragment->global copy scatters each thread's mma-layout elements
            # into uncoalesced stores (measured 9x off bandwidth, 0.31 ms for
            # a 64 MB store at 1x8192 — kernel_profile 2026-07-26).
            o_shared = T.alloc_shared((block_S, block_DV), dtype=o_dtype)

            h_fragment = T.alloc_fragment((DK, block_DV), dtype=accum_dtype)
            o_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            v_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            u_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            p_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            a_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            g_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            g_last_local = T.alloc_local((1), dtype=accum_dtype)

            T.use_swizzle(10)

            # Initialize S
            if use_initial_state:
                T.copy(
                    h0[bb, bh, 0:DK, bv * block_DV : (bv + 1) * block_DV],
                    h_fragment,
                )
            else:
                T.clear(h_fragment)

            # Software pipelining: iteration i+1's global->shared copies are
            # independent of the h_fragment recurrence, so TileLang can
            # double-buffer them as cp.async while iteration i computes —
            # the SM80 stand-in for Hopper's producer warps.
            for i_s in T.Pipelined(num_iters, num_stages=num_stages):
                left = seq_start_idx + i_s * block_S
                right = left + block_S

                # ---- loads (implicit WAR sync vs previous iteration)
                T.copy(q[batch_idx, left:right, bhg, 0:DK], q_shared)
                T.copy(k[batch_idx, left:right, bhg, 0:DK], k_shared)
                T.copy(
                    v[batch_idx, left:right, bh, bv * block_DV : (bv + 1) * block_DV],
                    v_shared,
                )
                T.copy(a[batch_idx, left:right, bh, 0:block_S], a_shared)
                if right <= seq_end_idx:
                    for j_s in T.Parallel(block_S):
                        g_shared[j_s] = g[batch_idx, left + j_s, bh]
                    for j_s in T.Parallel(block_S):
                        b_shared[j_s] = b[batch_idx, left + j_s, bh]
                else:
                    for j_s in T.Parallel(block_S):
                        if left + j_s < seq_end_idx:
                            g_shared[j_s] = g[batch_idx, left + j_s, bh]
                        else:
                            g_shared[j_s] = g[batch_idx, seq_end_idx - 1, bh]
                    for j_s in T.Parallel(block_S):
                        if left + j_s < seq_end_idx:
                            b_shared[j_s] = b[batch_idx, left + j_s, bh]
                        else:
                            b_shared[j_s] = 0

                # ---- gate precompute (matches hopper V-consumer stage 0)
                for j_s in T.Parallel(block_S):
                    g_exp_shared[j_s] = T.exp2(g_shared[j_s] * 1.442695)
                for j_s in T.Parallel(block_S):
                    g_rev_exp_shared[j_s] = T.if_then_else(
                        left + j_s < seq_end_idx,
                        T.exp2((g_shared[block_S - 1] - g_shared[j_s]) * 1.442695),
                        0.0,
                    )

                # ---- expose current state to the gemms (fp16, like hopper)
                T.copy(h_fragment, h_shared)
                if store_h:
                    T.copy(
                        h_shared,
                        h[
                            batch_idx,
                            chunk_start_idx + i_s,
                            bh,
                            0:DK,
                            bv * block_DV : (bv + 1) * block_DV,
                        ],
                    )

                # ---- P = Q K^T ; G decay ; Ag = G * A * b
                T.gemm_v1(
                    q_shared, k_shared, p_fragment, transpose_B=True, clear_accum=True
                )
                for j_s, j_t in T.Parallel(block_S, block_S):
                    g_fragment[j_s, j_t] = g_shared[j_s] - g_shared[j_t]
                for j_s, j_t in T.Parallel(block_S, block_S):
                    if j_s >= j_t:
                        g_fragment[j_s, j_t] = T.exp2(g_fragment[j_s, j_t] * 1.442695)
                    else:
                        g_fragment[j_s, j_t] = 0
                for j_s, j_t in T.Parallel(block_S, block_S):
                    a_fragment[j_s, j_t] = a_shared[j_s, j_t]
                for j_s, j_t in T.Parallel(block_S, block_S):
                    a_fragment[j_s, j_t] *= g_fragment[j_s, j_t]
                for j_s, j_t in T.Parallel(block_S, block_S):
                    a_fragment[j_s, j_t] *= b_shared[j_t]
                for j_s, j_t in T.Parallel(block_S, block_S):
                    ag_shared[j_s, j_t] = a_fragment[j_s, j_t]

                # ---- U = K @ S ; W = V - g * U
                T.gemm_v1(k_shared, h_shared, u_fragment, clear_accum=True)
                for j_s, j_v in T.Parallel(block_S, block_DV):
                    u_fragment[j_s, j_v] *= -g_exp_shared[j_s]
                for j_s, j_v in T.Parallel(block_S, block_DV):
                    u_fragment[j_s, j_v] += v_shared[j_s, j_v]
                T.copy(u_fragment, w_shared)

                # ---- Vd = Ag @ W
                T.gemm_v1(ag_shared, w_shared, v_fragment, clear_accum=True)
                T.copy(v_fragment, vd_shared)

                # ---- O = s*g*(Q @ S) + (s*G*P) @ Vd
                T.gemm_v1(q_shared, h_shared, o_fragment, clear_accum=True)
                for j_s, j_t in T.Parallel(block_S, block_S):
                    p_fragment[j_s, j_t] *= scale * g_fragment[j_s, j_t]
                T.copy(p_fragment, p_shared)
                for j_s, j_k in T.Parallel(block_S, block_DV):
                    o_fragment[j_s, j_k] *= scale * g_exp_shared[j_s]
                T.gemm_v1(p_shared, vd_shared, o_fragment, clear_accum=False)

                if store_o:
                    T.copy(o_fragment, o_shared)
                    if right <= seq_end_idx:
                        T.copy(
                            o_shared,
                            o[
                                batch_idx,
                                left:right,
                                bh,
                                bv * block_DV : (bv + 1) * block_DV,
                            ],
                        )
                    else:
                        for j_s, j_v in T.Parallel(block_S, block_DV):
                            if left + j_s < seq_end_idx:
                                o[batch_idx, left + j_s, bh, bv * block_DV + j_v] = (
                                    o_shared[j_s, j_v]
                                )

                # ---- V' = g_last/g * Vd ; S = g_last * S + K^T @ V'
                for j_s, j_v in T.Parallel(block_S, block_DV):
                    v_fragment[j_s, j_v] *= g_rev_exp_shared[j_s]
                T.copy(v_fragment, vd_shared)
                g_last_local[0] = g_exp_shared[block_S - 1]
                for j_k, j_v in T.Parallel(DK, block_DV):
                    h_fragment[j_k, j_v] *= g_last_local[0]
                T.gemm_v1(
                    k_shared,
                    vd_shared,
                    h_fragment,
                    transpose_A=True,
                    clear_accum=False,
                )

            # Store final S
            if store_final_state:
                T.copy(
                    h_fragment,
                    ht[bb, bh, 0:DK, bv * block_DV : (bv + 1) * block_DV],
                )

    return tilelang_fused_chunk_gdr_fwd_kernel


def fused_gdr_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = True,
    output_h: bool = False,
    output_o: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    cp_seq_map: torch.LongTensor | None = None,
    raw_cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
):
    assert cp_seq_map is None and raw_cu_seqlens is None, (
        "intra-card CP is not ported to SM80 (keep auto_cp off)"
    )
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H, V = v.shape
    scale = scale or K ** (-0.5)
    assert K == V == 128
    assert chunk_size == 64

    if cu_seqlens is None:
        real_batch_size = batch_size
        num_chunks = tilelang.cdiv(num_tokens, chunk_size) if output_h else 0
        cu_seqlens = torch.empty((batch_size + 1), dtype=torch.int32, device=k.device)
        chunk_offsets = torch.empty(
            (batch_size + 1), dtype=torch.int32, device=k.device
        )
        seqlen_dtype = torch.int32
        is_varlen = False
    else:
        real_batch_size = len(cu_seqlens) - 1
        chunk_offsets, num_chunks = prepare_chunk_offsets(cu_seqlens, chunk_size)
        chunk_offsets = chunk_offsets.to(cu_seqlens.dtype)
        num_chunks = num_chunks if output_h else 0
        seqlen_dtype = cu_seqlens.dtype
        is_varlen = True

    use_initial_state = initial_state is not None
    if initial_state is None:
        initial_state = torch.empty(
            (real_batch_size, H, K, V), dtype=torch.float32, device=k.device
        )
    h = torch.empty((batch_size, num_chunks, H, K, V), dtype=k.dtype, device=k.device)
    final_state = torch.empty(
        (real_batch_size, H, K, V), dtype=torch.float32, device=k.device
    )
    o = torch.empty_like(v)

    # block_DV=64 measured fastest at EVERY probed geometry on A100
    # (flashqla_sm80_probe_a100.py sweep 2026-07-26): bdv32 quadruples q/k
    # load duplication and thins the gemms, losing even on short grids where
    # it buys CTAs; bdv128 blows the 255-reg budget. Env overrides kept for
    # sweeps: NETRA_FQLA_SM80_BLOCK_DV / _THREADS / _STAGES.
    import os as _os

    block_DV = int(_os.environ.get("NETRA_FQLA_SM80_BLOCK_DV", "64"))
    threads = int(_os.environ.get("NETRA_FQLA_SM80_THREADS", "256"))
    num_stages = int(_os.environ.get("NETRA_FQLA_SM80_STAGES", "2"))

    kernel = tilelang_fused_chunk_gdr_fwd_sm80(
        H,
        Hg,
        K,
        V,
        chunk_size,
        scale,
        qkva_dtype=q.dtype,
        g_dtype=g.dtype,
        b_dtype=b.dtype,
        h0_dtype=initial_state.dtype,
        ht_dtype=final_state.dtype,
        h_dtype=h.dtype,
        o_dtype=o.dtype,
        seqlen_dtype=seqlen_dtype,
        accum_dtype="float32",
        use_initial_state=use_initial_state,
        store_final_state=output_final_state,
        store_h=output_h,
        store_o=output_o,
        is_varlen=is_varlen,
        block_DV=block_DV,
        threads=threads,
        num_stages=num_stages,
    )
    kernel(
        q,
        k,
        v,
        a,
        g,
        b,
        initial_state,
        cu_seqlens,
        chunk_offsets,
        o,
        h,
        final_state,
    )

    if not output_final_state:
        final_state = None
    if not output_h:
        h = None
    if not output_o:
        o = None

    return o, h, final_state
