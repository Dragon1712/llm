"""Two-GPU TSQR-SVD helpers for the SVD-LLM whitening path.

The implementation keeps model weights and intermediate QR factors on CPU
between stages. Only one row block per GPU is resident during local QR, and
only the small stacked-R factorization is performed on the reducer GPU.

This module is intentionally separate from SVDLLM.py: it does not modify the
original SVD-LLM implementation or its command-line behavior.
"""

from dataclasses import dataclass
import time
from typing import Dict, Optional, Sequence, Tuple

import torch


@dataclass
class TSQRSVDResult:
    """Thin SVD result; all returned tensors live on CPU."""

    u: torch.Tensor
    s: torch.Tensor
    vh: torch.Tensor
    vh_unwhitened: Optional[torch.Tensor]
    rank: int
    matrix_shape: Tuple[int, int]
    row_block_shapes: Tuple[Tuple[int, int], Tuple[int, int]]
    orientation: str
    local_qr_seconds: float
    small_svd_seconds: float
    recovery_seconds: float
    unwhiten_seconds: float
    peak_memory_bytes: Dict[str, int]


def _normalise_device(device):
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


def split_rows_for_tsqr(
    matrix: torch.Tensor,
    output_columns: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split a 2-D matrix into two row blocks valid for reduced TSQR.

    If matrix is multiplied on the right by a transform, pass the number of
    output columns as output_columns. Each resulting block must have at least
    that many rows; otherwise two-way tall-skinny TSQR is invalid.
    """
    if matrix.ndim != 2:
        raise ValueError("matrix must be two-dimensional")
    n_out = matrix.shape[1] if output_columns is None else int(output_columns)
    if n_out <= 0:
        raise ValueError("output_columns must be positive")

    split = matrix.shape[0] // 2
    # Keep views here; tsqr_svd materializes only the two CPU row blocks.
    # This avoids an unnecessary full-matrix copy for the wide transpose path.
    blocks = (
        matrix[:split],
        matrix[split:],
    )
    if min(block.shape[0] for block in blocks) < n_out:
        raise ValueError(
            "Two-way TSQR requires each transformed row block to have at "
            "least as many rows as output columns. Got block rows "
            f"{blocks[0].shape[0]} and {blocks[1].shape[0]}, "
            f"but need >= {n_out}. Square q_proj matrices need a separate "
            "distributed-QR strategy; do not split them into two wide blocks."
        )
    return blocks


def _host_copy(tensor: torch.Tensor, pin_memory: bool) -> torch.Tensor:
    if pin_memory:
        out = torch.empty(
            tensor.shape,
            dtype=tensor.dtype,
            device="cpu",
            pin_memory=True,
        )
        out.copy_(tensor, non_blocking=True)
        return out
    return tensor.detach().to(device="cpu").contiguous()


def tsqr_svd(
    row_blocks: Sequence[torch.Tensor],
    rank: int,
    devices: Sequence[torch.device],
    right_transform: Optional[torch.Tensor] = None,
    reducer_device: Optional[torch.device] = None,
    pin_memory: bool = True,
    require_cuda: bool = True,
    reset_peak_memory: bool = True,
) -> TSQRSVDResult:
    """Compute a rank-k SVD of a tall matrix using two-way TSQR.

    row_blocks are CPU-cached row blocks. If right_transform is provided,
    each local block is transformed as block @ right_transform on its
    assigned GPU before QR. The transformed blocks must each be tall
    (rows >= transformed columns).

    Local Q factors are copied back to CPU after QR. The stacked R factors are
    QR-factorized and SVD-factorized on reducer_device. Only the retained left
    singular vectors are recovered, block by block, and returned on CPU.

    require_cuda=False permits CPU-only algebra tests; production use should
    keep the default and provide two distinct CUDA devices.
    """
    if len(row_blocks) != 2:
        raise ValueError("TSQR-SVD currently requires exactly two row blocks")
    if len(devices) != 2:
        raise ValueError("exactly two devices are required")

    devs = tuple(_normalise_device(d) for d in devices)
    if require_cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the two-GPU TSQR path")
        if any(d.type != "cuda" for d in devs):
            raise ValueError("both TSQR devices must be CUDA devices")
        if devs[0] == devs[1]:
            raise ValueError("two distinct CUDA devices are required")
        visible = torch.cuda.device_count()
        if any(d.index is None or d.index >= visible for d in devs):
            raise ValueError(
                f"Requested devices {devs} but only {visible} CUDA devices are visible"
            )
    elif any(d.type not in ("cpu", "cuda") for d in devs):
        raise ValueError("devices must be CPU or CUDA devices")

    blocks_cpu = []
    for index, block in enumerate(row_blocks):
        if block.ndim != 2:
            raise ValueError(f"row block {index} must be two-dimensional")
        if block.dtype not in (torch.float32, torch.float64):
            raise TypeError("TSQR inputs must be float32 or float64")
        blocks_cpu.append(block.detach().to("cpu").contiguous())

    input_columns = blocks_cpu[0].shape[1]
    if blocks_cpu[1].shape[1] != input_columns:
        raise ValueError("both row blocks must have the same input column count")

    transform_cpu = None
    if right_transform is None:
        output_columns = input_columns
    else:
        if right_transform.ndim != 2:
            raise ValueError("right_transform must be two-dimensional")
        if right_transform.shape[0] != input_columns:
            raise ValueError(
                "right_transform input dimension does not match row-block columns"
            )
        transform_cpu = right_transform.detach().to(
            device="cpu", dtype=blocks_cpu[0].dtype
        ).contiguous()
        output_columns = transform_cpu.shape[1]

    for index, block in enumerate(blocks_cpu):
        if block.shape[0] < output_columns:
            raise ValueError(
                f"row block {index} has {block.shape[0]} rows, but the "
                f"transformed matrix has {output_columns} columns; standard "
                "two-way TSQR requires each row block to be tall or square"
            )

    if not 1 <= int(rank) <= output_columns:
        raise ValueError(
            f"rank must be in [1, {output_columns}], got {rank}"
        )
    rank = int(rank)

    is_cuda = devs[0].type == "cuda" or devs[1].type == "cuda"
    if is_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA devices were requested but CUDA is unavailable")
    if is_cuda and (devs[0].type != "cuda" or devs[1].type != "cuda"):
        raise ValueError("mixed CPU/CUDA TSQR devices are not supported")

    peak_memory = {}
    local_q = [None, None]
    local_r = [None, None]
    local_start = time.perf_counter()

    if is_cuda:
        streams = [torch.cuda.Stream(device=d) for d in devs]
        if reset_peak_memory:
            for device in set(devs):
                torch.cuda.reset_peak_memory_stats(device)
        transform_gpu = {}
        if transform_cpu is not None:
            for device in set(devs):
                with torch.cuda.device(device):
                    transform_gpu[str(device)] = transform_cpu.to(device)
                    torch.cuda.synchronize(device)

        pending = []
        for index, (block, device, stream) in enumerate(
            zip(blocks_cpu, devs, streams)
        ):
            with torch.cuda.device(device):
                with torch.cuda.stream(stream):
                    # Pageable H2D copies are synchronous, but QR is queued on
                    # each device's own stream so the local QR kernels can
                    # overlap after their respective transfers.
                    block_gpu = block.to(device)
                    if transform_cpu is None:
                        matrix_gpu = block_gpu
                    else:
                        matrix_gpu = block_gpu @ transform_gpu[str(device)]
                    q_gpu, r_gpu = torch.linalg.qr(
                        matrix_gpu, mode="reduced"
                    )
                    q_host = _host_copy(q_gpu, pin_memory=pin_memory)
                    r_host = _host_copy(r_gpu, pin_memory=pin_memory)
                    local_q[index] = q_host
                    local_r[index] = r_host
                    pending.append((block_gpu, matrix_gpu, q_gpu, r_gpu))
        for stream in streams:
            stream.synchronize()
        del pending, transform_gpu
        del block_gpu, matrix_gpu, q_gpu, r_gpu
    else:
        for index, block in enumerate(blocks_cpu):
            matrix = block if transform_cpu is None else block @ transform_cpu
            q, r = torch.linalg.qr(matrix, mode="reduced")
            local_q[index] = q.contiguous()
            local_r[index] = r.contiguous()

    local_qr_seconds = time.perf_counter() - local_start

    # Both local R factors have shape [n, n]. The stacked matrix is only
    # [2n, n], independent of the original tall matrix row count.
    r_stack_cpu = torch.cat(local_r, dim=0).contiguous()
    reducer = _normalise_device(
        reducer_device if reducer_device is not None else devs[0]
    )
    if is_cuda:
        if reducer.type != "cuda" or reducer not in devs:
            raise ValueError("reducer_device must be one of the two CUDA devices")
        small_start = time.perf_counter()
        with torch.cuda.device(reducer):
            r_stack_gpu = r_stack_cpu.to(reducer)
            q2_gpu, r2_gpu = torch.linalg.qr(r_stack_gpu, mode="reduced")
            ur_gpu, s_gpu, vh_gpu = torch.linalg.svd(
                r2_gpu, full_matrices=False
            )
            c_blocks_cpu = []
            for index in range(2):
                q2_block = q2_gpu[
                    index * output_columns:(index + 1) * output_columns, :
                ]
                c_gpu = q2_block @ ur_gpu[:, :rank]
                c_blocks_cpu.append(_host_copy(c_gpu, pin_memory=pin_memory))
            s_cpu = _host_copy(s_gpu[:rank], pin_memory=pin_memory)
            vh_cpu = _host_copy(vh_gpu[:rank, :], pin_memory=pin_memory)
            torch.cuda.synchronize(reducer)
        small_svd_seconds = time.perf_counter() - small_start
        del r_stack_gpu, q2_gpu, r2_gpu, ur_gpu, s_gpu, vh_gpu
        del q2_block, c_gpu

        recovery_start = time.perf_counter()
        recovery_streams = [torch.cuda.Stream(device=d) for d in devs]
        u_blocks_cpu = [None, None]
        pending_recovery = []
        for index, (q_host, c_host, device, stream) in enumerate(
            zip(local_q, c_blocks_cpu, devs, recovery_streams)
        ):
            with torch.cuda.device(device):
                with torch.cuda.stream(stream):
                    q_gpu = q_host.to(device)
                    c_gpu = c_host.to(device)
                    u_gpu = q_gpu @ c_gpu
                    u_host = _host_copy(u_gpu, pin_memory=pin_memory)
                    u_blocks_cpu[index] = u_host
                    pending_recovery.append((q_gpu, c_gpu, u_gpu))
        for stream in recovery_streams:
            stream.synchronize()
        del pending_recovery
        del q_gpu, c_gpu, u_gpu
        recovery_seconds = time.perf_counter() - recovery_start
        peak_memory = {
            str(device): int(torch.cuda.max_memory_allocated(device))
            for device in set(devs)
        }
    else:
        small_start = time.perf_counter()
        q2, r2 = torch.linalg.qr(r_stack_cpu, mode="reduced")
        ur, s_all, vh_all = torch.linalg.svd(r2, full_matrices=False)
        c_blocks_cpu = [
            q2[index * output_columns:(index + 1) * output_columns, :]
            @ ur[:, :rank]
            for index in range(2)
        ]
        s_cpu = s_all[:rank].contiguous()
        vh_cpu = vh_all[:rank, :].contiguous()
        small_svd_seconds = time.perf_counter() - small_start

        recovery_start = time.perf_counter()
        u_blocks_cpu = [
            local_q[index] @ c_blocks_cpu[index]
            for index in range(2)
        ]
        recovery_seconds = time.perf_counter() - recovery_start

    u_cpu = torch.cat(u_blocks_cpu, dim=0).contiguous()
    matrix_shape = (
        blocks_cpu[0].shape[0] + blocks_cpu[1].shape[0],
        output_columns,
    )

    return TSQRSVDResult(
        u=u_cpu,
        s=s_cpu.contiguous(),
        vh=vh_cpu.contiguous(),
        vh_unwhitened=None,
        rank=rank,
        matrix_shape=matrix_shape,
        row_block_shapes=(tuple(blocks_cpu[0].shape), tuple(blocks_cpu[1].shape)),
        orientation="direct",
        local_qr_seconds=local_qr_seconds,
        small_svd_seconds=small_svd_seconds,
        recovery_seconds=recovery_seconds,
        unwhiten_seconds=0.0,
        peak_memory_bytes=peak_memory,
    )


def _inverse_fp64_then_fp32(
    scaling_cholesky: torch.Tensor,
    inverse_device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Match SVD-LLM's FP64 inverse -> FP32 cast ordering."""
    scaling64_cpu = scaling_cholesky.detach().to(
        device="cpu", dtype=torch.float64
    ).contiguous()
    inverse_device = _normalise_device(inverse_device)
    if inverse_device.type == "cuda":
        with torch.cuda.device(inverse_device):
            scaling64_device = scaling64_cpu.to(inverse_device)
            inverse64_device = torch.linalg.inv(scaling64_device)
            inverse32_cpu = inverse64_device.float().cpu().contiguous()
    else:
        inverse32_cpu = torch.linalg.inv(scaling64_cpu).float().contiguous()
    scaling32_cpu = scaling64_cpu.float().contiguous()
    return scaling32_cpu, inverse32_cpu


def svdllm_whitened_tsqr_svd(
    weight: torch.Tensor,
    scaling_cholesky: torch.Tensor,
    rank: int,
    devices: Sequence[torch.device],
    reducer_device: Optional[torch.device] = None,
    pin_memory: bool = True,
    require_cuda: bool = True,
) -> TSQRSVDResult:
    """SVD-LLM-compatible whitening + TSQR-SVD for tall or wide weights.

    The numerical path is kept explicit:
      1. cast W to FP32;
      2. invert the FP64 Cholesky/scaling matrix in FP64;
      3. cast L and L^-1 to FP32;
      4. factor W @ L (or its transpose for wide W);
      5. unwhiten the retained right factor with L^-1.

    Tall weights use row-wise TSQR on W @ L. Wide weights factor
    (W @ L)^T = L^T @ W^T, which swaps the left/right singular-vector roles.
    Square weights (including LLaMA q_proj) are rejected by the two-way TSQR
    shape guard and require a separate distributed-QR implementation.
    """
    if weight.ndim != 2 or scaling_cholesky.ndim != 2:
        raise ValueError("weight and scaling_cholesky must be matrices")
    m, n = weight.shape
    if tuple(scaling_cholesky.shape) != (n, n):
        raise ValueError(
            f"scaling_cholesky must have shape {(n, n)}, "
            f"got {tuple(scaling_cholesky.shape)}"
        )
    if scaling_cholesky.dtype != torch.float64:
        raise TypeError(
            "SVD-LLM compatibility requires the stored Cholesky matrix "
            "to remain FP64 until after inversion"
        )

    devs = tuple(_normalise_device(d) for d in devices)
    if len(devs) != 2:
        raise ValueError("exactly two devices are required")
    if m >= n and min(m // 2, m - m // 2) < n:
        raise ValueError(
            "two-way TSQR is not valid for this weight shape: each row block "
            f"must have at least {n} rows. Got weight shape {(m, n)}. "
            "Square q_proj requires a separate distributed-QR strategy."
        )
    if m < n and min(n // 2, n - n // 2) < m:
        raise ValueError(
            "transpose-aware two-way TSQR is not valid for this weight shape: "
            f"each transposed row block must have at least {m} rows. "
            f"Got weight shape {(m, n)}."
        )
    if require_cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the two-GPU TSQR path")
        if any(d.type != "cuda" for d in devs) or devs[0] == devs[1]:
            raise ValueError("two distinct CUDA devices are required")
        if any(d.index is None or d.index >= torch.cuda.device_count() for d in devs):
            raise ValueError("requested CUDA device is not visible")
    inverse_device = _normalise_device(
        reducer_device if reducer_device is not None else devs[0]
    )
    if inverse_device.type == "cuda":
        if inverse_device not in devs:
            raise ValueError("inverse/reducer device must be one of the two TSQR devices")
        for device in set(devs):
            torch.cuda.reset_peak_memory_stats(device)

    weight_cpu = weight.detach().to(
        device="cpu", dtype=torch.float32
    ).contiguous()
    scaling32_cpu, inverse32_cpu = _inverse_fp64_then_fp32(
        scaling_cholesky, inverse_device
    )

    if m >= n:
        blocks = split_rows_for_tsqr(weight_cpu, output_columns=n)
        base = tsqr_svd(
            blocks,
            rank=rank,
            devices=devs,
            right_transform=scaling32_cpu,
            reducer_device=reducer_device,
            pin_memory=pin_memory,
            require_cuda=require_cuda,
            reset_peak_memory=False,
        )
        u = base.u
        vh = base.vh
        orientation = "direct"
    else:
        # (W L)^T = L^T W^T. The row blocks are taken from L^T and
        # multiplied by W^T, producing a tall [n, m] matrix.
        left_factor = scaling32_cpu.transpose(0, 1)
        right_factor = weight_cpu.transpose(0, 1).contiguous()
        blocks = split_rows_for_tsqr(left_factor, output_columns=m)
        base = tsqr_svd(
            blocks,
            rank=rank,
            devices=devs,
            right_transform=right_factor,
            reducer_device=reducer_device,
            pin_memory=pin_memory,
            require_cuda=require_cuda,
            reset_peak_memory=False,
        )
        # If A^T = U_t S V_t^T, then A = V_t S U_t^T.
        u = base.vh.transpose(0, 1).contiguous()
        vh = base.u.transpose(0, 1).contiguous()
        orientation = "transposed"

    unwhiten_start = time.perf_counter()
    if inverse_device.type == "cuda":
        with torch.cuda.device(inverse_device):
            inverse_gpu = inverse32_cpu.to(inverse_device)
            vh_gpu = vh.to(inverse_device)
            vh_unwhitened = (vh_gpu @ inverse_gpu).cpu().contiguous()
    else:
        vh_unwhitened = (vh @ inverse32_cpu).contiguous()
    unwhiten_seconds = time.perf_counter() - unwhiten_start
    peak_memory = dict(base.peak_memory_bytes)
    if inverse_device.type == "cuda":
        torch.cuda.synchronize(inverse_device)
        peak_memory[str(inverse_device)] = max(
            peak_memory.get(str(inverse_device), 0),
            int(torch.cuda.max_memory_allocated(inverse_device)),
        )

    return TSQRSVDResult(
        u=u,
        s=base.s,
        vh=vh,
        vh_unwhitened=vh_unwhitened,
        rank=rank,
        matrix_shape=(m, n),
        row_block_shapes=base.row_block_shapes,
        orientation=orientation,
        local_qr_seconds=base.local_qr_seconds,
        small_svd_seconds=base.small_svd_seconds,
        recovery_seconds=base.recovery_seconds,
        unwhiten_seconds=unwhiten_seconds,
        peak_memory_bytes=peak_memory,
    )
