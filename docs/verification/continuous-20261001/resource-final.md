# Resource probe

Status: complete
Scope: flat stage 1 (internal level 0); finite --smoke-updates runs that end as interrupt_<N>.pt, never a boundary or a recovery source.

| envs | clean | comparable | updates | transitions/s (median) | NVIDIA total peak MiB | delta MiB | Torch reserved MiB | unattributed MiB | GPU temp peak C | RAM WS peak MiB | GUI not responding | longest stall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8192 | True | True | 10/10 | 39852 | 3029 of 8188 | 3029 | 680 | 2349 | 70 | 3661 | 0 | 0 |
| 12288 | True | True | 10/10 | 43073 | 4437 of 8188 | 4437 | 1000 | 3437 | 69 | 4224 | 0 | 0 |

Recommendation (advisory): envs=8192 change_profile=False
- baseline 8192: 39852 transitions/s median
- 12288 rejected: GUI window never found (responsiveness not measured)

Claim limit: A capacity ceiling for flat batches only. Rough stages build global collision geometry and memory that this probe does not exercise, so no rough throughput, VRAM or all-nine-stage maximum is claimed (UNVERIFIED); stage >= 2 probes need that stage unlocked. Two env counts do not show an optimum.
VRAM: nvidia_total_* is the whole GPU (all processes, display included) from nvidia-smi. torch_reserved_peak_mib is the Torch allocator only. The rest (Warp buffers, CUDA context, GL interop) is not instrumented in the workflow: unattributed_delta_mib is that remainder, not a Warp measurement.