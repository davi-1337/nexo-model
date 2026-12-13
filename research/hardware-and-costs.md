# Compute journal · 13 December 2026

The pilot used an Apple M4 Pro, 24 GiB unified memory, macOS 26.7, arm64. The first stage used local computation. Later, the two training runs below used rented hardware. All quality and latency results for deployment used the Mac. Electricity, equipment and researcher time are unpriced. Battery readings during mixed activity cannot isolate the energy of a model.

## Offers observed

Vast CLI 1.14.0, one GPU, verified hosts, reported reliability above 0.98, rentable, 40 GB storage, sorted by total hourly rate. Rows show low offers in the returned samples. Per-gigabyte charges are additional. GPU labels and memory are as advertised by hosts. Even a highly rated machine may disappear before rental.

| GPU | Listed memory MiB | USD/h including disk | Disk USD/h | Inbound USD/GB | Outbound USD/GB | Down Mbps |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3090 | 24576 | 0.2089 | 0.0222 | 0.0013 | 0.0013 | 690 |
| RTX 4090 | 49140 | 0.4504 | 0.0104 | 0.0052 | 0.0052 | 166 |
| RTX 5090 | 32607 | 0.4815 | 0.0148 | 0.0260 | 0.0260 | 557 |
| RTX 6000 Ada | 49140 | 0.7978 | 0.0111 | 0.0391 | 0.0391 | 7294 |
| A100 SXM4 | 40960 | 0.4474 | 0.0074 | 0.0027 | 0.0027 | 924 |
| A100 PCIe | 81920 | 0.8778 | 0.0111 | 0.0026 | 0.0039 | 8797 |
| H100 SXM | 81559 | 4.1009 | 0.0369 | 0.0378 | 0.0378 | 8851 |
| H200 | 143771 | 3.7208 | 0.0366 | 0 | 0 | 804 |
| B200 | 183359 | 7.5104 | 0.0104 | 0.00012 | 0.00366 | 8401 |

The unusual advertised memory for the 4090 needs validation. Query again before comparing. Parameters came from the [public CLI](https://github.com/vast-ai/vast-cli).

```sh
uvx --from vastai==1.14.0 vastai search offers 'num_gpus=1 reliability>0.98 rentable=True verified=True gpu_ram>=22' --storage 40 --order dph_total --limit 1000
```

Repeat with gpu_ram>=70 or gpu_name set to H100_SXM, H200 and B200 separately. [Vast pricing](https://docs.vast.ai/guides/instances/pricing) includes transfer charges and disk billing even after stop. Destroy only the specific rented instance after validating recovered files. Verify its absence. Avoid persistent volumes. Reserve time for failed startup and recovery.

On-demand H100 SXM examples were [Runpod](https://www.runpod.io/pricing) at $4.39/h and [Lambda](https://lambda.ai/pricing) at $4.89/h for a single GPU. [Modal](https://modal.com/pricing) listed $0.001192/s for H100 compute, about $4.29/h before CPU and RAM. [TensorDock](https://beta.dashboard.tensordock.com/) displayed a starting price of $1.990/h in a cached listing. Its availability was unconfirmed. [Google](https://cloud.google.com/compute/gpus-pricing), [AWS](https://aws.amazon.com/ec2/spot/pricing/) and [Azure](https://azure.microsoft.com/en-us/pricing/spot/) offer variable spot pricing. No matched region and SKU quotes were established for those three. A large advertised discount alone cannot forecast cost per finished run.

## Planning sensitivity

Use a conservative example rate of $0.50/h plus a $1 reserve for transfer and recovery. The budget points $0, $5, $14, $20, $50, $100 and $250 correspond to 0, 8, 26, 38, 98, 198 and 498 hours under that assumption. These are arithmetic ceilings. If a host cannot enforce the spending window, do not leave it unattended. MLX training cannot simply be moved to CUDA.

S2 processed 3.992 audio hours in 74.11 seconds of training steps. G1 processed 15,554 target tokens in 113.34 seconds of steps, about 137 tokens/s. Both exclude validation and setup. Compute cost per run is rate times all billed hours plus transfers and persistent storage, summed over failures and successes, divided by successful runs. Divide accepted audio hours or tokens by that actual spend. The local trials had no billable hosting. Training conditions differ across devices, so their step times cannot establish a hardware speedup.

## Paid runs

We used two sequential Vast.ai A100 PCIe 80 GB instances with a 75 GB disk and PyTorch 2.8.0+cu128 in the CUDA 12.8 cuDNN 9 runtime. The first ran S3 CUDA and N1 at USD 1.09444/hour. An interrupted audio transfer required rebuilding the 256 readings on the host and comparing PCM hashes. The second ran N2 at USD 0.8875/hour. We recovered each adapter and validated its SHA-256 before destroying each instance. Both removals and an empty instance list were verified. Observed combined credit decrease after teardown settled at approximately USD 0.70381 at the last check, up from USD 0.69331 immediately after teardown. Late adjustments could change it. The amount includes provisioning, model downloads and idle time. No paid inference service or persistent cloud volume was used.

| Run | Reported elapsed s | Updates | Checkpoint used |
|---|---:|---:|---:|
| [S3 CUDA](results/cohere-training.json) | 18.08 | 64 | 64 |
| [N1](results/nanbeige-training.json) | 33.82 | 63 | 63 |
| [N2](results/nanbeige-n2-training.json) | 83.59 | 375 | 321 |

Timers start at different stages of model loading. The recorded seconds cover only a small part of billed time. We used public, license-screened inputs and exported parameter updates without optimizer state or training samples. Reproducing any paid run requires separate budget approval by whoever operates the host.
