# gemm-bench

用于对比 NVIDIA Tensor Core 解锁前后 FP16 GEMM 性能的基准脚本（PyTorch + cuBLAS）。

## 双击运行（最简单）

直接双击同目录下的 `双击运行-GEMM基准.bat`：

- 自动打开命令台并运行基准；
- 自动根据 `F:\loader.log` 判断本次启动是否走过解锁引导，结果保存为 `results\locked.json` 或 `results\unlocked.json`；
- 自动判断仅供参考，实际以 N=4096 的 `fp16_fp32_accum` TFLOPS 为准；
- 运行结束后窗口会暂停，按任意键关闭；
- `run-auto.ps1` 需要和 `.bat` 放在同一目录（zip 中已包含）。

## 环境要求

- Windows + NVIDIA 显卡 + 驱动
- Python 3.10 及以上（本机使用 Python 3.14）
- CUDA 版 PyTorch（本机为 `torch 2.14.1+cu130`，CUDA 13.0）
- `nvidia-ml-py`（用于采样 SM 频率与功耗）

在本机当前的 CUDA 13 环境下的安装方式：

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu130 torch
.venv\Scripts\python.exe -m pip install nvidia-ml-py
```

如果显卡驱动对应的不是 CUDA 13，请把 `cu130` 换成对应的 PyTorch 索引（例如 `cu128`）。

## 运行

在 `gemm-bench` 目录下：

```powershell
.\run.ps1 -Label unlocked -Warmup 2 -Iters 50
```

或者直接运行：

```powershell
.venv\Scripts\python.exe -W ignore gemm_bench.py --label unlocked --warmup-seconds 2 --iters 50
```

参数说明：

- `--label`：结果标签，结果保存在 `results/<label>.json`
- `--sizes`：矩阵尺寸，默认 `4096,8192`
- `--warmup-seconds`：预热秒数，默认 2 秒
- `--iters`：计时次数，默认 50 次

## 怎么看结果

脚本会测两种配置：

- `fp16_fp32_accum`：FP16 输入、FP32 累加，这是 Tensor 解锁对应的路径
- `fp16_accum_default`：PyTorch 默认 reduced-precision 设置，仅作参考

本机 RTX 4060 Ti 8GB、驱动 621.14、N=4096 的实测参考：

| 状态 | FP16（FP32 累加） |
|---|---|
| 未解锁 | 40.38 TFLOPS |
| 已解锁 | 76.44 TFLOPS（约 1.89×） |

注意：

- 解锁是易失的，每次冷启动后都要通过 `F8 → UEFI OS → 空格/回车` 重放；跑基准前先确认本次启动已经过解锁引导。
- 该脚本只做 CUDA 计算，不会安装内核驱动，也不会生成 `ssdiag-pmxdrv-*.sys` 这类临时驱动。
- 结果受功耗墙、温度、后台程序影响；对比时请保持同样的参数和启动条件。

## 相关项目

本脚本是独立的 FP16 GEMM 基准工具，用于验证 [nv-uefi-unlocker](https://github.com/physicsdolphin/nv-uefi-unlocker) 的 Tensor Core 解锁效果，不包含该项目的源码或固件。

## License

MIT

