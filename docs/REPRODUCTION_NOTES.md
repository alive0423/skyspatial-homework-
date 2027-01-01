# 复现与工程踩坑全记录（Troubleshooting & Engineering Notes）

本文档记录了在单卡 **RTX 4080 / 4080 SUPER (32 GB)** + **PyTorch 2.8.0 + CUDA 12.8 + Python 3.12** 环境下完整复现 `SpatialSky-Bench` 并开展两项免训练优化实验时遇到的全部工程问题与根因修复，供后续复现者直接避坑。

---

### 1. 上游 `parallel_inference.py` 单卡多进程崩溃
- **现象**：运行 `python parallel_inference.py --num_gpus 1` 时，Batch 2 把剩余 12 个任务强行分配给 `gpu_id = 0..11`，触发 `torch.AcceleratorError: CUDA error: invalid device ordinal`。
- **根因**：原脚本硬编码按 8 卡分组逻辑编写，未适配单卡。
- **修复**：详见 [`src/run_single_gpu_eval.py`](../src/run_single_gpu_eval.py)——单卡仅加载模型 **1 次**，按顺序执行 13 个任务并每 10 题自动存盘与断点续跑，同时记录峰值显存与平均单图耗时。

### 2. `transformers >= 5.x` 联网拉取 `kernels-community` 触发 429 报错
- **现象**：模型权重明明已在本地加载完毕，却报错 `ValueError: Kernel repository 'kernels-community/liger-kernels' could not verify publisher trust status` / `429 Too Many Requests`。
- **修复**：在 `from_pretrained(...)` 中显式传入 `use_kernels=False, local_files_only=True`，并设置 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`，彻底纯离线 3–6 秒加载。

### 3. `benchmark/function.json` 等文件 `image` 字段为嵌套列表
- **现象**：`os.path.exists(img_path)` 报 `TypeError: stat: path should be string..., not list`。
- **修复**：在 [`src/utils.py`](../src/utils.py) 中实现 `flatten_image_paths()` 递归展平 `str / list[str] / nested list`。

### 4. 上游评测脚本写死内部服务器路径
- **现象**：`metric/point.py` 与 `metric/function.py` 均硬编码了作者内部路径 `/e2e-data/evad-tech-vla/lingfeng/UAVScenes/interval5_CAM_label`，导致 `point.py` 和 `function.py` 找不到掩码。
- **修复**：运行 [`scripts/02_patch_upstream_paths.py`](../scripts/02_patch_upstream_paths.py) 自动替换为本地真实路径。

### 5. `huggingface_hub 2.x` + 旧版 `brotli 1.0.9` 解压冲突
- **现象**：`httpx2/_decoders.py` 报错 `TypeError: process() takes no keyword arguments`。
- **修复**：升级 `brotli >= 1.1.0` 与 `zstandard >= 0.23.0`（已写入 `requirements.txt`）。

### 6. Zoom-in 坐标系对齐与全局方位词冲突（核心算法细节！）
- **关键发现**：`Sky-VLM` 虽然输入受 `max_pixels = 1,605,632` 限制，但预测输出坐标**始终落在原图 `2448 × 2048` 坐标系内**。
- **正确做法**：
  1. 裁剪出的局部 ROI 必须按相同长宽比 **`resize((W, H))`** 恢复到 `2448 × 2048` 画布后再送入 `Sky-VLM`，最后用线性映射 `x_orig = x0 + (x_r2 / W) * cw` 映射回原图；
  2. 局部裁剪后目标已被置于画面中央，必须用 `clean_position_phrase()` 剔除原问句中的 `"in the top-right corner"` 等全局方位修饰词，否则会误导 Round 2 预测。

### 7. PyTorch 2.8 `reset_peak_memory_stats` 初始化顺序
- **现象**：CUDA 未初始化前调用 `torch.cuda.reset_peak_memory_stats(device)` 会报 `RuntimeError: Invalid device argument`。
- **修复**：调用前先执行 `torch.cuda.init()`，并传入整数索引 `0`。
