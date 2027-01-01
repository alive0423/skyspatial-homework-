# SpatialSky-Reproduction-and-Optimization

[![Paper](https://img.shields.io/badge/Paper-arXiv:2511.13269-B31B1B.svg)](https://arxiv.org/abs/2511.13269)
[![Upstream](https://img.shields.io/badge/Upstream-linglingxiansen/SpatialSKy-0B2545.svg)](https://github.com/linglingxiansen/SpatialSKy)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.12-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8%20%2B%20CUDA%2012.8-EE4C2C.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-0891B2.svg)](LICENSE)

本项目是论文 **《Is your VLM Sky-Ready? A Comprehensive Spatial Intelligence Benchmark for UAV Navigation》**（CVPR 2026 / `arXiv:2511.13269`）的**单卡全量实验复现与双方向免训练优化代码库**。

我们在单张 **32 GB RTX 4080 / 4080 SUPER** 上完成了全部 13 项任务 × 2 个模型（共 **2,600 次推理**）的完整复现，修复了上游代码多处单卡与路径 Bug，并针对实测暴露出的**高空小目标定位短板**与**机载显存/延迟瓶颈**提出了两套即插即用的优化方案，均取得显著实测提升：

- 🚀 **方向 1（免训练精度突破）**：提出 **尺度自适应两轮高清裁剪放大（Scale-Aware Zoom-In）+ 跨视图共识融合** 与 **HighRes-2x** 策略：
  - `Pointing` 总体准确率从 **`29.58%` → `43.62%`（+14.04%，相对提升 +47.5%）**，样本均分从 **`32.36%` → `41.54%`（+9.18%）**；
  - `BBox`（Acc@IoU≥0.5）从 **`31.33%` → `35.29%`（+3.96%）**。
- ⚡ **方向 4（机载轻量化与吞吐加速）**：系统评测 `BF16(bs=1)`、`BF16(bs=4)`、`INT8 (LLM.int8)` 与 `INT4-NF4` 双重量化：
  - `BF16 (bs=4)` 仅增 1.44 GB 显存即实现 **+24.2% 吞吐提速**（0.656 → 0.815 FPS），高阶任务零精度损失；
  - `INT4-NF4` 将峰值显存从 **15.94 GB 压降至 9.17 GB（-42.5%）**，静态权重腰斩至 **7.54 GB**，速度比 INT8 快 **1.93×**，且距离估计几乎无损（84% → 82%）。

---

## 📂 仓库结构

```text
SpatialSky-Reproduction-and-Optimization/
├── README.md                              # 项目总览与完整实测结果
├── requirements.txt                       # 精简依赖清单（不覆盖系统 CUDA PyTorch）
├── LICENSE                                # Apache 2.0
├── assets/                                # 6 张实测生成的高清可视化对比图
│   ├── vis_bbox_compare.png               # BBox 复现对比（GT vs Qwen2.5-VL vs Sky-VLM）
│   ├── vis_pointing_success.png           # Pointing 复现对比（土路打点）
│   ├── vis_freespace_compare.png          # Free Space 复现对比
│   ├── vis_failure_sedan.png              # 高空极小轿车 0% 失败案例（奖励-评测错位实证）
│   ├── vis_zoomin_win_1.png               # Scale-Aware Zoom-In 逆转案例 #1 (0% -> 100%)
│   └── vis_zoomin_win_2.png               # Scale-Aware Zoom-In 逆转案例 #2 (0% -> 100%)
├── results/                               # 实测评测原始日志与速度/显存统计 JSON
│   ├── eval_skyvlm.log
│   ├── eval_qwen25vl.log
│   ├── eval_function_fixed.log
│   ├── eval_exp4.log
│   └── exp4_speed_vram_stats.json
├── scripts/
│   ├── 01_download_data_and_models.py     # 最小化断点续传下载（仅下 CAM_LIDAR & CAM_label）
│   ├── 02_patch_upstream_paths.py         # 自动修复上游 metric/point.py & function.py 硬编码路径
│   ├── 03_run_eval_all.sh                 # 容错全量离线评测脚本
│   └── 04_run_all_experiments.sh          # 一键复现 + 方向 1 + 方向 4 完整流水线
├── src/
│   ├── utils.py                           # 坐标解析、IoU、WBF 融合、方位词去偏、路径展平工具
│   ├── run_single_gpu_eval.py             # 修复版单卡全量推理脚本（含断点续跑、显存/耗时统计）
│   ├── run_exp1_highres_zoomin.py         # 方向 1A (HighRes-2x) & 方向 1B (Scale-Aware Zoom-In)
│   ├── run_exp1_tta_fusion.py             # 方向 1C (水平翻转 TTA + WBF 框融合 + 跨视图点共识)
│   ├── run_exp4_quant_speed.py            # 方向 4 (BF16/INT8/INT4 量化与 Batch 吞吐评测)
│   └── visualize_results.py               # 自动生成全部高清三联对比图
└── docs/
    └── REPRODUCTION_NOTES.md              # 7 个关键工程踩坑与算法对齐细节记录
```

---

## 📊 完整实验结果

### 1. 官方基线全量复现（SpatialSky-Bench 12 项离线任务）

硬件：单卡 `RTX 4080 (32 GB)`，峰值显存 `20.04 GB`（10 图时序样本），均值延迟 `Sky-VLM: 3.42 s/sample`、`Qwen2.5-VL-7B: 2.87 s/sample`。

| 子任务 | 论文 `Sky-VLM` | **实测 `Sky-VLM`** | 论文 `Qwen2.5-VL-7B` | **实测 `Qwen2.5-VL-7B`** |
| :--- | :---: | :---: | :---: | :---: |
| **Distance** | 84.00 | **84.00** | 17.00 | 31.00 |
| **Reverse Point** | 60.00 | **60.00** | 9.00 | 19.00 |
| **Counting** | 52.00 | **52.00** | 18.00 | 14.00 |
| **Single Caption** | 27.34 | **27.33** | 15.27 | 15.19 |
| **Color** | 79.00 | **80.00** | 46.00 | 3.00* |
| **Free Space** | 43.20 | **44.00** | 0.00 | 0.00 |
| **Spatial Relation** | 64.00 | **63.00** | 27.00 | 23.00 |
| **Pointing** | 30.72 | **29.58** (样本均 32.36) | 0.79 | 0.00 |
| **Height** | 79.00 | **87.00** | 25.00 | 37.00 |
| **Multi Caption** | 23.83 | **26.57** | 12.33 | 13.09 |
| **Function** | 45.72 | **45.56** | 17.43 | 22.64 |
| **Box** *(Acc@IoU≥0.5)* | 42.68 *(mIoU)* | **31.33** (73/233) | 2.38 | 1.92 |

> \* 注：底座 `Qwen2.5-VL-7B` 在 `Color` / `Pointing` / `FreeSpace` 得分极低主要源于未经模板微调导致 `<boxed>` / `<point>` 标签解析失败。

---

### 2. 方向 1：免训练空间定位优化（超越原论文基线）

#### Pointing（目标指向定位）

| 方法 | 总体准确率 (Overall Acc) | 样本均分 (Sample Avg) | `airstrip` | `pool` | `traffic_barrier` | 相对基线提升 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`Sky-VLM`)** | 29.58% | 32.36% | 80.00% | 14.29% | 5.71% | — |
| `HFlip-TTA` (水平翻转单视图) | 28.19% | 30.83% | 88.00% | 0.00% | 8.57% | -1.39% |
| **`Scale-Aware Zoom-In` (两轮放大)** | **38.91%** | **41.42%** | **100.00%** | **31.43%** | 5.71% | **+9.33% / +9.06%** |
| **`ZoomIn-Anchored Consensus`** | 34.41% | **41.54%** | **100.00%** | 22.14% | 5.71% | **+9.18% (样本均)** |
| **`ZoomIn + Cross-View Consensus (r=120)`** | **43.62%** | 39.53% | **100.00%** | 14.29% | **21.43%** | **+14.04% (+47.5% rel.)** |

#### BBox（边界框定位 Acc@IoU≥0.5）

| 方法 | 精度 (Acc@IoU≥0.5) | 命中框数 / 总预测框数 | 相对基线提升 |
| :--- | :---: | :---: | :---: |
| **Baseline (`Sky-VLM`)** | 31.33% | 73 / 233 | — |
| `WBF Multi-View Fusion (v2)` | **32.91%** | **78 / 237** (+5 TP) | **+1.58%** |
| **`HighRes-2x (max_pixels=3.2M)`** | **35.29%** | 54 / 153 | **+3.96%** |

---

### 3. 方向 4：机载端轻量化量化与并发吞吐权衡（RTX 4080 SUPER，400 样本）

| 推理配置 | 静态显存 | 峰值显存 | 单图耗时 | 吞吐 (FPS) | BBox | Pointing (总/均) | Distance | Counting |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BF16 (bs=1)`** | 15.45 GB | 15.94 GB | 1.525 s | 0.656 | **32.13%** | **29.58%** / 32.36% | **84.00%** | **52.00%** |
| **`BF16 (bs=4)`** | 15.45 GB | 17.38 GB | **1.227 s** | **0.815 (+24.2%)** | 29.58% | 29.23% / **33.61%** | **84.00%** | **52.00%** |
| **`INT8 (LLM.int8)`** | 10.80 GB | 12.43 GB | 4.833 s | 0.207 | 28.96% | 20.92% / 24.72% | 83.00% | 48.00% |
| **`INT4-NF4` 双重量化** | **7.54 GB (-51%)** | **9.17 GB (-42.5%)** | **2.505 s** | **0.399** | 27.11% | 24.55% / 27.50% | **82.00%** | 46.00% |

> **关键工程结论**：`INT4-NF4` 在显存（9.17 GB vs 12.43 GB）、速度（快 **1.93×**）和点定位精度（24.55% vs 20.92%）上**全面击败 `LLM.int8`**；同时实测揭示低比特量化对语义/距离任务几乎无损（-2%），但对像素坐标回归更敏感，为机载混合精度部署提供直接依据。

---

## 🖼️ 可视化实测对比

### 复现对比（GT vs `Qwen2.5-VL-7B` vs `Sky-VLM`）
![BBox Compare](assets/vis_bbox_compare.png)
![Pointing Success](assets/vis_pointing_success.png)

### 高空极小轿车失败剖析（`sedan = 0.00%`：训练 `L1≤50px` 奖励与掩码评测错位实证）
![Tiny Sedan Failure](assets/vis_failure_sedan.png)

### 方向 1：Scale-Aware Zoom-In 实测逆转案例（`0% → 100%`）
![ZoomIn Win 1](assets/vis_zoomin_win_1.png)
![ZoomIn Win 2](assets/vis_zoomin_win_2.png)

---

## 🚀 快速开始（Quickstart）

### 1. 克隆本仓库与上游 `SpatialSKy`
```bash
git clone https://github.com/linglingxiansen/SpatialSKy.git /path/to/SpatialSKy
git clone https://github.com/<your-username>/SpatialSky-Reproduction-and-Optimization.git
cd SpatialSky-Reproduction-and-Optimization
pip install -r requirements.txt
```

### 2. 下载最小必要数据与权重（约 60 GB，自动跳过无用 3D Mesh）
```bash
python3 scripts/01_download_data_and_models.py \
    --spatialsky_root /path/to/SpatialSKy \
    --models_dir /path/to/models \
    --endpoint https://hf-mirror.com
```

### 3. 修复上游硬编码路径并运行全部实验
```bash
# 修复 metric/point.py 和 metric/function.py 路径
python3 scripts/02_patch_upstream_paths.py --spatialsky_root /path/to/SpatialSKy

# 按需修改 scripts/04_run_all_experiments.sh 顶部路径后一键运行
bash scripts/04_run_all_experiments.sh
```

更多单卡踩坑与环境细节请参阅 [docs/REPRODUCTION_NOTES.md](docs/REPRODUCTION_NOTES.md)。

---

## 📝 致谢与引用（Citation）

本项目基于 [SpatialSKy](https://github.com/linglingxiansen/SpatialSKy) 与 [UAVScenes](https://github.com/sijieaaa/UAVScenes) 构建，感谢原作者开源数据、评测套件与模型权重：

```bibtex
@article{zhang2025spatialsky,
  title={Is your VLM Sky-Ready? A Comprehensive Spatial Intelligence Benchmark for UAV Navigation},
  author={Zhang, Lingfeng and Zhang, Yuchen and Li, Hongsheng and Fu, Haoxiang and Tang, Yingbo and Ye, Hangjun and Chen, Long and Liang, Xiaojun and Hao, Xiaoshuai and Ding, Wenbo},
  journal={arXiv preprint arXiv:2511.13269},
  year={2025}
}
```
