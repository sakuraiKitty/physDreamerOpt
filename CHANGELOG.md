# 更新日志

## 2026-05-27 低显存优化与调试环境配置

### 背景

原始项目在 16GB 显存 GPU 上运行 `demo.py --scene_name alocasia` 时，因 KMeans 聚类尝试分配 17.61 GiB 显存而崩溃（`CUDA out of memory`）。本次更新对项目进行全面显存优化，目标支持 8GB 以下显存的显卡。

### 一、VSCode 调试环境配置

- **新增 `.vscode/launch.json`**：配置了名为 "Demo: alocasia (py312)" 的调试项，使用 conda py312 环境的 Python 解释器，工作目录设为 `projects/inference`，并配置了 `PYTHONPATH`、`PYTORCH_CUDA_ALLOC_CONF`、`FFMPEG_BINARY` 环境变量。

### 二、显存优化（核心改动）

#### 1. KMeans 聚类改用分块版本（`demo.py`）
- **问题**：`downsample_with_kmeans_gpu` 在 GPU 上一次性计算 N×K 的距离矩阵，对于大量点云会分配数 GB 甚至数十 GB 显存。
- **方案**：替换为已有的 `downsample_with_kmeans_gpu_with_chunk`，每 150,000 个点为一块分别聚类，避免完整距离矩阵的内存爆炸。

#### 2. `torch.cdist` 分块计算（`demo.py`）
- **问题**：`torch.cdist(sim_gaussian_pos, sim_xyzs)` 在 GPU 上构建 G×K 的全量距离矩阵，同样会 OOM。
- **方案**：改为每次处理 5000 行的分块计算，逐块求 top-k 索引后拼接，显存占用从 O(G×K) 降至 O(5000×K)。

#### 3. 仿真位置数据即时转存 CPU（`demo.py`）
- **问题**：仿真循环中 `render_pos_list` 在 GPU 上累积 91 帧的位置张量，后续 `torch.stack` 还会瞬间翻倍显存占用。
- **方案**：每帧计算完成后立即 `.cpu()` 转为 CPU 张量，保存时使用 `np.stack` 而非 `torch.stack`，彻底消除 GPU 端的位置帧累积。

#### 4. 渲染帧即时卸载至 CPU（`local_utils.py`）
- **问题**：`render_gaussian_seq_w_mask_with_disp_for_figure` 和 `render_gaussian_seq_w_mask_with_disp` 在 GPU 上累积全部渲染帧再拼接，91 帧（576×1024）峰值占用约 2.5 GB。
- **方案**：每帧渲染后立即 `detach().cpu().numpy()` 并转为 uint8，以 numpy 数组累积，峰值显存占用从 ~2.5 GB 降至 ~7 MB（单帧）。同时增加对 CPU 端输入张量的自动 `.to("cuda")` 适配。

#### 5. CUDA 内存分配优化
- 在 `launch.json` 中设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，减少显存碎片化。

### 三、依赖修复

#### 1. FFmpeg 缺失
- **问题**：`mediapy.write_video` 需要 ffmpeg，但系统未安装。
- **方案**：pip 安装 `imageio-ffmpeg`（自带 ffmpeg 二进制），并在 `io_utils.py` 的 `save_video_mediapy` 中增加 fallback 逻辑——首次调用失败时自动通过 `imageio_ffmpeg.get_ffmpeg_exe()` 定位并设置 ffmpeg 路径。

#### 2. liblzma.dll 缺失
- **问题**：`import torchvision` 时触发 `ImportError: DLL load failed while importing _lzma`。
- **方案**：从 conda 包缓存 (`miniconda3/pkgs`) 中复制 `liblzma.dll` 到 py312 环境的 `Library/bin/` 和 `DLLs/` 目录。

### 涉及文件

| 文件 | 改动类型 |
|------|---------|
| `.vscode/launch.json` | 新增 |
| `projects/inference/demo.py` | 显存优化 |
| `projects/inference/local_utils.py` | 显存优化 |
| `physdreamer/utils/io_utils.py` | ffmpeg fallback |
