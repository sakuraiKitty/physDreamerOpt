# 更新日志

## 2026-06-27 交互式 GUI Demo（拖拽变形 + 阻尼震荡）

### 背景

将 `projects/inference/demo.py` 的离线推理 demo 改造成可实时交互的 GUI：用户按 `P` 进入拉拽模式，右键拖动可变形区域实时变形（绿色箭头指示方向/距离），松手后阻尼震荡衰减回归原位。实现遵循 `GUI_DEMO_IMPLEMENTATION_PLAN.md`，复用原 `Trainer` 的 `setup_render` / `setup_simulation` / `init_trainable_params`，去掉 accelerate/wandb 重型启动，包 `GUIApp` 跑实时主循环。

### 新增文件

| 文件 | 说明 |
|------|------|
| `projects/inference/gui_demo.py` | 主入口 `GUIApp`（继承 `Trainer`）+ OpenCV 主循环 + CLI |
| `projects/inference/gui_utils.py` | 射线投射、拖拽向量、抓取点选择、画布按钮、交互状态机 |
| `projects/inference/_gui_test.py` | headless 端到端测试（M1–M5 里程碑） |
| `projects/inference/GUI_DEMO_IMPLEMENTATION_PLAN.md` | 实施计划文档（含 §19 资源加载、§16 实测风险） |

### 关键 bug 修复（实测发现）

#### 1. CFL 数值爆炸（`gui_substeps` 32 → 256）
- **问题**：默认 32 substep，首帧所有粒子坍缩到网格角点 `[0.96875]³` 并 NaN。carnation 弹性波速 `c=√(E/ρ)≈32.7`、`dx=1/64`，CFL 要求 `dt<2dx/c≈9.5e-4`，即 substep ≥128。
- **方案**：默认 `gui_substeps=256`（dt=1.3e-4，安全余量）。实测 sub=32/64 即 NaN，sub≥128 稳定。

#### 2. 冻结粒子漂移（硬运动学复位）
- **问题**：原始 `enforce_grid_velocity_by_mask` 只在网格层零速度，freeze/free 边界处的冻结粒子仍漂移 ~0.054 sim ≈ 0.15 world，茎部可见抖动。
- **方案**：每 substep 末用 `wp.to_torch` 共享内存视图 + torch 布尔赋值，把冻结粒子 `x` 钉回静止构型、`v` 清零。

#### 3. 相机 forward 约定（COLMAP，非 OpenGL）
- **问题**：`cam.R` 经 loader `c2w[:3,1:3]*=-1` 转为 COLMAP（Y 下、Z 前），`forward=+R[:,2]`、`up=-R[:,1]`。旧代码按 OpenGL 写 `forward=-R[:,2]`、`up=R[:,1]`，导致深度判据符号反、拖拽垂直反转。
- **方案**：`camera_basis` 统一为 COLMAP 朝向。

#### 4. `screen_to_ray` 竖直翻转（抓取必 miss）
- **问题**：`dir_cam[1]` 有 OpenGL 残留负号 `-(py-cy)/fy`；COLMAP 下像素 y 与相机 Y 同向（都向下）应取正。负号使射线偏离点击点 0.07–0.32 world，命中阈值 0.048，几乎必 miss（用户实测 `nearest ray dist 0.0885 > thres 0.0482`）。
- **方案**：改为 `+(py-cy)/fy`。修正后射线-粒子距离 ≤0.0008（60× 余量）。

#### 5. 抓取锚点（球心 → 点击粒子）
- **问题**：速度 BC 以抓取球均值为锚点，球心与点击点偏移 ~0.05 world，导致 2× 跟随滞后。
- **方案**：以被点击粒子 `grab_idx` 为锚点计算 `sim_v`，点击点 1 帧内到达鼠标目标（误差 4mm）。

#### 6. 释放阻尼单位（per-substep → per-frame）
- **问题**：`release_damping=0.96` 直接用作 per-substep 系数，256 substep 下 `0.96²⁵⁶≈0` 过阻尼，花朵冻结在变形位不回弹。
- **方案**：CLI 给「每帧」系数（默认 0.95），内部 `^(1/gui_substeps)` 转 per-substep。

#### 7. warp 0.10.1 kernel codegen 限制
- **问题**：自写 `@wp.kernel` 在 `if` 条件里索引裸 `wp.array` 参数（`if mask[p]>=1:`）会 codegen 报错 `'str' object has no attribute '__module__'`。
- **方案**：拖拽速度 BC 复用官方 `MPMWARPDiff.enforce_particle_velocity_by_mask`（struct 字段 + `==1`，可编译）；冻结复位改用 torch 布尔赋值，不自写 kernel。

### 验收（headless 测试 `=== ALL HEADLESS OK ===`）

| 里程碑 | 结果 |
|--------|------|
| M1 静态渲染 | ✓ |
| M2 Foreground Only 切换 | ✓ |
| M3 复位 | ✓ dev=0.0 |
| M4 抓取+拖拽+绿色箭头 | ✓ 点击点 1 帧到达目标 |
| M5 释放阻尼震荡 | ✓ `maxdev 0.121 → peak 0.125 → 0.01`（92% 回弹） |

### 已知限制

- 性能：256 substep 在 RTX 4090 Laptop 约 **1.3 FPS**（plan 范围：优先功能，暂不考虑性能）。
- 材质：预优化 `sim_fields` 逐粒子 youngs（max 1.06e8, c=230）需 768 substep 才稳，交互太慢，故 GUI 用均匀 `init_youngs` 材质；回复力偏弱但仍可见，`R` 键可强制复位兜底。

### 运行

```bash
cd projects/inference
python gui_demo.py --scene_name carnation
```

控件：`P` 拉拽模式 + 右键拖拽，`F` 前景切换，`C` 换相机，`R` 复位，`Esc` 退出。

---

## 2026-05-27 低显存优化与调试环境配置

### 背景

原始项目在 16GB 显存 GPU 上运行 `demo.py --scene_name alocasia` 时，因 KMeans 聚类尝试分配 17.61 GiB 显存而崩溃（`CUDA out of memory`）。本次更新对项目进行全面显存优化，目标支持 8GB 以下显存的显卡。


### 显存优化（核心改动）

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

### 涉及文件

| 文件 | 改动类型 |
|------|---------|
| `.vscode/launch.json` | 新增 |
| `projects/inference/demo.py` | 显存优化 |
| `projects/inference/local_utils.py` | 显存优化 |
| `physdreamer/utils/io_utils.py` | ffmpeg fallback |
