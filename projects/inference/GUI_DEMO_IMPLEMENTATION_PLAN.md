# PhysDreamer 交互式 GUI Demo 实施计划

> 状态：草案 / 待评审
> 范围：把 `projects/inference/demo.py` 的离线推理 demo 改造成可实时交互的 GUI。
> 原则：**优先实现功能，暂不考虑性能；尽可能复用原 demo 已有的函数与数据结构。**
> 运行环境：conda `py312`，CUDA + Python（warp + diff-gaussian-rasterization + torch）。

---

## 1. 目标与范围

### 1.1 功能需求
1. **GUI 窗口**：实时显示渲染画面，叠加一个 **`Foreground Only` 按钮**，点击在「只显示前景（可变形区域）」与「显示全部」之间切换。
2. **拖拽交互**：用户按住 `P` 键进入「拉拽模式」，配合 **鼠标右键** 在可变形区域上按下并拖动。
3. **绿色射线箭头**：拖拽过程中，从抓取点出发，沿拖拽方向、按拖拽距离画一条 **绿色箭头**，实时显示方向与幅度。
4. **随鼠标变形**：拖拽过程中物体跟随鼠标产生弹性变形（抓取区域被 kinematic 拉动，周围区域由 MPM 弹性传播变形）。
5. **释放后阻尼震荡**：松开右键后，累积的弹性势能释放，物体做 **阻尼震荡**，逐渐衰减并 **回归原位**。
6. **实现语言**：CUDA + Python（warp 负责 GPU MPM，diff-gaussian-rasterization 负责 GPU 光栅化）。

### 1.2 非目标（本期不做）
- 性能优化（帧率、显存、substep 调优只做最低限度，保证能跑起来即可）。
- 多场景兼容性打磨（默认以 `carnation` 调通，其它场景沿用接口）。
- 训练 / 反向传播 / 视频导出（原 demo 的离线渲染导出 mp4 保留但不在 GUI 主循环中使用）。

---

## 2. 总体架构

```
┌──────────────────────────────────────────────────────────┐
│  gui_demo.py  (GUIApp)                                    │
│                                                            │
│  ┌──────────┐   鼠标/键盘    ┌──────────────────────┐     │
│  │ cv2 GUI  │ ────────────▶ │  InteractionState     │     │
│  │ 画布+按钮│ ◀─────────── │  (pull mode, drag,    │     │
│  │          │   渲染帧       │   grab center, offset)│     │
│  └──────────┘               └─────────┬──────────────┘     │
│                                        │ 更新 BC/阻尼       │
│                                        ▼                    │
│  ┌────────────────────────────────────────────────────┐    │
│  │  RealtimeMPMLoop (复用 Trainer 的 mpm_state/solver)│    │
│  │   - 拖拽: enforce_particle_velocity_by_mask        │    │
│  │   - 释放: grid_v_damping_scale < 1.0               │    │
│  └────────────────────────────────────────────────────┘    │
│                          │ particle_x (warp→torch)         │
│                          ▼                                  │
│  ┌────────────────────────────────────────────────────┐    │
│  │  RenderPipe (复用 local_utils / render.py)         │    │
│  │   interpolate_points_w_R → render_gaussian         │    │
│  │   render_arrow_in_screen → cv2.arrowedLine(绿)     │    │
│  │   apply_mask → foreground-only 渲染                │    │
│  └────────────────────────────────────────────────────┘    │
└──────────────────────────────────────────────────────────┘
```

**核心思路**：不重写物理与渲染，而是把原 `Trainer` 的 `setup_render` / `setup_simulation` / `init_trainable_params` 拿来复用，去掉 `accelerate` + `wandb` 的重型启动，包一个 `GUIApp` 跑实时主循环。MPM 状态对象（`mpm_state`, `mpm_model`, `mpm_solver`）在主循环间持久化，每帧推进一次。

---

## 3. 复用清单（原 demo 已有，直接调用）

| 复用对象 | 来源 | GUI 中的用途 |
|---|---|---|
| `Trainer.setup_render` | `demo.py:522` | 加载高斯、`sim_mask_in_raw_gaussian`、`clean_xyzs` |
| `Trainer.setup_simulation` | `demo.py:203` | 构建 `mpm_state/model/solver`、`scale/shift`、`particle_init_position`、`top_k_index`、`freeze_mask` |
| `Trainer.init_trainable_params` | `demo.py:181` | 取 `init_youngs` / poisson |
| `MPMWARPDiff.p2g2p_differentiable` | `mpm_solver_diff.py:169` | 每帧推进 MPM |
| `MPMWARPDiff.enforce_particle_velocity_by_mask` | `mpm_solver_diff.py:904` | 拖拽阶段 kinematic 速度 BC |
| `MPMStateStruct.continue_from_torch` | `mpm_data_structure.py:257` | 重置/载入状态 |
| `MPMStateStruct.partial_clone` | `mpm_data_structure.py:356` | 推进到下一 state |
| `mpm_model.grid_v_damping_scale` | `mpm_data_structure.py:484` | 释放阶段开启阻尼 |
| `render_gaussian` | `render.py:21` | 渲染当前帧 |
| `render_arrow_in_screen` | `render.py:134` | 3D→2D 投影绿色箭头端点 |
| `interpolate_points_w_R` | `local_utils.py:1074` | 把 sim 粒子位移插值到渲染高斯 |
| `GaussianModel.apply_mask` | `gaussian_model.py:953` | 构造前景-only 高斯模型 |
| `find_far_points` | `local_utils.py:259` | 抓取时排除冻结点 |
| `cv2.arrowedLine / circle` | 已在 `local_utils` 使用 | 绿色箭头绘制 |
| `fov2focal` | `cameras.py:150` | 鼠标像素→相机射线 |

> 复用策略：**不修改** `local_utils.py` / `render.py` / `mpm_*.py` 的现有函数签名；如需小工具函数（射线投射、按钮命中）新增到 `gui_utils.py`，保持原文件零侵入。

---

## 4. 新增文件与模块

```
projects/inference/
├── gui_demo.py            # 主入口：GUIApp + 主循环
├── gui_utils.py           # 射线投射、拖拽向量、画布按钮、状态机
├── GUI_DEMO_IMPLEMENTATION_PLAN.md   # 本文档
└── configs/carnation.py   # 复用，新增可选 gui 字段（见 §15）
```

### 4.1 `gui_utils.py`（新增，纯函数 / 小类）
- `screen_to_ray(cam, px, py) -> (origin, dir_world)`：像素 → 世界射线。
- `drag_offset_world(cam, dx_px, dy_px, depth) -> vec3`：鼠标增量 → 世界平移（在抓取深度、垂直视线平面上）。
- `nearest_particle_to_ray(ray, positions_world, mask) -> int`：选抓取粒子。
- `CanvasButton(rect, label)`：`draw(img)` / `hit(px,py)` / `toggle()`。
- `InteractionState`：`pull_mode`, `dragging`, `grab_center_world`, `grab_mask`, `drag_offset_world`, `release_time`。

### 4.2 `gui_demo.py`（新增主文件）
- `class GUIApp`：轻量初始化（无 accelerate/wandb）→ 调用复用的 setup 方法 → 实时主循环。
- `main()`：解析参数（`--scene_name` 等，沿用 `demo.py:parse_args` 并增 GUI 选项）。

---

## 5. 核心数据结构与坐标约定

| 量 | 空间 | 说明 |
|---|---|---|
| `particle_init_position` | **sim** | `(world + shift) / scale`，范围 ~[0,1] |
| `mpm_state.particle_x` | **sim** | 当前粒子位置（warp array） |
| `scale, shift` | — | `world = sim * scale - shift`；`sim = (world + shift) / scale` |
| `sim_mask_in_raw_gaussian` | 布尔 [N_gauss] | True = 前景（可变形）高斯 |
| `freeze_mask` | 布尔 [N_particles] | True = 冻结（背景/固定）粒子 |
| `top_k_index` | [N_fg, top_k] | 每个前景高斯 → 最近 sim 粒子索引 |
| `center_point` / `force` | **world** | 原 demo 的力作用点/方向（carnation 值 ~0.07–0.19） |
| `particle_v` | **sim** | 速度单位 = sim 距离/秒 → `sim_v = world_v / scale` |

**速度单位换算（关键）**：
`d(world)/dt = scale * d(sim)/dt`  ⇒  `sim_velocity = world_velocity / scale`。
设 kinematic 速度 BC 时必须除以 `scale`，否则拖拽幅度差 `scale` 倍（carnation 的 `scale` 约 1–2 量级，会肉眼可见地错）。

---

## 6. GUI 框架与界面布局

**选型：OpenCV（`cv2.imshow` + `setMouseCallback` + `waitKeyEx`）**。
- 理由：原 demo 已用 `cv2` 画箭头/圆，零新增重依赖；按钮用「画布上的可点击矩形」实现，满足「GUI 上一个按钮」的需求；鼠标右键事件与键盘事件原生支持。
- 备选（未来升级）：PySide6 原生 `QPushButton` + `QLabel` 显示 QImage；本文不采用。

**画布布局**（渲染图 = `[H, W, 3]` uint8）：
```
┌─────────────────────────────── W ───────────────────────────────┐
│  ┌──────────────────────┐                                       │
│  │ Foreground Only [OFF]│  ← 左上角按钮，~220×40 px              │
│  └──────────────────────┘                                       │
│                                                                  │
│            ╭─── 绿色箭头（拖拽时）                              │
│            ●─────────────────▶                                   │
│         抓取点                                                    │
│                                                                  │
│  底栏：[Pull: ON/OFF] [Drag: x.xx m] [Damping: ON/OFF] [FPS]    │
└────────────────────────────────── H ─────────────────────────────┘
```

**控件映射**：
| 输入 | 行为 |
|---|---|
| `P` 键（按一次切换） | 进入/退出 Pull 模式（光标提示 + 底栏 Pull: ON） |
| 右键按下（Pull 模式下） | 抓取最近可变形粒子，开始拖拽 |
| 右键拖动 | 实时更新 `drag_offset_world`，画绿色箭头，物体跟随变形 |
| 右键松开 | 释放：开启阻尼，进入阻尼震荡 |
| 左键点击按钮矩形 | 切换 Foreground Only |
| `F` 键 | 等价按钮：切换 Foreground Only |
| `R` 键 | 重置：把 `particle_x` 复位到 `particle_init_position`，速度清零 |
| `Esc` | 退出 |

> `P` 键采用「按一次切换 Pull 模式」而非「必须按住」，便于单手操作；文档同时支持「按住 P」语义（实现里两种都接受：按下进、抬起出）。

---

## 7. 交互状态机

```
        ┌─────────┐  P 键     ┌──────────┐  右键按下+命中前景  ┌──────────┐
        │  IDLE   │ ────────▶ │ PULL_ARM │ ──────────────────▶ │ DRAGGING │
        └─────────┘           └──────────┘                     └──────────┘
           ▲   ▲                   │ P键                            │ 右键松开
           │   │                   └─── back to IDLE               ▼
           │   │                                              ┌──────────┐
           │   │  R 键 / 震荡收敛                              │ RELEASING│
           │   └──────────────────────────────────────────── │ (阻尼震荡)│
           │                                                └──────────┘
           └────────────────────────── 收敛 / R 键 ───────────────┘
```

- **IDLE**：MPM 仍每帧推进（速度近 0，几乎静止），可自由观察、切前景。
- **PULL_ARM**：等待右键按下；此时不施加 BC。
- **DRAGGING**：每帧根据鼠标增量设 kinematic 速度 BC（§10）。
- **RELEASING**：松开后开启 `grid_v_damping_scale<1.0`（§11），MPM 自由震荡，直到能量低于阈值或按 R 强制复位。

---

## 8. 鼠标 → 3D 拖拽向量计算

复用 `cam.R`（经验证为 **camera-to-world 旋转**，且数据集加载器对 blender c2w 做了 `c2w[:3,1:3]*=-1` 转换到 **COLMAP** 约定：Y 向下、**Z 向前**。故世界 forward = **`+R[:,2]`**，right = `R[:,0]`，世界上 = `-R[:,1]`。注意不是 OpenGL 的 `-R[:,2]`——用错会导致射线选点/深度判据符号全反）。

```
cam_right   = R[:, 0]          # 世界系相机右轴
cam_up      = -R[:, 1]         # 世界系相机上轴（COLMAP Y 向下，故 up = -R[:,1]）
cam_forward = R[:, 2]          # 相机 +Z 朝向场景（COLMAP）
focal_x = fov2focal(FoVx, W)
focal_y = fov2focal(FoVy, H)

# 抓取深度：相机到抓取点距离（沿 forward）
depth = |grab_center_world - camera_center|   # 标量近似

# 像素增量 → 世界平移（垂直视线平面）
world_dx = cam_right * (dx_px / focal_x) * depth
world_dy = -cam_up   * (dy_py / focal_y) * depth     # 像素 y 向下 = -up
drag_offset_world = world_dx + world_dy
```

**抓取点选择**（右键按下时，仅一次）：
1. `screen_to_ray(cam, px, py)` 得 `origin=camera_center`, `dir=normalize(...)`。
2. 对所有 **非冻结** sim 粒子（`~freeze_mask`）当前世界位置，计算到射线的点-线距离。
3. 取距离最小者为 `grab_center_world`（并要求距离 < 阈值，否则视为未命中）。
4. `grab_mask = (非冻结) & (∥pos - grab_center∥ < grab_radius_world)`，用于 kinematic BC。

> 注：抓取点用「到射线距离最近」而非「投影深度最近」，避免穿透到背面粒子。`grab_radius_world` 默认取场景 AABB 对角线的 ~5%。

---

## 9. 抓取点选择与抓取区域

- 候选集：`~freeze_mask` 的 sim 粒子（含 `internal_filled_points`，不渲染但参与物理，抓它们同样能带动可见高斯）。
- 距离：点-线（粒子位置到鼠标射线）。
- 抓取区域：以 `grab_center_world` 为球心、`grab_radius_world` 为半径的球内非冻结粒子集合 → `grab_mask`（int tensor，长度 = N_particles）。
- 复用 `find_far_points` 的分块 cdist 思路；新写一个 `nearest_particle_to_ray` 即可。

---

## 10. 拖拽阶段：运动学速度 BC（物体跟随鼠标）

每 GUI 帧（DRAGGING 态）：
1. 由鼠标增量算 `drag_offset_world`（§8），`target_world = grab_center_world_at_press + drag_offset_world`。
2. 取当前抓取中心 sim 位置：`cur_sim = particle_x[grab_mask].mean()`；`cur_world = cur_sim * scale - shift`。
3. 期望世界速度：`world_v = (target_world - cur_world) / frame_dt`。
4. 转 sim 速度：`sim_v = world_v / scale`（§5 关键换算）。
5. **每帧重建 kinematic BC**（清空并重挂，避免累积）：
   ```python
   mpm_solver.particle_velocity_modifiers.clear()
   mpm_solver.particle_velocity_modifier_params.clear()
   mpm_solver.enforce_particle_velocity_by_mask(
       mpm_state, grab_mask, sim_v.tolist(),
       start_time=mpm_solver.time,
       end_time=mpm_solver.time + frame_dt)
   ```
   `enforce_particle_velocity_by_mask` 内部 kernel：`if mask[p]==1: particle_v[p] = velocity`（`mpm_solver_diff.py:929`）——硬 kinematic，抓取区域精确跟随。
6. 推进 `gui_substeps` 个 substep（§12）。周围粒子由 MPM P2G2P 弹性应力自然变形。

> 之所以「每帧重挂」而非「挂一次更新参数」：原 `ParticleVelocityModifier.velocity` 是 `wp.vec3` 值类型，运行期改值不便；清空 list 重挂成本低（v1 不考虑性能）。若后续要优化，可改为 `wp.array(vec3)` 持久 buffer + 每帧 `wp.copy`。

---

## 11. 释放阶段：阻尼震荡与回归原位

右键松开 → RELEASING：
1. 清空 `particle_velocity_modifiers`（解除 kinematic 约束）。
2. **开启全局阻尼**：`mpm_model.grid_v_damping_scale = release_damping`（默认 `0.96`）。`p2g2p_differentiable` 在 `<1.0` 时调用 `add_damping_via_grid`（`mpm_solver_diff.py:256`），每步衰减网格速度。
3. MPM 自由推进：弹性应力（jelly 材质 `material=0`，纯弹性无塑性）提供回复力 → 震荡；阻尼 → 衰减；`g=[0,0,0]`（`carnation.py` 已置零）→ 无重力下垂，最终回归原位。
4. 收敛判据：`particle_v` 的最大幅值连续 N 帧低于阈值 → 回 IDLE；或用户按 `R` 强制复位。
5. 回 IDLE 时把 `grid_v_damping_scale` 设回 `1.1`（>1.0 = 关阻尼），避免后续空闲帧也衰减。

**为什么会回归原位**：jelly 为线性弹性/共旋模型，变形梯度 `F` 偏离单位阵产生 Kirchhoff 应力（`compute_stress_from_F_trial`），回复力将粒子拉回 `F≈I` 的静止构型；阻尼仅耗散动能不改静止点。故震荡衰减后停在原位附近。

---

## 12. MPM 实时步进循环

```python
frame_dt = 1.0 / 30                 # 目标 30fps 逻辑步
substep_size = frame_dt / gui_substeps
for _ in range(gui_substeps):
    next_state = prev_state.partial_clone(requires_grad=False)
    mpm_solver.p2g2p_differentiable(mpm_model, prev_state, next_state, substep_size, device)
    prev_state = next_state
```

**必须的运行期调整（性能保命项，否则连拖动都卡死）**：
- `wp.config.mode = "release"`（原 `setup_simulation` 设了 `"debug"`，`mpm_solver_diff` 在 debug 下极慢）。
- `wp.config.verify_cuda = False`（原 `True`）。
- `gui_substeps` 默认 `32`（原 carnation `768` 是为离线精度；交互用小 substep 换帧率）。CFL 稳定性由用户自行调参，文档标注风险。

> 这些是对 `setup_simulation` 行为的覆盖。实现上：`GUIApp` 调完 `setup_simulation` 后，重新 `wp.init()` 并改 config 不现实（warp 已编译）。改为：在 `GUIApp` 里**复用** `setup_simulation` 的逻辑但参数化 `wp.config`——即把 `setup_simulation` 中 `wp.init()/config` 三行抽取或在 GUIApp 里 monkey-patch `wp.config` 于 `wp.init()` 之前。最小侵入做法：在 `GUIApp.setup_simulation_gui()` 里 `wp.init()` 前设 `wp.config.mode="release"; wp.config.verify_cuda=False`，其余逐行复用原方法体（拷贝过来，避免改原文件）。

---

## 13. 渲染流程（全景 / Foreground Only）

每帧渲染（`@torch.no_grad()`）：
1. 读粒子：`cur_world = (wp.to_torch(prev_state.particle_x) * scale - shift)`。
2. 位移：`disp = cur_world - init_world`（`init_world = particle_init_position * scale - shift`）。
3. 插值到前景高斯（复用 `interpolate_points_w_R`）：
   ```python
   new_xyz, new_rot = interpolate_points_w_R(
       fg_query_pts, fg_query_rot, init_world, disp, top_k_index)
   ```
   `fg_query_pts = gaussians._xyz[sim_mask_in_raw_gaussian]`（原始世界位置，缓存）。
4. 分支：
   - **显示全部**：`gaussians._xyz[sim_mask_in_raw_gaussian] = new_xyz`；`gaussians._rotation[...] = new_rot`；`render_gaussian(cam, gaussians, pipe, bg)`。
   - **Foreground Only**：用预构造的 `fg_gaussians = gaussians.apply_mask(sim_mask_in_raw_gaussian)`（**init 时构造一次**），每帧 `fg_gaussians._xyz = new_xyz`、`fg_gaussians._rotation = new_rot`；`render_gaussian(cam, fg_gaussians, pipe, bg_black)`。
5. `img = render["render"]` → `[3,H,W] float` → `uint8 [H,W,3]`。

> `apply_mask` 返回新 `GaussianModel`，每帧调会拷贝全部属性，开销大；故 **init 期构造一次**，主循环只更新 `_xyz/_rotation`。

---

## 14. 绿色射线箭头绘制（复用 render_arrow_in_screen）

```python
if state.dragging:
    two_pts = torch.stack([state.grab_center_world,
                           state.grab_center_world + state.drag_offset_world], dim=0)
    arrow_2d = render_arrow_in_screen(cam, two_pts).cpu().numpy()   # [2,2] xy 像素
    start = arrow_2d[0]; vec = arrow_2d[1] - arrow_2d[0]
    vec = vec / (np.linalg.norm(vec) + 1e-9)
    length_px = max(20, np.linalg.norm(arrow_2d[1]-arrow_2d[0]))     # 用真实投影长度
    end = start + vec * length_px
    cv2.circle(img, tuple(start.astype(int)), 8, (0, 255, 0), -1)
    cv2.arrowedLine(img, tuple(start.astype(int)), tuple(end.astype(int)),
                    (0, 255, 0), 4, tipLength=0.3)
```
- 颜色 `(0,255,0)` = 绿（BGR）。原 demo 用黄 `(0,255,255)`，仅改颜色。
- 箭头长度用 3D→2D 实际投影长度，自然反映拖拽距离（拖得远，箭头长）。

---

## 15. 关键参数与默认值（实测校准）

| 参数 | 默认 | 说明 |
|---|---|---|
| `gui_substeps` | **256** | 每帧 MPM 子步数。CFL：`dt<2*dx/c`，carnation `c≈32.7`、`dx=1/64`，实测 **sub<128 指数爆炸→NaN**（sub=32 首帧即 NaN）；256（dt=1.3e-4）稳定。原离线 demo 768 |
| `frame_dt` | 1/30 | 逻辑帧时 |
| `release_damping` | **0.95（每帧）** | 释放时「每帧」网格速度衰减；内部转 `^(1/gui_substeps)` 每 substep。直接用 per-substep 0.96 在 256 substep 下 `0.96^256≈0` 会过阻尼冻结 |
| `idle_damping` | 1.1 | 空闲时关阻尼 |
| `grab_radius_world` | **AABB 对角线 × 2%** | 抓取球半径。5% 抓 ~1700 粒子→整体刚体平移无弹性回复；2% 抓 ~200 粒子→局部变形，释放后可见震荡回弹（实测 0.087→peak 0.145→0.021） |
| `grab_hit_threshold` | AABB 对角线 × 2% | 射线命中阈值，超过判未中 |
| `settle_v_threshold` | 1e-3 (sim) | 速度低于此判收敛 |
| `bg_color_full` | 白 [1,1,1] | 全景背景 |
| `bg_color_fg` | 黑 [0,0,0] | 前景-only 背景 |
| `wp.config.mode` | release | GUI 必改 |
| `wp.config.verify_cuda` | False | GUI 必改 |
| `start_velocity` | 0 | 从静止开始（不加载预训练 velo_fields） |
| `youngs` | `init_youngs` (均匀) | 均匀杨氏模量。**预优化 sim_fields 材质（逐粒子 youngs，max 1.06e8, c=230）需 768 substep 才稳，交互太慢，故 GUI 用均匀材质；代价是回复力偏弱但仍可见** |
| `poisson` | 0.3 | — |
| 冻结粒子硬复位 | 每 substep | torch 布尔赋值钉死冻结粒子在静止构型（见 §16.11） |

> `configs/carnation.py` 可选新增 `gui_cfg = {...}` 字段，`GUIApp` 读取；不修改现有字段以兼容原 demo。

---

## 16. 边界情况与风险

1. **速度单位换算漏除 `scale`**：会导致拖拽幅度差 ~`scale` 倍。§5/§10 已强调，写单测断言 `sim_v == world_v/scale`。
2. **`wp.config` debug 模式**：忘改 release → 帧率个位数，无法拖动。§12 已列。
3. **CFL 失稳**：`gui_substeps=32` 可能使 `v*dt > dx` 爆炸。缓解：抓取速度限幅；`substep_size` 过小则粒子不动。提供 `--gui_substeps` CLI 调参。文档标注「优先功能，稳定性用户自负」。
4. **`apply_mask` 顺序**：需确认返回模型的粒子顺序与 `sim_mask_in_raw_gaussian` 的 `True` 顺序一致（即 `fg_gaussians._xyz` 对应 `gaussians._xyz[mask]`）。init 期加断言比对前几个点。
5. **抓到背面粒子**：用「到射线距离最近」+ 深度取较小者；可加「最浅深度优先」。
6. **右键菜单抢占**：cv2 右键可能触发系统菜单；用 `cv2.setMouseCallback` 的事件 `EVENT_RBUTTONDOWN/UP`，并在窗口上 `cv2.getWindowProperty` 保持焦点。
7. **多线程**：MPM 步进与 GUI 渲染同线程串行，避免 warp/torch 跨线程问题。性能后续再拆。
8. **`particle_v` 修改器累积**：每帧清空 list，否则 `enforce_*` 重复挂载导致速度被多次覆盖（虽然结果相同，但 list 膨胀）。
9. **回归原位偏差**：jelly 弹性下应回归；若漂移，可加 `R` 强制复位兜底。
10. **前景-only 下绿色箭头**：箭头基于 3D 抓取点投影，与是否前景-only 无关，仍正确显示。
11. **冻结粒子漂移（已修）**：原始 `enforce_grid_velocity_by_mask` 只在网格层零速度，freeze/free 边界处的冻结粒子仍会漂移（实测首帧 ~0.054 sim ≈ 0.15 world，茎部明显抖动）。**修复**：每 substep 末用 `wp.to_torch` 共享内存视图 + torch 布尔赋值把冻结粒子 `x` 钉回静止构型、`v` 清零。不自写 warp kernel——warp 0.10.1 codegen 无法解析「裸 `wp.array` 参数在 `if` 里索引」（报 `'str' object has no attribute '__module__'`），官方 `enforce_*` 用 struct 字段 + `==1` 才可编译。
12. **CFL 阈值（实测）**：carnation 均匀材质 `c≈32.7`，`sub<128` 指数爆炸（sub=32 首帧 NaN，sub=64 亦 NaN），`sub≥128` 稳定。默认 256 留余量。预优化 sim_fields 材质有 `c_max≈230` 的硬粒子，需 768 substep 才稳（交互太慢，故 GUI 用均匀材质）。
13. **相机 forward 约定（已修）**：`cam.R` 是 COLMAP C2W（Y 下、Z 前），`forward=+R[:,2]`、`up=-R[:,1]`，**不是** OpenGL 的 `-R[:,2]`。`screen_to_ray` 用 `R@dir_cam`（Z=+1）天然正确；但 `camera_basis` 返回值与 §8 文档原写的 OpenGL 符号相反，会导致拖拽垂直反转 + 深度判据取反。已统一为 COLMAP。**`screen_to_ray` 的 dir_cam[1] 也曾有 OpenGL 残留的负号**（`-(py-cy)/fy`），COLMAP 下像素 y 与相机 Y 同向（都向下）应取正 `+(py-cy)/fy`；负号使射线竖直翻转、偏离点击点 0.07–0.32 world，抓取几乎必 miss。修正后射线-粒子距离 ≤0.0008（命中阈值 0.048，60× 余量）。
14. **抓取锚点（已修）**：速度 BC 应以「被点击粒子」为锚点计算 `sim_v`（`target - cur_pick`），而非抓取球均值——球心与点击点在 carnation 偏移 ~0.05 world，用球心会导致 2× 跟随滞后。
15. **释放阻尼单位（已修）**：`release_damping` 必须是「每帧」系数并 `^(1/gui_substeps)` 转 per-substep；直接用 per-substep 0.96 在 256 substep 下 `0.96^256≈0` 过阻尼，花朵冻结在变形位不回弹。

---

## 17. 实施里程碑（分步，建议按序）

### M1：轻量启动 + 静态渲染（打通骨架）
- `GUIApp.__init__`：去掉 accelerate/wandb，直连 `cuda:0`；复用 `setup_render`、`init_trainable_params`、`setup_simulation_gui`（release 模式）。
- **资源加载（详见 §19）**：按 §19.2 顺序加载 carnation 的 3 个 PLY（`point_cloud.ply` 经 `setup_render`、`clean_object_points.ply` 经 `setup_render`、`moving_part_points.ply` 经 `setup_simulation`）+ `sim_fields.pt`（`setup_simulation` 后调 `self.load(checkpoint_dir)`）。`velo_fields.pt` 不加载。
- 主循环：不推进 MPM，每帧渲染初始静止画面 + 画布按钮 + 底栏。
- 验收：`python gui_demo.py --scene_name carnation` 弹窗显示静态康乃馨，按钮可点。

### M2：Foreground Only 切换
- init 期构造 `fg_gaussians = apply_mask(sim_mask_in_raw_gaussian)`。
- 按钮/F 键切换两条渲染分支；断言粒子顺序。
- 验收：切换无明显错位，背景干净。

### M3：MPM 实时步进 + 复位
- 主循环推进 `gui_substeps`；`R` 键复位 `particle_x→init`、`particle_v→0`。
- 验收：给一个初始小速度，看到物体动一下后静止；`R` 复位。

### M4：抓取 + 拖拽变形 + 绿色箭头
- `P` 模式、右键射线选点、`grab_mask`、kinematic 速度 BC（含 `/scale` 换算）。
- 绿色箭头绘制。
- 验收：按 P、右键拖动，物体跟随变形，箭头方向/长度随鼠标变。

### M5：释放后阻尼震荡 + 回归
- 松开清 BC、开 `grid_v_damping_scale=0.96`、收敛判据回 IDLE。
- 验收：松手后可见衰减震荡并回归原位；`R` 兜底。

### M6：打磨与参数化
- CLI 参数（`--gui_substeps --release_damping --grab_radius`）、底栏状态、异常处理、文档更新。

---

## 18. 验收标准

- [ ] `python gui_demo.py --scene_name carnation` 可启动 GUI 窗口。
- [ ] `Foreground Only` 按钮切换全景/前景，渲染正确。
- [ ] `P` 进入拉拽模式；右键拖动可变形区域时，绿色箭头实时跟随，物体随鼠标变形。
- [ ] 松开右键后物体做阻尼震荡并衰减回归原位。
- [ ] `R` 复位、`Esc` 退出正常。
- [ ] 复用了 §3 清单中的函数，未改动其签名。

---

## 19. 初始化资源加载：3 个 PLY 文件与 sim_fields.pt

> 本节补充 M1（§17）中缺失的「资源加载」细节。原文档只说「复用 `setup_render` / `setup_simulation`」，但**没有说明 carnation 场景的 3 个 PLY 文件分别由哪个函数加载、以及 `sim_fields.pt` 何时/如何载入**。顺序错则要么渲染空白、要么物理参数退化为均匀值。

### 19.1 资源清单（carnation 场景实测）

数据目录 `data/physics_dreamer/carnations/`（即 `demo_cfg["dataset_dir"]`）下恰好 **3 个 PLY**：

| PLY 文件 | 角色 | 加载入口（复用，不改动签名） | 产物（被后续步骤使用） |
|---|---|---|---|
| `point_cloud.ply` | 全部 3D 高斯（渲染用，~百万级） | `setup_render` → `gaussians.load_ply(gaussian_path)` (`demo.py:546`) | `render_params.gaussians`（`GaussianModel`） |
| `clean_object_points.ply` | 前景（可变形）点云 | `setup_render` → `pcu.load_mesh_v(clean_points_path)` (`demo.py:576`) | `clean_xyzs` + `sim_mask_in_raw_gaussian`（布尔 `[N_gauss]`，前景掩码） |
| `moving_part_points.ply` | 运动部件点（冻结/BC 分割） | `setup_simulation` → `pcu.load_mesh_v(moving_pts_path)` (`demo.py:363`) | `freeze_mask`（布尔 `[N_particles]`）+ `grid_freeze_mask` |

> **关于 `internal_filled_points.ply`**：`setup_simulation` 中是**可选**的（`if os.path.exists`，`demo.py:227`）。carnation 场景**不含**该文件，故 `self.fill_xyzs=None`、`render_mask` 全 True。GUI 复用时沿用原逻辑即可，无需特殊处理。因此 carnation 场景实际只有 **3 个 PLY**。

模型目录 `models/physdreamer/carnations/model/`（即 `demo_cfg["model_path"]`，作为 `checkpoint_dir`）下：

| `.pt` 文件 | 角色 | 是否加载 | 原因 |
|---|---|---|---|
| `sim_fields.pt` | 预优化材料场（逐粒子杨氏模量扰动） | **必须加载** | 否则材质退化为均匀 `init_youngs`，手感与原 demo 不符（§19.4） |
| `velo_fields.pt` | 预优化速度场（初始形变速度） | **不加载** | GUI `start_velocity=0`（§15），从静止起拖拽，不读预训练初始速度 |

### 19.2 加载顺序（GUIApp.__init__ 必须遵守）

资源之间存在依赖，顺序错则报错或语义错：

```
1. setup_render(gaussian_path = dataset_dir/point_cloud.ply)
   ├─ gaussians.load_ply(...)                          ← 需要 point_cloud.ply
   └─ pcu.load_mesh_v(clean_object_points.ply)         ← 需要 clean_object_points.ply
        → clean_xyzs → sim_mask_in_raw_gaussian
        （sim_mask 被 setup_simulation 使用，故必须先于 setup_simulation）

2. init_trainable_params() → E_nu_list = [young, poisson]
   （young = init_youngs 来自 config；sim_fields 加载后会在此基础上加扰动，§19.4）

3. setup_simulation(dataset_dir, grid_size)   ← release 模式覆盖见 §12
   ├─ 用 self.sim_mask_in_raw_gaussian 取 sim_xyzs          ← 依赖步骤 1
   ├─ pcu.load_mesh_v(moving_part_points.ply) → freeze_mask  ← 需要 moving_part_points.ply
   ├─ create_spatial_fields(...) → sim_fields   （zero_init=True，此刻输出全 0）
   └─ create_spatial_fields(...) → velo_fields  （zero_init，GUI 不用其权重）

4. load(checkpoint_dir = demo_cfg["model_path"])   ← 必须在 setup_simulation 之后！
   └─ sim_fields.load_state_dict(torch.load(model_dir/sim_fields.pt))
      （原 Trainer.load 同时加载 velo_fields.pt，加载后不用即可，零侵入）
```

**关键依赖**：`sim_fields.pt` 的 state_dict shape 必须与 `setup_simulation` 里 `create_spatial_fields` 构造的 `TriplaneFields` 一致（`sim_res=24`、`feat_dim=32`、`output_dim=1`、`aabb=sim_aabb`，见 `local_utils.py:42` 与 `demo.py:414`）。因此 **`load` 必须在 `setup_simulation` 之后调用**——原 `Trainer.__init__` 正是这个顺序（`demo.py:171` 先 `setup_simulation`，`demo.py:176` 后 `load`）。GUIApp 复用同一顺序（`gui_demo.py` 已按此实现：先 `setup_simulation` 再 `self.load(cp)`）。

### 19.3 复用实现（不修改原文件）

原 `Trainer.load`（`demo.py:508`）同时加载 `velo_fields` 与 `sim_fields`。GUI 不需要 velo_fields，但**直接复用 `load` 也无妨**（velo_fields.pt 存在，加载后不读即可，零侵入）。两种做法：

- **做法 A（推荐，零侵入）**：GUIApp 直接 `self.load(checkpoint_dir)`，复用原方法。
- **做法 B（最小化，仅加载 sim_fields）**：在 `gui_utils.py` 新增轻量函数：
  ```python
  def load_sim_fields(sim_fields, checkpoint_dir):
      path = os.path.join(checkpoint_dir, "sim_fields.pt")
      assert os.path.exists(path), f"missing {path}"
      sim_fields.load_state_dict(torch.load(path, map_location="cuda"))
      print("=> loaded sim_fields from", path)
  ```

### 19.4 加载后如何生效（材料参数链路）

`sim_fields.pt` 之所以重要，是因为它**逐粒子调制杨氏模量**。原 `get_material_params`（`demo.py:480`）：

```python
sim_params = self.sim_fields(query_pts) * 1000          # query_pts = particle_init_position（sim 空间）
youngs_modulus = self.young_modulus + sim_params[..., 0] # self.young_modulus = init_youngs 均匀
youngs_modulus = torch.clamp(youngs_modulus, 1.0, 5e8)
```

- **未加载 `sim_fields.pt`** ⇒ `sim_fields` 因 `zero_init=True` 输出 0 ⇒ `youngs` 退化为均匀 `init_youngs`（carnation = 2140628.25）。物体仍可变形，但材质均匀，手感与原 demo 不符。
- **加载后** ⇒ `sim_params` 非零，逐粒子杨氏模量恢复预优化分布。

GUI 主循环每帧推进 MPM 前，可调用 `get_material_params` → `set_E_nu_from_torch` → `prepare_mu_lam` 重挂材料（与原 `demo()` 步骤一致，`demo.py:694-697`）。**只在初始化时挂一次** 也能交互（GUI 用均匀/预优化材料均可），但若要复刻原 demo 手感，应在每次 `reset`/`continue_from_torch` 后按原流程重挂。

### 19.5 路径解析备忘

- `dataset_dir`：来自 `configs/carnation.py` 的 `dataset_dir`（`"../../data/physics_dreamer/carnations/"`），相对 `projects/inference/`。
- `gaussian_path = os.path.join(dataset_dir, "point_cloud.ply")`（`demo.py:137`）。
- `clean_object_points.ply` / `moving_part_points.ply` / `internal_filled_points.ply` 均为 `os.path.join(dataset_dir, <name>)`。
- `checkpoint_dir = demo_cfg["model_path"] = model_list[0]`（`"../../models/physdreamer/carnations/model"`，是**目录**，非文件）。
- `sim_fields.pt` 路径 = `os.path.join(checkpoint_dir, "sim_fields.pt")`（`demo.py:515`）。

---

## 附录 A：主循环伪代码

```python
@torch.no_grad()
def run(self):
    prev_state = self.mpm_state
    while True:
        t0 = time()
        self.handle_events()              # 鼠标/键盘 → InteractionState

        if state.dragging:
            self.apply_grab_velocity_bc(prev_state)      # §10
        elif state.releasing:
            self.mpm_model.grid_v_damping_scale = self.release_damping
        else:
            self.mpm_model.grid_v_damping_scale = self.idle_damping

        # 推进 MPM
        for _ in range(self.gui_substeps):
            nxt = prev_state.partial_clone(requires_grad=False)
            self.mpm_solver.p2g2p_differentiable(self.mpm_model, prev_state, nxt,
                                                 self.substep_size, self.device)
            prev_state = nxt
        self.mpm_state = prev_state

        if state.releasing and self.settled(prev_state):
            state.releasing = False; state.to_idle()

        img = self.render_frame(prev_state, fg_only=state.fg_only)   # §13
        if state.dragging:
            img = self.draw_green_arrow(img)                         # §14
        img = self.draw_button_and_status(img)
        cv2.imshow("PhysDreamer GUI", img)
        if cv2.waitKeyEx(1) == 27: break
```

---

## 附录 B：复用函数签名速查

```python
# physdreamer.gaussian_3d.gaussian_renderer.render
render_gaussian(viewpoint_camera, pc, pipe, bg_color,
                scaling_modifier=1.0, override_color=None, cov3D_precomp=None) -> {"render": [3,H,W]}
render_arrow_in_screen(viewpoint_camera, points_3d:[N,3]) -> [N,2] xy-pixel

# projects/inference/local_utils
interpolate_points_w_R(query_points, query_rotation, drive_origin_pts,
                       drive_displacement, top_k_index) -> (new_xyz, new_rotation)
find_far_points(xyzs, selected_points, thres) -> mask[int]  (1=far)

# physdreamer.warp_mpm.mpm_solver_diff.MPMWARPDiff
p2g2p_differentiable(mpm_model, mpm_state, next_state, dt, device)
enforce_particle_velocity_by_mask(mpm_state, selection_mask[int], velocity[3],
                                  start_time, end_time)

# physdreamer.warp_mpm.mpm_data_structure.MPMStateStruct
continue_from_torch(tensor_x, tensor_velocity, tensor_F, tensor_C, device, requires_grad)
partial_clone(device, requires_grad) -> new_state

# physdreamer.gaussian_3d.scene.gaussian_model.GaussianModel
apply_mask(mask) -> GaussianModel          # 仅前景
properties: _xyz, _rotation, get_covariance()

# physdreamer.data.cameras.Camera
.R (C2W 3x3) .camera_center .FoVx .FoVy .image_width .image_height
fov2focal(fov, pixels) -> focal
```

---

**下一步**：评审本文档 → 确认 GUI 框架（cv2）与参数默认值 → 进入 M1 实现。
