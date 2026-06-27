"""PhysDreamer 交互式 GUI Demo。

基于 projects/inference/demo.py 的 Trainer（实为推理类），继承并重写 __init__，
跳过 accelerate / wandb 重型启动，复用 setup_render / setup_simulation / init_trainable_params，
在主循环间持久化 MPM 状态对象，每帧推进一次。

运行（在 projects/inference 目录下）：
    conda activate py312
    python gui_demo.py --scene_name carnation

控件：
    P            切换 Pull（拉拽）模式
    鼠标右键     Pull 模式下在可变形区域按下并拖动 → 抓取变形，绿色箭头指示方向/距离
    松开右键     释放 → 阻尼震荡衰减回归原位
    鼠标左键     点击左上角按钮切换 Foreground Only
    F            等价按钮：切换 Foreground Only
    C            切换相机视角
    R            复位到静止
    Esc          退出
"""

from __future__ import annotations

import os
import sys
import argparse
import time

import numpy as np
import torch

import warp as wp

# 把 repo root 与本目录加入 sys.path（physdreamer 是无 __init__.py 的命名空间包，
# editable 安装在子目录下解析失败，必须显式把 repo root 放到路径最前）。
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (_HERE, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# 保证能 import local_utils / config_demo（与 demo.py 同目录运行）
from local_utils import (
    create_spatial_fields,  # noqa: F401  保留以备扩展
    interpolate_points_w_R,
    downsample_with_kmeans_gpu_with_chunk,  # noqa: F401
)
from physdreamer.gaussian_3d.gaussian_renderer.render import (
    render_gaussian,
    render_arrow_in_screen,
)
from physdreamer.data.cameras import Camera  # noqa: F401
from config_demo import DemoParams

from demo import Trainer, parse_args as _demo_parse_args, create_dataset

from gui_utils import (
    screen_to_ray,
    drag_offset_world,
    nearest_particle_to_ray,
    CanvasButton,
    InteractionState,
)


# --------------------------------------------------------------------------------------
# 冻结粒子硬复位 & 拖拽 kinematic 速度 BC 的实现说明
#
# 不自写 warp kernel：warp 0.10.1 的 codegen 无法解析「裸 wp.array 参数在 if 条件里
# 索引」（如 `if mask[p] >= 1:`，报 'str' object has no attribute '__module__'）。
# 官方 enforce_particle_velocity_by_mask 用的是 struct 字段 + `== 1`，可编译。
# 故：
#   - 拖拽速度 BC：复用 MPMWARPDiff.enforce_particle_velocity_by_mask（plan §10）。
#   - 冻结粒子复位：用 wp.to_torch 共享内存视图 + torch 布尔赋值（同 CUDA 默认流，可见）。
# --------------------------------------------------------------------------------------


class _FakeAccelerator:
    """轻量替代 accelerate.Accelerator，仅提供 setup_simulation / init_trainable_params 用到的字段。"""

    def __init__(self, device: str = "cuda:0", process_index: int = 0):
        self.device = torch.device(device)
        self.process_index = process_index


class GUIApp(Trainer):
    """继承 Trainer（推理类），重写初始化以去掉 accelerate/wandb，并附加 GUI 实时循环。"""

    def __init__(self, args):
        self.args = args
        self.accelerator = _FakeAccelerator(device="cuda:0", process_index=0)

        # ---- 复用 demo_cfg / dataset / setup_render / setup_simulation ----
        demo_cfg = DemoParams(args.scene_name).get_cfg(
            args.demo_name,
            args.model_id,
            args.eval_ys,
            args.force_id,
            args.force_mag,
            args.velo_scaling,
            args.point_id,
            args.cam_id,
            args.apply_force,
        )
        self.args.dataset_dir = demo_cfg["dataset_dir"]
        self.demo_cfg = demo_cfg

        dataset, test_dataset = create_dataset(args)
        self.dataset = dataset
        self.test_dataset = test_dataset
        dataset_dir = test_dataset.data_dir

        gaussian_path = os.path.join(dataset_dir, "point_cloud.ply")
        self.setup_render(args, gaussian_path, white_background=True)

        self.args.substep = demo_cfg["substep"]
        self.args.grid_size = demo_cfg["grid_size"]
        self.args.checkpoint_path = demo_cfg["model_path"]
        self.num_frames = int(args.num_frames)

        self.device = "cuda:0"

        E_nu_list = self.init_trainable_params()
        for p in E_nu_list:
            p.requires_grad = False
        self.E_nu_list = E_nu_list

        # release 模式：原 setup_simulation 把 wp.config.mode 置为 "debug" + verify_cuda=True，
        #   会让 p2g2p 在主循环里极慢。先设 release，调用 setup（其中再被设回 debug 跑一次性 setup kernel），
        #   调完再恢复 release，确保主循环 p2g2p 首次编译/启动走 release 路径。
        wp.config.mode = "release"
        wp.config.verify_cuda = False
        self.setup_simulation(dataset_dir, grid_size=args.grid_size)
        wp.config.mode = "release"
        wp.config.verify_cuda = False

        cp = args.checkpoint_path
        if cp == "None" or cp is None:
            cp = None
        if cp is not None:
            self.load(cp)

        # ---- GUI 专属初始化 ----
        self._gui_init()

    # ----------------------------------------------------------------------------------
    # GUI 初始化
    # ----------------------------------------------------------------------------------

    def _gui_init(self):
        self.gui_substeps = self.args.gui_substeps
        self.frame_dt = 1.0 / 30.0
        self.substep_size = self.frame_dt / self.gui_substeps
        # 释放阻尼：CLI 给的是「每帧」目标衰减（如 0.95 = 每帧速度×0.95），
        # 转成每 substep 系数，避免 256 substep 下直接用 0.96 导致 0.96^256≈0 过阻尼冻结。
        self.release_damping = self.args.release_damping ** (1.0 / self.gui_substeps)
        self.idle_damping = 1.1  # >1.0 ⇒ 关阻尼

        # 相机列表
        self.cam_list = self.test_dataset.camera_list
        self.cam_id = 0
        self._set_cam(self.cam_id)

        # 前景-only 高斯模型（一次性构造，主循环只更新 _xyz/_rotation）
        self.fg_gaussians = self.render_params.gaussians.apply_mask(
            self.sim_mask_in_raw_gaussian
        )
        self.fg_bg_color = torch.zeros(3, dtype=torch.float32, device=self.device)

        # 缓存：前景高斯原始世界坐标 / 旋转
        g = self.render_params.gaussians
        self.fg_query_pts = g._xyz[self.sim_mask_in_raw_gaussian].detach().clone()
        self.fg_query_rot = g._rotation[self.sim_mask_in_raw_gaussian].detach().clone()

        # sim 粒子静止世界坐标
        self.init_world = (
            self.particle_init_position * self.scale - self.shift
        ).detach().clone()

        # AABB 对角线 → 抓取半径/命中阈值
        aabb_min = self.init_world.min(dim=0).values
        aabb_max = self.init_world.max(dim=0).values
        self.aabb_diag = float(torch.norm(aabb_max - aabb_min))
        # 抓取球半径取 AABB 对角线的 2%（默认 5% 会抓 ~1700 粒子，导致整体刚体平移、
        # 几乎无弹性回复；2% 抓 ~200 粒子，变形更局部，释放后有可见弹性回弹）。
        self.grab_radius = self.aabb_diag * 0.02
        self.grab_hit_thres = self.aabb_diag * 0.02

        # 抓取候选 = 非冻结粒子
        self.candidate_mask = torch.logical_not(self.freeze_mask).bool()
        # 冻结粒子的静止位置（sim 空间），用于每步硬复位（torch 布尔赋值）
        self.freeze_init_x = self.particle_init_position.detach().clone()

        # 交互状态
        self.state = InteractionState()

        # 复位到静止
        self._reset_mpm_to_rest()

        # 画布按钮
        self.btn_fg = CanvasButton(
            10, 10, 240, 40,
            lambda: f"Foreground Only [{'ON' if self.state.fg_only else 'OFF'}]",
        )

        self._fps_t0 = time.time()
        self._fps_n = 0
        self._fps = 0.0

    def _set_cam(self, cam_id: int):
        self.cam_id = cam_id % len(self.cam_list)
        self.cam = self.cam_list[self.cam_id]
        self.cam_center_np = np.asarray(
            self.cam.camera_center.detach().cpu().numpy(), dtype=np.float64
        )

    # ----------------------------------------------------------------------------------
    # MPM 状态管理
    # ----------------------------------------------------------------------------------

    def _reset_mpm_to_rest(self):
        """把 mpm_state 复位到静止（init 位置、零速度、F=I、C=0）。"""
        init_xyzs = self.particle_init_position.clone()
        zero_v = torch.zeros_like(init_xyzs)
        I = torch.eye(3, dtype=torch.float32, device=init_xyzs.device)
        F = torch.repeat_interleave(I[None, ...], init_xyzs.shape[0], dim=0)
        C = torch.zeros_like(F)
        self.mpm_state.continue_from_torch(
            init_xyzs, zero_v, F, C, device=self.device, requires_grad=False
        )
        self.mpm_solver.time = 0.0
        # 清空粒子速度修饰器（grab kinematic BC 通过此 list 挂载）
        self.mpm_solver.particle_velocity_modifiers = []
        self.mpm_solver.particle_velocity_modifier_params = []
        self.mpm_model.grid_v_damping_scale = self.idle_damping
        self.prev_state = self.mpm_state

    def _settled(self) -> bool:
        """释放阶段收敛判据：粒子最大速度幅值低于阈值。"""
        v = wp.to_torch(self.prev_state.particle_v)
        if v is None:
            return False
        # 只看非冻结粒子的速度
        max_v = float(v[self.candidate_mask].abs().max().item()) if self.candidate_mask.any() else 0.0
        return max_v < 1e-3

    # ----------------------------------------------------------------------------------
    # 主循环
    # ----------------------------------------------------------------------------------

    @torch.no_grad()
    def run(self):
        win = "PhysDreamer GUI"
        cv2_win_init = False
        try:
            import cv2  # 局部 import，避免模块加载期依赖
        except ImportError as e:
            raise RuntimeError("需要 opencv-python：pip install opencv-python") from e

        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win, self._make_mouse_cb())

        print("GUI 启动。控件：P=拉拽模式, 右键拖拽, F=前景切换, C=换相机, R=复位, Esc=退出")
        while True:
            key = cv2.waitKeyEx(1)
            if self._handle_key(key):
                break

            self._step()
            img = self._render_frame()
            if self.state.dragging:
                img = self._draw_green_arrow(img)
            img = self._draw_hud(img)
            cv2.imshow(win, img)

            self._fps_n += 1
            t = time.time()
            if t - self._fps_t0 > 1.0:
                self._fps = self._fps_n / (t - self._fps_t0)
                self._fps_t0 = t
                self._fps_n = 0

        cv2.destroyAllWindows()

    def _step(self):
        st = self.state
        # 阻尼设置
        if st.releasing:
            self.mpm_model.grid_v_damping_scale = self.release_damping
        else:
            self.mpm_model.grid_v_damping_scale = self.idle_damping

        # 拖拽 kinematic 速度 BC：每帧重挂（作用于本帧全部 substep）
        # 复用 enforce_particle_velocity_by_mask（plan §10），避免自写 kernel 的 warp 兼容问题。
        if st.dragging and st.grab_mask is not None:
            self._apply_grab_velocity()  # 计算 self._grab_sim_v（sim 空间速度，list[3]）
            self.mpm_solver.particle_velocity_modifiers = []
            self.mpm_solver.particle_velocity_modifier_params = []
            grab_mask_int = st.grab_mask.to(torch.int32).contiguous()
            self.mpm_solver.enforce_particle_velocity_by_mask(
                self.prev_state,
                grab_mask_int,
                self._grab_sim_v,
                self.mpm_solver.time,
                self.mpm_solver.time + self.frame_dt,
            )

        for _ in range(self.gui_substeps):
            nxt = self.prev_state.partial_clone(requires_grad=False)
            self.mpm_solver.p2g2p_differentiable(
                self.mpm_model, self.prev_state, nxt, self.substep_size, self.device
            )
            # 硬复位冻结粒子：钉死在静止构型、速度清零，防止网格 BC 边界处漂移。
            # wp.to_torch 返回共享内存视图（同 CUDA 默认流，torch 写入对后续 wp.launch 可见）。
            nxt_x = wp.to_torch(nxt.particle_x)
            nxt_v = wp.to_torch(nxt.particle_v)
            nxt_x[self.freeze_mask] = self.freeze_init_x[self.freeze_mask]
            nxt_v[self.freeze_mask] = 0.0
            self.prev_state = nxt
        self.mpm_state = self.prev_state

        if st.releasing and self._settled():
            st.releasing = False
            st.pull_mode = False
            self.mpm_model.grid_v_damping_scale = self.idle_damping

    def _apply_grab_velocity(self):
        """计算抓取粒子的 sim 空间速度（单 vec3，整球统一），存入 self._grab_sim_v。

        以「被点击的粒子」为锚点计算速度（而非抓取球均值），避免球心与点击点
        偏移导致的 2× 跟随滞后（carnation 实测球心偏点击点 ~0.05 world）。
        sim_v = world_v / scale（§5 关键换算）。world_v = (target - cur_pick)/frame_dt。
        """
        st = self.state
        cur_world = wp.to_torch(self.prev_state.particle_x) * self.scale - self.shift
        cur_pick = cur_world[st.grab_idx]
        target_world = torch.from_numpy(
            (st.grab_center_press_world + st.drag_offset_world).astype(np.float32)
        ).to(self.device)
        world_v = (target_world - cur_pick) / self.frame_dt
        sim_v = (world_v / self.scale).detach()  # [3]
        self._grab_sim_v = [float(sim_v[0].item()),
                            float(sim_v[1].item()),
                            float(sim_v[2].item())]

    # ----------------------------------------------------------------------------------
    # 渲染
    # ----------------------------------------------------------------------------------

    def _render_frame(self) -> np.ndarray:
        cur_world = wp.to_torch(self.prev_state.particle_x) * self.scale - self.shift
        disp = cur_world - self.init_world
        new_xyz, new_rot = interpolate_points_w_R(
            self.fg_query_pts, self.fg_query_rot, self.init_world, disp, self.top_k_index
        )

        if self.state.fg_only:
            self.fg_gaussians._xyz = new_xyz
            self.fg_gaussians._rotation = new_rot
            img = render_gaussian(
                self.cam, self.fg_gaussians, self.render_params.render_pipe, self.fg_bg_color
            )["render"]
        else:
            g = self.render_params.gaussians
            old_xyz = g._xyz.clone()
            old_rot = g._rotation.clone()
            g._xyz[self.sim_mask_in_raw_gaussian] = new_xyz
            g._rotation[self.sim_mask_in_raw_gaussian] = new_rot
            img = render_gaussian(
                self.cam, g, self.render_params.render_pipe, self.render_params.bg_color
            )["render"]
            g._xyz = old_xyz
            g._rotation = old_rot

        # [3,H,W] RGB float → [H,W,3] BGR uint8
        img = img.detach().cpu().numpy()
        img = np.clip(img * 255, 0, 255).astype(np.uint8).transpose(1, 2, 0)
        img = img[..., ::-1].copy()
        return img

    def _draw_green_arrow(self, img: np.ndarray) -> np.ndarray:
        st = self.state
        cur_world = wp.to_torch(self.prev_state.particle_x) * self.scale - self.shift
        cur_pick = cur_world[st.grab_idx].detach().cpu().numpy().astype(np.float64)
        end_world = st.grab_center_press_world + st.drag_offset_world
        two_pts = torch.from_numpy(
            np.stack([cur_pick, end_world]).astype(np.float32)
        ).to(self.device)
        arrow2d = render_arrow_in_screen(self.cam, two_pts).detach().cpu().numpy()  # [2,2] xy
        s = arrow2d[0]
        e = arrow2d[1]
        vec = e - s
        n = np.linalg.norm(vec)
        if n < 1.0:
            return img
        length = max(20.0, n)
        e2 = s + vec / n * length
        cv2_module = sys.modules.get("cv2")
        cv2_module.circle(img, (int(s[0]), int(s[1])), 8, (0, 255, 0), -1)
        cv2_module.arrowedLine(
            img,
            (int(s[0]), int(s[1])),
            (int(e2[0]), int(e2[1])),
            (0, 255, 0),
            4,
            tipLength=0.3,
        )
        return img

    def _draw_hud(self, img: np.ndarray) -> np.ndarray:
        import cv2
        st = self.state
        self.btn_fg.draw(img)
        status = (
            f"Pull:[{'ON' if st.pull_mode else 'OFF'}] "
            f"Drag:[{'YES' if st.dragging else 'NO'}] "
            f"Release:[{'YES' if st.releasing else 'NO'}] "
            f"FG:[{'ON' if st.fg_only else 'OFF'}] "
            f"FPS:{self._fps:4.1f} sub:{self.gui_substeps}"
        )
        cv2.putText(img, status, (10, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (40, 200, 40), 1, cv2.LINE_AA)
        return img

    # ----------------------------------------------------------------------------------
    # 输入
    # ----------------------------------------------------------------------------------

    def _make_mouse_cb(self):
        def cb(event, x, y, flags, param):
            self._on_mouse(event, x, y, flags)
        return cb

    def _on_mouse(self, event, x, y, flags):
        st = self.state
        import cv2
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.btn_fg.hit(x, y):
                st.fg_only = not st.fg_only
        elif event == cv2.EVENT_RBUTTONDOWN:
            if st.pull_mode and not st.dragging:
                origin, dirw = screen_to_ray(self.cam, x, y)
                cur_world = wp.to_torch(self.prev_state.particle_x) * self.scale - self.shift
                idx, dist = nearest_particle_to_ray(
                    origin, dirw, cur_world, self.candidate_mask
                )
                if dist < self.grab_hit_thres:
                    st.grab_idx = idx
                    st.grab_center_press_world = cur_world[idx].detach().cpu().numpy().astype(np.float64).copy()
                    d = torch.norm(cur_world - cur_world[idx], dim=-1)
                    st.grab_mask = (self.candidate_mask & (d < self.grab_radius))
                    st.dragging = True
                    st.releasing = False
                    st.mouse_start = (x, y)
                    st.drag_offset_world = np.zeros(3, dtype=np.float64)
                    print(f"grab particle {idx}, mask sum {int(st.grab_mask.sum().item())}")
                else:
                    print(f"grab miss: nearest ray dist {dist:.4f} > thres {self.grab_hit_thres:.4f}")
        elif event == cv2.EVENT_RBUTTONUP:
            if st.dragging:
                st.dragging = False
                st.releasing = True
                st.grab_mask = None
                # 清空 kinematic 速度修饰器，释放为自由震荡
                self.mpm_solver.particle_velocity_modifiers = []
                self.mpm_solver.particle_velocity_modifier_params = []
                print("release → damped oscillation")
        elif event == cv2.EVENT_MOUSEMOVE:
            if st.dragging:
                dx = x - st.mouse_start[0]
                dy = y - st.mouse_start[1]
                depth = float(np.linalg.norm(st.grab_center_press_world - self.cam_center_np))
                st.drag_offset_world = drag_offset_world(self.cam, dx, dy, depth)

    def _handle_key(self, key) -> bool:
        st = self.state
        if key == 27:  # Esc
            return True
        if key < 0:
            return False
        ch = chr(key & 0xFF) if 0 <= (key & 0xFF) < 128 else ""
        ch = ch.lower()
        if ch == "p":
            st.pull_mode = not st.pull_mode
            print(f"pull_mode = {st.pull_mode}")
        elif ch == "f":
            st.fg_only = not st.fg_only
        elif ch == "r":
            self._reset_mpm_to_rest()
            st.dragging = False
            st.releasing = False
            st.pull_mode = False
            print("reset to rest")
        elif ch == "c":
            self._set_cam(self.cam_id + 1)
            print(f"camera id = {self.cam_id}")
        return False


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_name", type=str, default="carnation")
    parser.add_argument("--demo_name", type=str, default="inference_demo")
    parser.add_argument("--model_id", type=int, default=0)
    parser.add_argument("--eval_ys", type=float, default=1.0)
    parser.add_argument("--force_id", type=int, default=1)
    parser.add_argument("--force_mag", type=float, default=1.0)
    parser.add_argument("--velo_scaling", type=float, default=5.0)
    parser.add_argument("--point_id", type=int, default=0)
    parser.add_argument("--cam_id", type=int, default=0)
    parser.add_argument("--apply_force", action="store_true", default=False)

    # 渲染/场参数（与 demo.py 保持一致默认）
    parser.add_argument("--feat_dim", type=int, default=64)
    parser.add_argument("--num_decoder_layers", type=int, default=3)
    parser.add_argument("--decoder_hidden_size", type=int, default=64)
    parser.add_argument("--spatial_res", type=int, default=32)
    parser.add_argument("--zero_init", type=bool, default=True)
    parser.add_argument("--num_frames", type=str, default="14")
    parser.add_argument("--sim_res", type=int, default=8)
    parser.add_argument("--sim_output_dim", type=int, default=1)
    parser.add_argument("--downsample_scale", type=float, default=0.1)
    parser.add_argument("--top_k", type=int, default=8)
    parser.add_argument("--output_dir", type=str, default="../../output/inverse_sim")
    parser.add_argument("--seed", type=int, default=0)

    # GUI 专属参数
    parser.add_argument("--gui_substeps", type=int, default=256,
                        help="每帧 MPM 子步数。CFL 稳定性要求 dt<2*dx/c，carnation 的 "
                             "c=sqrt(E/rho)≈32.7、dx=1/64，实测 sub<128 会指数爆炸→NaN。"
                             "默认 256（dt=1.3e-4，安全余量）。原离线 demo 用 768。")
    parser.add_argument("--release_damping", type=float, default=0.95,
                        help="释放时「每帧」网格速度衰减系数（0.95=每帧×0.95）。"
                             "内部转成每 substep 系数，避免 gui_substeps 较大时过阻尼冻结。"
                             "<1.0 启用 add_damping_via_grid。")

    args, _ = parser.parse_known_args()
    return args


if __name__ == "__main__":
    args = parse_args()
    app = GUIApp(args)
    app.run()
