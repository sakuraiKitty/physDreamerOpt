"""GUI 工具函数：射线投射、拖拽向量、抓取点选择、画布按钮、交互状态。

仅依赖 numpy / torch / cv2 / warp，不修改 physdreamer 任何原文件。
坐标约定：world 空间 = sim * scale - shift（与 demo.py 一致）。
"""

from __future__ import annotations

import numpy as np
import torch
import cv2


# --------------------------------------------------------------------------------------
# 相机几何
# --------------------------------------------------------------------------------------

def fov2focal_local(fov: float, pixels: int) -> float:
    """复用 cameras.fov2focal 的实现，避免 import 链。"""
    return pixels / (2.0 * np.tan(fov / 2.0))


def camera_basis(cam) -> tuple:
    """返回 (right, up, forward, center) 世界系向量（均为真实朝向）。

    数据集加载器（multiview_dataset.py）对 blender/OpenGL 的 c2w 做了
    ``c2w[:3, 1:3] *= -1``，转换到 **COLMAP** 约定（Y 向下、Z 向前），
    且 ``R = c2w_rot``。因此：
      - right   = R[:, 0]   （相机 +X = 世界右）
      - up      = -R[:, 1]  （相机 +Y 是世界下，故世界上 = -R[:,1]）
      - forward = R[:, 2]   （相机 +Z = 世界前向，朝向场景）
    注意：旧版误用 OpenGL 约定（forward=-R[:,2]、up=R[:,1]），会导致
    拖拽垂直方向反转、深度判据符号取反。
    """
    R = np.asarray(cam.R, dtype=np.float64)  # [3,3] C2W 旋转（COLMAP）
    right = R[:, 0]
    up = -R[:, 1]
    forward = R[:, 2]
    center = cam.camera_center
    if torch.is_tensor(center):
        center = center.detach().cpu().numpy().astype(np.float64)
    else:
        center = np.asarray(center, dtype=np.float64)
    return right, up, forward, center


def screen_to_ray(cam, px: float, py: float) -> tuple:
    """像素 (px, py) → 世界射线 (origin, dir_world)。py 以图像左上角为原点（y 向下）。

    COLMAP 约定（loader 做了 c2w[:3,1:3]*=-1）：相机 +Y 向下、+Z 向前，
    像素 y 也向下，二者同向 ⇒ 相机系 y 分量 = +(py-cy)/fy（**不取负**）。
    旧版误取负（OpenGL Y-up 残留），导致射线竖直方向翻转、偏离点击点
    几厘米～几十厘米，抓取命中失败。
    """
    right, up, forward, center = camera_basis(cam)
    fx = fov2focal_local(cam.FoVx, cam.image_width)
    fy = fov2focal_local(cam.FoVy, cam.image_height)
    # 相机系方向（COLMAP Y 下，像素 y 下 ⇒ y 同向，不取负）
    dir_cam = np.array(
        [
            (px - cam.image_width * 0.5) / fx,
            (py - cam.image_height * 0.5) / fy,
            1.0,
        ],
        dtype=np.float64,
    )
    R = np.asarray(cam.R, dtype=np.float64)
    dir_world = R @ dir_cam
    dir_world = dir_world / (np.linalg.norm(dir_world) + 1e-12)
    return center, dir_world


def drag_offset_world(cam, dx_px: float, dy_px: float, depth: float) -> np.ndarray:
    """鼠标增量 (dx_px, dy_px) → 世界平移向量。

    在抓取深度 depth、垂直视线的平面上位移（像素 y 向下）：
      world_dx = cam_right * (dx_px / fx) * depth
      world_dy = -cam_up   * (dy_px / fy) * depth   (像素 y 向下 ⇒ 世界 -up = 下)
    其中 cam_up 由 camera_basis 给出真实世界上轴（= -R[:,1]，COLMAP 约定）。
    """
    right, up, forward, center = camera_basis(cam)
    fx = fov2focal_local(cam.FoVx, cam.image_width)
    fy = fov2focal_local(cam.FoVy, cam.image_height)
    wx = (dx_px / fx) * depth
    wy = (dy_px / fy) * depth
    return right * wx - up * wy


def nearest_particle_to_ray(
    origin: np.ndarray,
    dir_world: np.ndarray,
    positions_world: torch.Tensor,
    candidate_mask: torch.Tensor,
):
    """在 candidate_mask 候选粒子中，找离射线（点-线距离）最近的粒子。

    Args:
        origin: [3] np 射线起点
        dir_world: [3] np 射线方向（单位）
        positions_world: [N,3] torch 全体粒子世界坐标
        candidate_mask: [N] bool 候选掩码（通常 = ~freeze_mask）
    Returns:
        (full_index, min_distance)
    """
    cand_idx = torch.nonzero(candidate_mask, as_tuple=False).squeeze(-1)  # [K]
    cand_pos = positions_world[cand_idx]  # [K,3]
    o = torch.from_numpy(np.asarray(origin, dtype=np.float64)).to(cand_pos.device).double()
    d = torch.from_numpy(np.asarray(dir_world, dtype=np.float64)).to(cand_pos.device).double()
    rel = cand_pos.double() - o
    cross = torch.linalg.cross(rel, d.unsqueeze(0).expand_as(rel))
    dist = torch.norm(cross, dim=-1)  # [K]
    k = torch.argmin(dist)
    return int(cand_idx[k].item()), float(dist[k].item())


# --------------------------------------------------------------------------------------
# 画布按钮
# --------------------------------------------------------------------------------------

class CanvasButton:
    """OpenCV 画布上的可点击矩形按钮。"""

    def __init__(self, x: int, y: int, w: int, h: int, label_fn):
        self.rect = (x, y, w, h)
        self.label_fn = label_fn  # () -> str

    def hit(self, px: int, py: int) -> bool:
        x, y, w, h = self.rect
        return x <= px <= x + w and y <= py <= y + h

    def draw(self, img: np.ndarray) -> np.ndarray:
        x, y, w, h = self.rect
        cv2.rectangle(img, (x, y), (x + w, y + h), (220, 220, 220), -1)
        cv2.rectangle(img, (x, y), (x + w, y + h), (60, 60, 60), 2)
        label = self.label_fn()
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.putText(
            img,
            label,
            (x + (w - tw) // 2, y + (h + th) // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )
        return img


# --------------------------------------------------------------------------------------
# 交互状态机
# --------------------------------------------------------------------------------------

class InteractionState:
    """IDLE / PULL_ARM / DRAGGING / RELEASING 状态容器。"""

    def __init__(self):
        self.pull_mode = False        # P 键切换的拉拽模式
        self.dragging = False         # 右键按下拖拽中
        self.releasing = False        # 释放后阻尼震荡中
        self.fg_only = False          # 仅显示前景

        self.grab_idx = None                 # 抓取粒子在全 sim 粒子中的索引
        self.grab_center_press_world = None  # 按下时的抓取中心（世界，锚点）
        self.grab_mask = None                # [N] bool 抓取球内非冻结粒子
        self.mouse_start = (0, 0)            # 按下时的鼠标像素
        self.drag_offset_world = np.zeros(3, dtype=np.float64)  # 累积拖拽向量（世界）
