import os, sys, time
import numpy as np, torch, cv2, warp as wp
import gui_demo
from physdreamer.gaussian_3d.gaussian_renderer.render import render_arrow_in_screen

args = gui_demo.parse_args()
args.scene_name = "carnation"
app = gui_demo.GUIApp(args)
st = app.state
app._step()  # warm compile

cand = app.candidate_mask
cur_world = wp.to_torch(app.prev_state.particle_x) * app.scale - app.shift
cam_center = app.cam_center_np
# 投影所有候选粒子，取落在画面内且在相机前方、最靠近画面中心的
all_px = render_arrow_in_screen(app.cam, cur_world[cand]).cpu().numpy()  # [K,2]
cand_idx_all = torch.nonzero(cand, as_tuple=False).squeeze(-1)
# 深度（在前方）
R = np.asarray(app.cam.R, dtype=np.float64)
forward = R[:, 2]  # COLMAP: 相机 +Z 朝向场景（loader 做了 c2w[:3,1:3]*=-1 转换）
depths = ((cur_world[cand].cpu().numpy() - cam_center) @ forward)
W, H = app.cam.image_width, app.cam.image_height
inbnd = (all_px[:, 0] > 0) & (all_px[:, 0] < W) & (all_px[:, 1] > 0) & (all_px[:, 1] < H) & (depths > 0)
inb_idx = np.where(inbnd)[0]
dist2center = np.linalg.norm(all_px[inb_idx] - np.array([W / 2, H / 2]), axis=1)
pick_local = inb_idx[int(np.argmin(dist2center))]
pick = cand_idx_all[pick_local]
px, py = int(all_px[inb_idx[pick_local], 0]), int(all_px[inb_idx[pick_local], 1])
print("M4 pick particle", int(pick), "pixel", px, py, "depth", round(float(depths[pick_local]), 3))

st.pull_mode = True
app._on_mouse(cv2.EVENT_RBUTTONDOWN, px, py, 0)
print("  dragging", st.dragging, "grab_mask sum",
      int(st.grab_mask.sum().item()) if st.grab_mask is not None else None)
app._on_mouse(cv2.EVENT_MOUSEMOVE, px + 80, py, 0)
print("  drag_offset norm", round(float(np.linalg.norm(st.drag_offset_world)), 4))

centers = []
for i in range(8):
    app._step()
    cw = wp.to_torch(app.prev_state.particle_x) * app.scale - app.shift
    centers.append(cw[st.grab_mask].mean(0).cpu().numpy())
centers = np.array(centers)
print("  center first", np.round(centers[0], 3), "last", np.round(centers[-1], 3))
img = app._render_frame()
if st.dragging:
    img = app._draw_green_arrow(img)
cv2.imwrite("/tmp/m4_drag.png", img)
print("M4 drag frame saved")

app._on_mouse(cv2.EVENT_RBUTTONUP, 0, 0, 0)
print("M5 releasing", st.releasing)
max_devs = []
for i in range(80):
    app._step()
    cw = wp.to_torch(app.prev_state.particle_x) * app.scale - app.shift
    max_devs.append(torch.norm(cw - app.init_world, dim=-1).max().item())
max_devs = np.array(max_devs)
print("  maxdev: start", round(max_devs[0], 3), "peak", round(max_devs.max(), 3),
      "end", round(max_devs[-1], 3))
print("  settled?", app._settled())
cv2.imwrite("/tmp/m5_release.png", app._render_frame())

app._reset_mpm_to_rest()
cw = wp.to_torch(app.prev_state.particle_x) * app.scale - app.shift
print("M3 reset dev", round(float(torch.norm(cw - app.init_world, dim=-1).max().item()), 5))
print("=== ALL HEADLESS OK ===")
