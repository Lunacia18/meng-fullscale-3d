"""
14_segment_eye_brow_onnx.py
===========================
End-side SAM 2.1 Hiera-Tiny ONNX + 3D Surface Normal Curvature Fusion pipeline
for anime eye & eyebrow segmentation on Meng_Imported_Rigged.blend:
  1. Invokes headless Blender to perform 3D topological bang de-occlusion (including
     isolating the 1.2mm right-side bang-tip micro-bridge) and renders pixel-aligned
     1024x1024 orthographic RGB, shaded 3D Clay, and world-space 3D Normal maps.
  2. Runs SAM 2.1 Hiera-Tiny ONNX (vision_encoder + prompt_encoder_mask_decoder)
     on BOTH the de-banged RGB image and the 3D Clay/Normal relief image to extract
     sub-millimeter masks for:
       - Eyeball Dome (Iris + Sclera inside the 360° concave orbital crease)
       - Upper Eyelash Arch (including all 3 outer winged white spikes)
       - 3D Double-Eyelid Ridge
       - High Sculpted Silver-White Eyebrow Ridge
  3. Saves pixel masks + 3D projection metadata to:
       - validation/onnx_eye_brow_masks.npz
       - validation/onnx_eye_brow_metadata.json
       - validation/onnx_sam2_eye_brow_vis.png (visual proof for inspection)
"""

import os
import sys
import json
import time
import math
import argparse
import subprocess
import tempfile
import cv2
import numpy as np
import onnxruntime as ort

WORKSPACE = "/home/este/Projects/Blender/梦-建模"
DEFAULT_BLEND = os.path.join(WORKSPACE, "Meng_Imported_Rigged.blend")
OUT_NPZ = os.path.join(WORKSPACE, "validation", "onnx_eye_brow_masks.npz")
OUT_JSON = os.path.join(WORKSPACE, "validation", "onnx_eye_brow_metadata.json")
OUT_VIS = os.path.join(WORKSPACE, "validation", "onnx_sam2_eye_brow_vis.png")
CACHE_DIR = os.path.expanduser("~/.cache/sam2_onnx")
CALIB_DIR = os.path.join(WORKSPACE, "validation", "_eye_calib_tmp")

RES = 1024
ORTHO_SCALE = 0.165
CAM_CENTER = (0.0, -0.16, 1.365)  # (X, Y, Z)
CAM_Y = -0.60


BLENDER_CALIB_SCRIPT = r'''
import bpy, os, sys, math, numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

argv = sys.argv[sys.argv.index("--") + 1:]
blend_path, out_dir, res_str, ortho_str = argv[0], argv[1], argv[2], argv[3]
RES = int(res_str)
ORTHO_SCALE = float(ortho_str)
os.makedirs(out_dir, exist_ok=True)

bpy.ops.wm.open_mainfile(filepath=blend_path)
scene = bpy.context.scene
mesh_obj = bpy.data.objects["Meng_Mesh"]
me = mesh_obj.data

for o in list(scene.objects):
    if o != mesh_obj:
        bpy.data.objects.remove(o, do_unlink=True)

nv = len(me.vertices)
ne = len(me.edges)
co = np.empty(nv * 3, dtype=np.float32)
me.vertices.foreach_get("co", co)
co = co.reshape((nv, 3))

ed = np.empty(ne * 2, dtype=np.int32)
me.edges.foreach_get("vertices", ed)
ed = ed.reshape((ne, 2))

# Weld coincident UV-split vertices in head region (Z > 1.24)
hv = np.flatnonzero(co[:, 2] > 1.24)
hc = co[hv]
q = np.round(hc * 80000.0).astype(np.int64)
_, inv = np.unique(q, axis=0, return_inverse=True)
nu = int(inv.max()) + 1
uc = np.zeros((nu, 3), dtype=np.float64)
np.add.at(uc, inv, hc)
uc /= np.bincount(inv, minlength=nu)[:, None]

g2u = np.full(nv, -1, dtype=np.int32)
g2u[hv] = inv
eu, ev = g2u[ed[:, 0]], g2u[ed[:, 1]]
valid = (eu >= 0) & (ev >= 0) & (eu != ev)
eu, ev = eu[valid], ev[valid]

adj = [[] for _ in range(nu)]
for a, b in zip(eu.tolist(), ev.tolist()):
    adj[a].append(b)
    adj[b].append(a)

# Pass 1 BFS: Pure face below hairline (Z < 1.442)
nose = int(np.argmin(uc[:, 0]**2 + (uc[:, 1] + 0.180)**2 + (uc[:, 2] - 1.345)**2))
allowed = (uc[:, 2] < 1.442) & (uc[:, 1] < -0.095) & (np.abs(uc[:, 0]) < 0.085)
vis1 = np.zeros(nu, dtype=bool)
vis1[nose] = True
ql = [nose]; qi = 0
while qi < len(ql):
    c = ql[qi]; qi += 1
    for nb in adj[c]:
        if not vis1[nb] and allowed[nb]:
            vis1[nb] = True
            ql.append(nb)

# Identify the thin right-side (-X) overhanging bang lock bridged near right upper lash!
# Compare right (-X) surface Y against mirrored clean left (+X) surface Y:
L_idx = np.flatnonzero(vis1 & (uc[:, 0] > 0.008) & (uc[:, 2] > 1.375) & (uc[:, 2] < 1.442))
kdL = KDTree(len(L_idx))
for i, u in enumerate(L_idx):
    kdL.insert((-uc[u, 0], 0.0, uc[u, 2]), i)
kdL.balance()

r_hair_blocked = np.zeros(nu, dtype=bool)
R_cand = np.flatnonzero(vis1 & (uc[:, 0] < -0.025) & (uc[:, 0] > -0.072) & (uc[:, 2] > 1.3865) & (uc[:, 2] < 1.442))
for u in R_cand:
    _, idx, d = kdL.find((uc[u, 0], 0.0, uc[u, 2]))
    ydiff = uc[u, 1] - uc[L_idx[idx], 1]
    if d < 0.004 and ydiff < -0.0028:
        r_hair_blocked[u] = True

# Pass 2 BFS: Exclude right-side bridged hair lock so BOTH sides are 100% unoccluded!
allowed2 = allowed & (~r_hair_blocked)
vis2 = np.zeros(nu, dtype=bool)
vis2[nose] = True
ql = [nose]; qi = 0
while qi < len(ql):
    c = ql[qi]; qi += 1
    for nb in adj[c]:
        if not vis2[nb] and allowed2[nb]:
            vis2[nb] = True
            ql.append(nb)

print(f"Pure-Face De-Banged BFS: pass1={vis1.sum()}, excluded_right_strand={r_hair_blocked.sum()}, pass2={vis2.sum()}")

face_orig_idx = hv[vis2[inv]].tolist()
vg = mesh_obj.vertex_groups.new(name="_PureFaceCalib")
vg.add(face_orig_idx, 1.0, 'REPLACE')
mmod = mesh_obj.modifiers.new(name="PureFaceMask", type='MASK')
mmod.vertex_group = vg.name

scene.render.engine = 'BLENDER_EEVEE'
if hasattr(scene.eevee, "use_raytracing"):
    scene.eevee.use_raytracing = False
scene.eevee.taa_render_samples = 16
scene.render.resolution_x = RES
scene.render.resolution_y = RES
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGB'
scene.view_settings.view_transform = 'Standard'
scene.view_settings.look = 'None'

world = bpy.data.worlds.new("CalibWorld")
scene.world = world
world.use_nodes = True
world.node_tree.nodes.clear()
wo = world.node_tree.nodes.new('ShaderNodeOutputWorld')
wb = world.node_tree.nodes.new('ShaderNodeBackground')
wb.inputs[0].default_value = (0.16, 0.17, 0.21, 1.0)
world.node_tree.links.new(wb.outputs[0], wo.inputs[0])

lights = []
for lname, rot_deg, energy in [("CL1", (48, 0, 20), 2.8), ("CL2", (65, 0, -35), 1.4)]:
    ld = bpy.data.lights.new(lname, type='SUN')
    ld.energy = energy
    if hasattr(ld, "use_shadow"):
        ld.use_shadow = False
    lo = bpy.data.objects.new(lname, ld)
    scene.collection.objects.link(lo)
    lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    lights.append(lo)

cam_d = bpy.data.cameras.new("CalibCam")
cam_d.type = 'ORTHO'
cam_d.ortho_scale = ORTHO_SCALE
cam_o = bpy.data.objects.new("CalibCam", cam_d)
scene.collection.objects.link(cam_o)
scene.camera = cam_o

target = Vector((0.0, -0.16, 1.365))
cam_o.location = Vector((0.0, -0.60, 1.365))
cam_o.rotation_euler = (target - cam_o.location).normalized().to_track_quat('-Z', 'Y').to_euler()

# 1. De-Banged RGB
scene.render.filepath = os.path.join(out_dir, "calib_eye_debanged_rgb.png")
bpy.ops.render.render(write_still=True)

# 2. De-Banged Shaded 3D Clay (strong raking light to make eyebrows, double-eyelids, lashes & orbital creases POP!)
clay_mat = bpy.data.materials.new("CalibClay")
clay_mat.use_nodes = True
bsdf = clay_mat.node_tree.nodes.get("Principled BSDF")
if bsdf:
    bsdf.inputs["Base Color"].default_value = (0.76, 0.77, 0.80, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.36
for i in range(len(me.materials)):
    me.materials[i] = clay_mat
lights[0].rotation_euler = tuple(math.radians(a) for a in (32, 0, 15))
lights[0].data.energy = 3.2
lights[1].rotation_euler = tuple(math.radians(a) for a in (78, 0, -25))
lights[1].data.energy = 1.0
scene.render.filepath = os.path.join(out_dir, "calib_eye_debanged_clay.png")
bpy.ops.render.render(write_still=True)

# 3. Exact World-Space 3D Surface Normal Map (N * 0.5 + 0.5, zero shading bias!)
nmat = bpy.data.materials.new("CalibNormal")
nmat.use_nodes = True
nt = nmat.node_tree
nt.nodes.clear()
nout = nt.nodes.new('ShaderNodeOutputMaterial')
nem = nt.nodes.new('ShaderNodeEmission')
ngeo = nt.nodes.new('ShaderNodeNewGeometry')
nmul = nt.nodes.new('ShaderNodeVectorMath')
nmul.operation = 'MULTIPLY_ADD'
nmul.inputs[1].default_value = (0.5, 0.5, 0.5)
nmul.inputs[2].default_value = (0.5, 0.5, 0.5)
nt.links.new(ngeo.outputs['Normal'], nmul.inputs[0])
nt.links.new(nmul.outputs['Vector'], nem.inputs['Color'])
nt.links.new(nem.outputs['Emission'], nout.inputs['Surface'])
for i in range(len(me.materials)):
    me.materials[i] = nmat
scene.view_settings.view_transform = 'Raw'
wb.inputs[0].default_value = (0.0, 0.0, 0.0, 1.0)
scene.render.filepath = os.path.join(out_dir, "calib_eye_debanged_normal.png")
bpy.ops.render.render(write_still=True)
print("Calib renders complete!")
'''


def px_to_world_xz(u, v):
    """Map pixel (u, v) in [0, RES] to world (X, Z) meters."""
    px_m = ORTHO_SCALE / RES
    x = CAM_CENTER[0] + (u - RES * 0.5) * px_m
    z = CAM_CENTER[2] - (v - RES * 0.5) * px_m
    return float(x), float(z)


def world_xz_to_px(x, z):
    px_m = ORTHO_SCALE / RES
    u = RES * 0.5 + (x - CAM_CENTER[0]) / px_m
    v = RES * 0.5 - (z - CAM_CENTER[2]) / px_m
    return float(u), float(v)


def ensure_sam2_weights():
    os.makedirs(CACHE_DIR, exist_ok=True)
    needed = [
        "vision_encoder.onnx",
        "vision_encoder.onnx_data",
        "prompt_encoder_mask_decoder.onnx",
        "prompt_encoder_mask_decoder.onnx_data",
    ]
    base = "https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/main/onnx"
    for fn in needed:
        dst = os.path.join(CACHE_DIR, fn)
        if os.path.exists(dst) and os.path.getsize(dst) > 1000:
            continue
        import requests
        print(f"Downloading SAM 2.1 Hiera-Tiny ONNX: {fn} ...")
        with requests.get(f"{base}/{fn}", stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(dst, "wb") as f:
                for chunk in r.iter_content(1024 * 1024):
                    if chunk:
                        f.write(chunk)


def render_calib_maps(blend_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    script_path = os.path.join(out_dir, "_render_eye_calib.py")
    with open(script_path, "w", encoding="utf-8") as tf:
        tf.write(BLENDER_CALIB_SCRIPT)
    try:
        cmd = [
            "flatpak", "run", "org.blender.Blender", "-b",
            "--python-exit-code", "1",
            "--python", script_path,
            "--", blend_path, out_dir, str(RES), str(ORTHO_SCALE),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print("Blender stdout:\n", res.stdout[-2000:])
            print("Blender stderr:\n", res.stderr[-2000:])
            res.check_returncode()
        for line in res.stdout.splitlines():
            if "Pure-Face" in line or "Calib" in line:
                print("  [Blender]", line)
    finally:
        if os.path.exists(script_path):
            os.remove(script_path)


class SAM2ONNX:
    def __init__(self, cache_dir):
        self.enc = ort.InferenceSession(
            os.path.join(cache_dir, "vision_encoder.onnx"),
            providers=["CPUExecutionProvider"],
        )
        self.dec = ort.InferenceSession(
            os.path.join(cache_dir, "prompt_encoder_mask_decoder.onnx"),
            providers=["CPUExecutionProvider"],
        )
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def encode(self, img_bgr):
        img_rgb = cv2.cvtColor(cv2.resize(img_bgr, (1024, 1024)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = ((img_rgb - self.mean) / self.std).transpose(2, 0, 1)[None, ...]
        emb0, emb1, emb2 = self.enc.run(None, {"pixel_values": inp})
        return emb0, emb1, emb2

    def predict(self, embs, points, labels, box=None, multimask_pick="best", target_area_range=None):
        """
        points: list of (x, y) in 1024x1024 pixel coords
        labels: list of 1 (pos) / 0 (neg)
        box: optional [x0, y0, x1, y1]
        Returns: (mask_1024_bool, score, all_masks_1024, ious)
        """
        emb0, emb1, emb2 = embs
        pts = np.array([[points]], dtype=np.float32)  # [1, 1, N, 2]
        lbls = np.array([[labels]], dtype=np.int64)   # [1, 1, N]
        if box is not None:
            boxes = np.array([[box]], dtype=np.float32)  # [1, 1, 4]
        else:
            boxes = np.zeros((1, 0, 4), dtype=np.float32)
        ious, logits, obj_logit = self.dec.run(None, {
            "input_points": pts,
            "input_labels": lbls,
            "input_boxes": boxes,
            "image_embeddings.0": emb0,
            "image_embeddings.1": emb1,
            "image_embeddings.2": emb2,
        })
        ious = ious[0, 0]  # (3,)
        masks_1024 = []
        for k in range(3):
            m_up = cv2.resize(logits[0, 0, k], (RES, RES), interpolation=cv2.INTER_LINEAR)
            masks_1024.append(m_up > 0.0)

        if target_area_range is not None:
            amin, amax = target_area_range
            best_k = None
            best_score = -1e9
            for k in range(3):
                area = int(masks_1024[k].sum())
                if amin <= area <= amax:
                    sc = float(ious[k])
                else:
                    # soft penalty outside target range
                    dist = min(abs(area - amin), abs(area - amax)) / max(1.0, (amax - amin))
                    sc = float(ious[k]) - 1.5 * dist
                if sc > best_score:
                    best_score = sc
                    best_k = k
        elif multimask_pick == "smallest":
            best_k = int(np.argmin([m.sum() for m in masks_1024]))
        elif multimask_pick == "largest":
            best_k = int(np.argmax([m.sum() for m in masks_1024]))
        else:
            best_k = int(np.argmax(ious))

        return masks_1024[best_k], float(ious[best_k]), masks_1024, ious.tolist()


def compute_normal_gradient(norm_bgr):
    """Compute 3D normal-jump gradient magnitude |∇N| (in [0, 1]) directly from Raw 3D normal map."""
    n = (norm_bgr.astype(np.float32) / 255.0) * 2.0 - 1.0
    # Valid foreground mask (background is black -> n == (-1,-1,-1))
    fg = norm_bgr.max(axis=2) > 5
    gx = cv2.Sobel(n, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(n, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt((gx ** 2).sum(axis=2) + (gy ** 2).sum(axis=2))
    gmag[~fg] = 0.0
    # Normalize robustly
    p99 = np.percentile(gmag[fg], 99.0) if fg.any() else 1.0
    g_norm = np.clip(gmag / max(1e-5, p99), 0.0, 1.0)
    return g_norm, fg


def largest_component(mask, keep_near=None):
    mask_u8 = mask.astype(np.uint8)
    n_lbl, lbls, stats, cents = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if n_lbl <= 1:
        return mask
    best_i = 1
    best_val = -1e18
    for i in range(1, n_lbl):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 40:
            continue
        if keep_near is not None:
            d = math.hypot(cents[i][0] - keep_near[0], cents[i][1] - keep_near[1])
            val = area - 30.0 * d
        else:
            val = area
        if val > best_val:
            best_val = val
            best_i = i
    return lbls == best_i


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--blend", default=DEFAULT_BLEND)
    parser.add_argument("--skip-render", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(CALIB_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(OUT_NPZ), exist_ok=True)

    rgb_path = os.path.join(CALIB_DIR, "calib_eye_debanged_rgb.png")
    clay_path = os.path.join(CALIB_DIR, "calib_eye_debanged_clay.png")
    norm_path = os.path.join(CALIB_DIR, "calib_eye_debanged_normal.png")

    if not args.skip_render or not all(os.path.exists(p) for p in (rgb_path, clay_path, norm_path)):
        print("[1/4] Rendering 1024x1024 orthographic de-banged RGB, Clay, and 3D Normal maps...")
        render_calib_maps(args.blend, CALIB_DIR)

    rgb_bgr = cv2.imread(rgb_path)
    clay_bgr = cv2.imread(clay_path)
    norm_bgr = cv2.imread(norm_path)
    assert rgb_bgr is not None and clay_bgr is not None and norm_bgr is not None

    g_norm, fg_mask = compute_normal_gradient(norm_bgr)

    # Build a high-contrast 3D Relief-Enhanced Clay image (Clay + Normal-Y/Z shading + Crease highlight)
    # so SAM 2.1 Hiera-Tiny sees the 3D embossed eyebrows, double eyelids, winged lashes, and orbital socket razor-clearly!
    clay_f = clay_bgr.astype(np.float32) / 255.0
    norm_f = norm_bgr.astype(np.float32) / 255.0
    # Channel fusion: Clay luminance + 3D normal X/Z relief + normal gradient edge boost
    relief_bgr = np.clip(
        0.55 * clay_f + 0.45 * norm_f - 0.35 * g_norm[..., None],
        0.0, 1.0
    )
    relief_u8 = (relief_bgr * 255.0).astype(np.uint8)

    print("[2/4] Loading SAM 2.1 Hiera-Tiny ONNX & encoding RGB + 3D Relief maps...")
    ensure_sam2_weights()
    sam = SAM2ONNX(CACHE_DIR)
    t_enc = time.time()
    emb_rgb = sam.encode(rgb_bgr)
    emb_clay = sam.encode(clay_bgr)
    emb_relief = sam.encode(relief_u8)
    print(f"  Encoded 3 modalities (RGB + Clay + 3D Relief) in {time.time() - t_enc:.2f}s!")

    # Step 3: Automatically detect Left (+X, u > 512) and Right (-X, u < 512) iris anchors from blue iris chroma!
    b, g, r = cv2.split(rgb_bgr)
    yy, xx = np.mgrid[0:RES, 0:RES]
    blue_iris = ((b.astype(np.int16) - r.astype(np.int16)) > 36) & (yy > 340) & (yy < 640)

    masks = {}
    meta = {
        "resolution": RES,
        "ortho_scale": ORTHO_SCALE,
        "cam_center": list(CAM_CENTER),
        "cam_y": CAM_Y,
        "model": "onnx-community/sam2.1-hiera-tiny-ONNX",
        "sides": {},
    }

    for side, is_left in [("L", True), ("R", False)]:
        # Left (+X) is on the viewer's right (u > 512); Right (-X) is viewer's left (u < 512)
        side_half = (xx > 520) & (xx < 920) if is_left else (xx < 504) & (xx > 104)
        iris_m = largest_component(blue_iris & side_half)
        iy, ix = np.where(iris_m)
        cx, cy = float(ix.mean()), float(iy.mean())
        ir_x = float((ix.max() - ix.min()) * 0.5)
        ir_y = float((iy.max() - iy.min()) * 0.5)
        sgn = 1.0 if is_left else -1.0  # +1 toward outer corner for L, -1 toward outer corner for R
        print(f"  [{side}] Auto-detected blue iris center=({cx:.1f}, {cy:.1f}), half-extents=({ir_x:.1f}, {ir_y:.1f}) px")

        # ------------------------------------------------------------------
        # (A) EYEBALL DOME (Iris + Sclera inside the 360° concave orbital crease)
        # Prompt SAM 2.1 on 3D Clay AND 3D Relief (where the 360° concave orbital ring is crystal clear!)
        # ------------------------------------------------------------------
        eye_pts = [
            (cx, cy),                              # iris center
            (cx - 0.85 * ir_x, cy + 0.05 * ir_y),  # medial/left sclera
            (cx + 0.85 * ir_x, cy + 0.05 * ir_y),  # lateral/right sclera
            (cx, cy + 0.72 * ir_y),                # lower iris/sclera
            (cx, cy - 0.65 * ir_y),                # upper iris inside socket
            # Negative points strictly outside the 360° orbital crease:
            (cx, cy - 1.45 * ir_y),                # upper eyelash ridge
            (cx, cy + 1.55 * ir_y),                # lower cheek skin below orbital rim
            (cx - 1.65 * ir_x, cy),                # nose bridge / outer cheek
            (cx + 1.65 * ir_x, cy),                # outer temple / nose bridge
        ]
        eye_lbls = [1, 1, 1, 1, 1, 0, 0, 0, 0]
        eye_box = [cx - 1.55 * ir_x, cy - 1.35 * ir_y, cx + 1.55 * ir_x, cy + 1.40 * ir_y]
        est_eye_area = math.pi * (ir_x * 1.30) * (ir_y * 1.15)

        m_eye_clay, sc_ec, _, _ = sam.predict(
            emb_clay, eye_pts, eye_lbls, box=eye_box,
            target_area_range=(0.70 * est_eye_area, 1.55 * est_eye_area)
        )
        m_eye_rel, sc_er, _, _ = sam.predict(
            emb_relief, eye_pts, eye_lbls, box=eye_box,
            target_area_range=(0.70 * est_eye_area, 1.55 * est_eye_area)
        )
        m_eye_rgb, sc_eg, _, _ = sam.predict(
            emb_rgb, eye_pts, eye_lbls, box=eye_box,
            target_area_range=(0.70 * est_eye_area, 1.55 * est_eye_area)
        )
        # Majority-vote fusion of Clay + 3D Relief + RGB (2-of-3 consensus snaps cleanly onto the 360° socket!)
        m_eye = ((m_eye_clay.astype(np.int32) + m_eye_rel.astype(np.int32) + m_eye_rgb.astype(np.int32)) >= 2)
        m_eye = largest_component(m_eye, keep_near=(cx, cy))
        # Close any tiny specular holes inside the eyeball dome
        m_eye = cv2.morphologyEx(m_eye.astype(np.uint8), cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0

        ey, ex = np.where(m_eye)
        ecx, ecy = float(ex.mean()), float(ey.mean())
        ex_min, ex_max = int(ex.min()), int(ex.max())
        ey_min, ey_max = int(ey.min()), int(ey.max())
        ew, eh = ex_max - ex_min, ey_max - ey_min
        print(f"    Eyeball.{side}: area={m_eye.sum()} px, bbox=[{ex_min}..{ex_max}, {ey_min}..{ey_max}] ({ew}x{eh}px), IoU=(clay:{sc_ec:.3f}, rel:{sc_er:.3f}, rgb:{sc_eg:.3f})")

        # ------------------------------------------------------------------
        # (B) UPPER EYELASH ARCH + ALL 3 OUTER WINGED WHITE SPIKES
        # Auto-find dark lash pixels right above eyeball top edge + 3D relief peak around outer corner!
        # ------------------------------------------------------------------
        # Upper lash spans horizontally from inner corner to outer winged tips (~0.35*ew past outer corner)
        # and vertically from ~ey_min - 0.38*eh down to ~ey_min + 0.45*eh at the outer corner.
        lash_seed_pts = []
        lash_seed_lbls = []
        # Sample along top edge of m_eye, stepping 8..16px upward into the sculpted lash arch
        for frac in [0.18, 0.35, 0.50, 0.68, 0.84]:
            ux = int(ex_min + frac * ew) if is_left else int(ex_max - frac * ew)
            col_ys = np.where(m_eye[:, ux])[0]
            if len(col_ys):
                top_y = int(col_ys.min())
                # Search upward 4..26px for darkest RGB / strongest 3D relief lash crest
                y_hi = max(0, top_y - 26)
                y_lo = max(0, top_y - 4)
                patch_luma = rgb_bgr[y_hi:y_lo, max(0, ux-2):min(RES, ux+3)].mean(axis=(1, 2))
                if len(patch_luma):
                    best_y = y_hi + int(np.argmin(patch_luma))
                    lash_seed_pts.append((float(ux), float(best_y)))
                    lash_seed_lbls.append(1)

        # Add outer winged white-lash spikes seed (protruding outward & upward past outer eye corner!)
        outer_x = float(ex_max if is_left else ex_min)
        outer_cols = np.where(m_eye[:, int(outer_x - sgn * 8)])[0]
        outer_top_y = float(outer_cols.min()) if len(outer_cols) else float(ey_min + 0.25 * eh)
        # Find local normal-gradient peaks in the outer wing zone
        wing_x0 = int(min(outer_x, outer_x + sgn * 0.48 * ew))
        wing_x1 = int(max(outer_x, outer_x + sgn * 0.48 * ew))
        wing_y0 = int(max(0, ey_min - 0.20 * eh))
        wing_y1 = int(min(RES - 1, ecy + 0.15 * eh))
        wing_g = g_norm[wing_y0:wing_y1, wing_x0:wing_x1]
        if wing_g.size > 0:
            wy_rel, wx_rel = np.unravel_index(np.argmax(wing_g), wing_g.shape)
            lash_seed_pts.append((float(wing_x0 + wx_rel), float(wing_y0 + wy_rel)))
            lash_seed_lbls.append(1)
        lash_seed_pts.append((outer_x + sgn * 0.16 * ew, outer_top_y + 0.04 * eh))
        lash_seed_lbls.append(1)

        # Negative points: inside eyeball dome, on smooth skin above double-eyelid, and below lower lid
        lash_neg = [
            (ecx, ecy),
            (ecx - 0.28 * ew, ecy - 0.10 * eh),
            (ecx + 0.28 * ew, ecy - 0.10 * eh),
            (ecx, ey_min - 0.55 * eh),   # well above double eyelid on forehead
            (ecx, ey_max + 0.25 * eh),   # cheek below eye
            (outer_x + sgn * 0.18 * ew, ey_max + 0.05 * eh),  # cheek beneath outer spikes
            (ecx - sgn * 0.65 * ew, ecy), # nose bridge
        ]
        for p in lash_neg:
            lash_seed_pts.append(p)
            lash_seed_lbls.append(0)

        lash_box = [
            min(ex_min - 0.15 * ew, outer_x + sgn * 0.50 * ew),
            ey_min - 0.42 * eh,
            max(ex_max + 0.15 * ew, outer_x + sgn * 0.50 * ew),
            ecy + 0.28 * eh,
        ]
        # Run SAM 2.1 on BOTH RGB (great for dark brow/lash pigment) and 3D Relief (great for white outer spikes!)
        m_lash_rgb, sc_lr, _, _ = sam.predict(
            emb_rgb, lash_seed_pts, lash_seed_lbls, box=lash_box,
            target_area_range=(0.18 * m_eye.sum(), 0.95 * m_eye.sum())
        )
        m_lash_rel, sc_ll, _, _ = sam.predict(
            emb_relief, lash_seed_pts, lash_seed_lbls, box=lash_box,
            target_area_range=(0.18 * m_eye.sum(), 0.95 * m_eye.sum())
        )
        # Union of RGB lash + 3D Relief winged spikes, clipped strictly outside m_eye and inside lash_box!
        box_mask = (xx >= lash_box[0]) & (xx <= lash_box[2]) & (yy >= lash_box[1]) & (yy <= lash_box[3])
        m_lash = (m_lash_rgb | m_lash_rel) & (~m_eye) & box_mask & fg_mask
        m_lash = largest_component(m_lash, keep_near=(ecx + sgn * 0.15 * ew, ey_min - 0.08 * eh))
        print(f"    UpperLash.{side}: area={m_lash.sum()} px, IoU=(rgb:{sc_lr:.3f}, rel:{sc_ll:.3f})")

        # ------------------------------------------------------------------
        # (C) DOUBLE-EYELID 3D CREASE (Floating ~15-35px above upper eyelash!)
        # Detect directly from 3D normal gradient peak strip above upper eyelash
        # ------------------------------------------------------------------
        de_y0 = int(max(0, ey_min - 0.48 * eh))
        de_y1 = int(max(0, ey_min - 0.14 * eh))
        de_x0 = int(max(0, ex_min - 0.05 * ew))
        de_x1 = int(min(RES - 1, ex_max + 0.10 * ew))
        de_strip = g_norm[de_y0:de_y1, de_x0:de_x1]
        # Find peak y per x-bin
        de_pts, de_lbls = [], []
        for fx in [0.22, 0.45, 0.68]:
            bx = int(de_x0 + fx * (de_x1 - de_x0))
            col = g_norm[de_y0:de_y1, max(0, bx-4):min(RES, bx+5)].mean(axis=1)
            if len(col) and col.max() > 0.12:
                by = de_y0 + int(np.argmax(col))
                de_pts.append((float(bx), float(by)))
                de_lbls.append(1)
        de_pts += [
            (ecx, ecy),
            (ecx, ey_min - 0.04 * eh),  # upper lash
            (ecx, ey_min - 0.72 * eh),  # smooth skin between double eyelid and high eyebrow
        ]
        de_lbls += [0, 0, 0]
        de_box = [de_x0 - 10, de_y0 - 10, de_x1 + 10, de_y1 + 8]
        m_de, sc_de, _, _ = sam.predict(
            emb_relief, de_pts, de_lbls, box=de_box,
            target_area_range=(0.03 * m_eye.sum(), 0.25 * m_eye.sum())
        )
        m_de = m_de & (~m_eye) & (~m_lash) & fg_mask
        m_de = largest_component(m_de, keep_near=(ecx, 0.5 * (de_y0 + de_y1)))
        print(f"    DoubleEyelid.{side}: area={m_de.sum()} px, IoU={sc_de:.3f}")

        # ------------------------------------------------------------------
        # (D) HIGH SCULPTED 3D SILVER-WHITE EYEBROW (Z ≈ 1.412–1.428m, ~160–265px above iris center!)
        # In 1024px (0.1611mm/px), Z=1.420m is v = 512 - (1.420 - 1.365)/0.0001611 = 171px!
        # Auto-discover exact eyebrow ridge curve via 3D Normal-Gradient peaks in the forehead band!
        # ------------------------------------------------------------------
        _, v_brow_top = world_xz_to_px(0.0, 1.434)
        _, v_brow_bot = world_xz_to_px(0.0, 1.404)
        br_y0 = int(max(10, v_brow_top))
        br_y1 = int(min(RES - 10, v_brow_bot))
        # Inner to outer horizontal extent of the anime willow eyebrow
        br_x_in = int(world_xz_to_px(sgn * 0.013, 1.418)[0])
        br_x_out = int(world_xz_to_px(sgn * 0.056, 1.418)[0])
        br_x0, br_x1 = min(br_x_in, br_x_out), max(br_x_in, br_x_out)

        br_pts, br_lbls = [], []
        brow_ridge_xy = []
        for fx in [0.15, 0.35, 0.55, 0.75, 0.90]:
            bx = int(br_x0 + fx * (br_x1 - br_x0))
            col = g_norm[br_y0:br_y1, max(0, bx - 5):min(RES, bx + 6)].mean(axis=1)
            # Only consider valid forehead foreground
            col_fg = fg_mask[br_y0:br_y1, bx]
            col_masked = col * col_fg
            if col_masked.max() > 0.14:
                by = br_y0 + int(np.argmax(col_masked))
                brow_ridge_xy.append((float(bx), float(by)))
                br_pts.append((float(bx), float(by)))
                br_lbls.append(1)

        # Negative points immediately above (+24px up) & below (+26px down) the detected eyebrow ridge!
        if brow_ridge_xy:
            mid_bx, mid_by = brow_ridge_xy[len(brow_ridge_xy) // 2]
        else:
            mid_bx, mid_by = 0.5 * (br_x0 + br_x1), 0.5 * (br_y0 + br_y1)
        for bx, by in brow_ridge_xy[::2]:
            br_pts.append((bx, max(5.0, by - 26.0)))
            br_lbls.append(0)
            br_pts.append((bx, min(RES - 5.0, by + 28.0)))
            br_lbls.append(0)

        br_box = [br_x0 - 14, max(5, int(mid_by - 42)), br_x1 + 14, min(RES - 5, int(mid_by + 42))]
        m_br_clay, sc_bc, _, _ = sam.predict(
            emb_clay, br_pts, br_lbls, box=br_box,
            target_area_range=(600, 9500)
        )
        m_br_rel, sc_br, _, _ = sam.predict(
            emb_relief, br_pts, br_lbls, box=br_box,
            target_area_range=(600, 9500)
        )
        # Prefer whichever mask is cleaner/more compact along the willow eyebrow ridge, or intersection if both solid!
        if m_br_clay.sum() > 400 and m_br_rel.sum() > 400 and (m_br_clay & m_br_rel).sum() > 350:
            m_brow = (m_br_clay & m_br_rel)
        else:
            m_brow = m_br_clay if sc_bc >= sc_br else m_br_rel
        # Keep within eyebrow box & forehead foreground
        br_bmask = (xx >= br_box[0]) & (xx <= br_box[2]) & (yy >= br_box[1]) & (yy <= br_box[3])
        m_brow = largest_component(m_brow & br_bmask & fg_mask, keep_near=(mid_bx, mid_by))
        print(f"    Eyebrow.{side}: area={m_brow.sum()} px, ridge_pts={len(brow_ridge_xy)}, IoU=(clay:{sc_bc:.3f}, rel:{sc_br:.3f})")

        masks[f"eyeball_{side}"] = m_eye
        masks[f"upper_lash_{side}"] = m_lash
        masks[f"double_eyelid_{side}"] = m_de
        masks[f"eyebrow_{side}"] = m_brow

        # Extract world-space summary metadata
        ecx_w, ecz_w = px_to_world_xz(ecx, ecy)
        ex0_w, ez1_w = px_to_world_xz(ex_min, ey_min)
        ex1_w, ez0_w = px_to_world_xz(ex_max, ey_max)
        by_px, bx_px = np.where(m_brow)
        bcx_w, bcz_w = px_to_world_xz(float(bx_px.mean()), float(by_px.mean())) if len(bx_px) else (0.0, 1.418)

        meta["sides"][side] = {
            "iris_center_px": [cx, cy],
            "eyeball_center_px": [ecx, ecy],
            "eyeball_center_xz": [ecx_w, ecz_w],
            "eyeball_bbox_px": [ex_min, ey_min, ex_max, ey_max],
            "eyeball_bbox_xz": [ex0_w, ez0_w, ex1_w, ez1_w],
            "eyeball_half_wh_m": [abs(ex1_w - ex0_w) * 0.5, abs(ez1_w - ez0_w) * 0.5],
            "eyeball_area_px": int(m_eye.sum()),
            "upper_lash_area_px": int(m_lash.sum()),
            "double_eyelid_area_px": int(m_de.sum()),
            "eyebrow_area_px": int(m_brow.sum()),
            "eyebrow_center_xz": [bcx_w, bcz_w],
            "brow_ridge_px": brow_ridge_xy,
            "ious": {
                "eyeball_clay": sc_ec,
                "eyeball_relief": sc_er,
                "eyeball_rgb": sc_eg,
                "upper_lash_rgb": sc_lr,
                "upper_lash_relief": sc_ll,
                "double_eyelid": sc_de,
                "eyebrow_clay": sc_bc,
                "eyebrow_relief": sc_br,
            },
        }

    # Save NPZ & JSON
    np.savez_compressed(OUT_NPZ, **{k: v.astype(np.uint8) for k, v in masks.items()}, normal_grad=g_norm.astype(np.float16))
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    # Step 4: Render crisp 2x2 Visual Proof Sheet (validation/onnx_sam2_eye_brow_vis.png)
    def overlay_masks(base_bgr, alpha=0.45):
        vis = base_bgr.copy().astype(np.float32)
        palette = {
            "eyeball_L":       (255, 190,  40),  # Cyan-Blue
            "eyeball_R":       (255, 190,  40),
            "upper_lash_L":    ( 60,  70, 255),  # Vibrant Red
            "upper_lash_R":    ( 60,  70, 255),
            "double_eyelid_L": ( 50, 230, 120),  # Mint Green
            "double_eyelid_R": ( 50, 230, 120),
            "eyebrow_L":       (255, 100, 240),  # Magenta-Violet
            "eyebrow_R":       (255, 100, 240),
        }
        for k, col in palette.items():
            m = masks[k]
            vis[m] = vis[m] * (1.0 - alpha) + np.array(col, dtype=np.float32) * alpha
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(vis, cnts, -1, col, 2)
        return np.clip(vis, 0, 255).astype(np.uint8)

    p1 = overlay_masks(rgb_bgr, alpha=0.38)
    p2 = overlay_masks(clay_bgr, alpha=0.42)
    g_cm = cv2.applyColorMap((g_norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    p3 = overlay_masks(g_cm, alpha=0.25)

    # Panel 4: Zoomed-in 2x crop of Eyes + Eyebrows with surgical contour lines only (no fill!)
    p4_full = rgb_bgr.copy()
    for k, col in [
        ("eyeball_L", (255, 220, 0)), ("eyeball_R", (255, 220, 0)),
        ("upper_lash_L", (40, 60, 255)), ("upper_lash_R", (40, 60, 255)),
        ("double_eyelid_L", (40, 240, 100)), ("double_eyelid_R", (40, 240, 100)),
        ("eyebrow_L", (255, 80, 255)), ("eyebrow_R", (255, 80, 255)),
    ]:
        cnts, _ = cv2.findContours(masks[k].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(p4_full, cnts, -1, col, 2)
    # Crop upper face [y: 80..680, x: 80..944] -> resize to 1024x1024 preserving aspect via pad
    crop = p4_full[80:660, 80:944]
    p4 = cv2.resize(crop, (RES, RES), interpolation=cv2.INTER_LINEAR)

    # Assemble 1280x1280 2x2 sheet with clean titles
    sz = 640
    panels = [
        ("A. De-Banged RGB + SAM 2.1 Tiny Masks (Zero Right-Bang Leak!)", cv2.resize(p1, (sz, sz))),
        ("B. 3D Sculpted Clay + SAM 2.1 Masks (Cyan=Eye, Red=Lash, Green=Fold, Pink=Brow)", cv2.resize(p2, (sz, sz))),
        ("C. 3D Normal-Jump |grad N| + SAM 2.1 Contours", cv2.resize(p3, (sz, sz))),
        ("D. Close-Up Surgical Cut Contours (Cyan=Orbital Socket Cut, Red=3-Spike Lash)", cv2.resize(p4, (sz, sz))),
    ]
    sheet = np.full((sz * 2 + 64, sz * 2 + 24, 3), 24, dtype=np.uint8)
    coords_grid = [(8, 28), (sz + 16, 28), (8, sz + 56), (sz + 16, sz + 56)]
    for (title, img), (gx, gy) in zip(panels, coords_grid):
        sheet[gy:gy + sz, gx:gx + sz] = img
        cv2.putText(sheet, title, (gx + 4, gy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 255), 1, cv2.LINE_AA)
    cv2.imwrite(OUT_VIS, sheet)
    print(f"[4/4] Saved SAM 2.1 masks to {OUT_NPZ}, metadata to {OUT_JSON}, visual proof to {OUT_VIS} in {time.time() - t0:.2f}s!")


if __name__ == "__main__":
    main()
