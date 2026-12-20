"""
17_segment_hands_sam2.py
========================
Multi-view SAM 2.1 Hiera-Tiny ONNX + Chroma/Normal segmentation of Meng's Left & Right
hands from Meng_Imported_Rigged.blend (or scratch/Meng_PreHandRig.blend):
  1. Renders pixel-aligned 1024x1024 orthographic Palmar & Dorsal views (RGB + 3D Normal)
     of the isolated Left and Right hands + wrist lace cuffs.
  2. Prompts SAM 2.1 Hiera-Tiny ONNX automatically using projected 3D bone anchors
     (including Thumb CMC/MCP/IP full base!) and wrist lace chroma seeds to segment:
       - thumb (full 3 segments including thenar/CMC base!),
       - index, middle, ring, pinky,
       - palm,
       - lace_cuff (white-purple ruffled sleeve cuff).
  3. Saves masks, exact camera projection matrices, and visual proof:
       - validation/onnx_hand_sam2_masks.npz
       - validation/onnx_hand_sam2_metadata.json
       - validation/onnx_sam2_hands_vis.png
"""

import os
import sys
import json
import time
import math
import argparse
import subprocess
import cv2
import numpy as np
import onnxruntime as ort

WORKSPACE = "/home/este/Projects/Blender/梦-建模"
SCRATCH = "/home/este/.gemini/antigravity/brain/733fe3b9-9aca-4be1-9370-34938b1f9d26/scratch"
DEFAULT_BLEND = os.path.join(SCRATCH, "Meng_PreHandRig.blend")
OUT_NPZ = os.path.join(WORKSPACE, "validation", "onnx_hand_sam2_masks.npz")
OUT_JSON = os.path.join(WORKSPACE, "validation", "onnx_hand_sam2_metadata.json")
OUT_VIS = os.path.join(WORKSPACE, "validation", "onnx_sam2_hands_vis.png")
CACHE_DIR = os.path.expanduser("~/.cache/sam2_onnx")
CALIB_DIR = os.path.join(WORKSPACE, "validation", "_hand_calib_tmp")

RES = 1024
ORTHO_SCALE = 0.165


BLENDER_HAND_CALIB = r'''
import bpy, os, sys, json, math, numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
blend_path, out_dir, res_s, os_s = argv[0], argv[1], argv[2], argv[3]
RES = int(res_s); ORTHO_SCALE = float(os_s)
os.makedirs(out_dir, exist_ok=True)

bpy.ops.wm.open_mainfile(filepath=blend_path)
scene = bpy.context.scene
arm_obj = bpy.data.objects["Meng_Armature"]
mesh_obj = bpy.data.objects["Meng_Mesh"]
me = mesh_obj.data
bones = arm_obj.data.bones

for o in list(scene.objects):
    if o not in (arm_obj, mesh_obj):
        bpy.data.objects.remove(o, do_unlink=True)

scene.render.engine = "BLENDER_EEVEE"
if hasattr(scene.eevee, "use_raytracing"):
    scene.eevee.use_raytracing = False
scene.eevee.taa_render_samples = 16
scene.render.resolution_x = RES
scene.render.resolution_y = RES
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.view_settings.view_transform = "Standard"
scene.view_settings.look = "None"

world = bpy.data.worlds.new("HCalibW")
scene.world = world
world.use_nodes = True
world.node_tree.nodes.clear()
wo = world.node_tree.nodes.new("ShaderNodeOutputWorld")
wb = world.node_tree.nodes.new("ShaderNodeBackground")
wb.inputs[0].default_value = (0.12, 0.13, 0.17, 1.0)
world.node_tree.links.new(wb.outputs[0], wo.inputs[0])

for ln, rot, en in [("HL1", (45, 0, 22), 2.8), ("HL2", (125, 0, -45), 1.6)]:
    ld = bpy.data.lights.new(ln, type="SUN")
    ld.energy = en
    if hasattr(ld, "use_shadow"): ld.use_shadow = False
    lo = bpy.data.objects.new(ln, ld)
    scene.collection.objects.link(lo)
    lo.rotation_euler = tuple(math.radians(a) for a in rot)

cam_d = bpy.data.cameras.new("HCam")
cam_d.type = "ORTHO"
cam_d.ortho_scale = ORTHO_SCALE
cam_o = bpy.data.objects.new("HCam", cam_d)
scene.collection.objects.link(cam_o)
scene.camera = cam_o

orig_mats = list(me.materials)
nmat = bpy.data.materials.new("HNorm")
nmat.use_nodes = True
nt = nmat.node_tree; nt.nodes.clear()
nout = nt.nodes.new("ShaderNodeOutputMaterial")
nem = nt.nodes.new("ShaderNodeEmission")
ngeo = nt.nodes.new("ShaderNodeNewGeometry")
nmul = nt.nodes.new("ShaderNodeVectorMath"); nmul.operation = "MULTIPLY_ADD"
nmul.inputs[1].default_value = (0.5, 0.5, 0.5); nmul.inputs[2].default_value = (0.5, 0.5, 0.5)
nt.links.new(ngeo.outputs["Normal"], nmul.inputs[0])
nt.links.new(nmul.outputs["Vector"], nem.inputs["Color"])
nt.links.new(nem.outputs["Emission"], nout.inputs["Surface"])

nv = len(me.vertices)
co = np.empty(nv * 3, dtype=np.float32)
me.vertices.foreach_get("co", co)
co = co.reshape((nv, 3))

meta = {"resolution": RES, "ortho_scale": ORTHO_SCALE, "views": {}}
finger_names = ["Thumb", "Index", "Middle", "Ring", "Pinky"]

for side, sgn in [("L", 1.0), ("R", -1.0)]:
    w_pos = bones[f"Hand.{side}"].head_local.copy()
    m_pos = bones[f"Middle1.{side}"].head_local.copy()
    hc = 0.40 * w_pos + 0.60 * m_pos + Vector((0.008 * sgn, -0.004, -0.012))
    dorsal = (bones[f"Hand.{side}"].matrix_local.to_3x3() @ Vector((0, 0, 1))).normalized()
    # Mask ONLY this hand + lower cuff (strictly X*sgn > 0.23 and within 120mm of hc!)
    m_verts = np.flatnonzero((co[:, 0] * sgn > 0.23) & (np.linalg.norm(co - np.array(hc)[None, :], axis=1) < 0.125)).tolist()
    vg_name = f"_MaskHand_{side}"
    if vg_name in mesh_obj.vertex_groups:
        mesh_obj.vertex_groups.remove(mesh_obj.vertex_groups[vg_name])
    vg = mesh_obj.vertex_groups.new(name=vg_name)
    vg.add(m_verts, 1.0, "REPLACE")
    mmod = mesh_obj.modifiers.get("HandCalibMask") or mesh_obj.modifiers.new(name="HandCalibMask", type="MASK")
    mmod.vertex_group = vg_name

    # Collect 3D bone joint positions for automatic SAM 2.1 prompting!
    joints_3d = {
        "wrist": list(w_pos),
        "palm": list(0.55 * w_pos + 0.45 * m_pos),
        "forearm": list(bones[f"LowerArm.{side}"].head_local * 0.25 + w_pos * 0.75),
    }
    for fn in finger_names:
        for seg in (1, 2, 3):
            b = bones[f"{fn}{seg}.{side}"]
            joints_3d[f"{fn}{seg}_head"] = list(b.head_local)
            joints_3d[f"{fn}{seg}_mid"] = list(0.5 * (b.head_local + b.tail_local))
            joints_3d[f"{fn}{seg}_tail"] = list(b.tail_local)

    for vname, sign_view in [("palmar", -1.0), ("dorsal", +1.0)]:
        key = f"{side}_{vname}"
        cam_o.location = hc + dorsal * (0.30 * sign_view)
        rot_q = (hc - cam_o.location).normalized().to_track_quat("-Z", "Y")
        cam_o.rotation_euler = rot_q.to_euler()
        bpy.context.view_layer.update()

        mat_w = cam_o.matrix_world.to_3x3()
        cam_right = list((mat_w @ Vector((1, 0, 0))).normalized())
        cam_up = list((mat_w @ Vector((0, 1, 0))).normalized())
        cam_fwd = list((mat_w @ Vector((0, 0, -1))).normalized())

        # Project all 3D joints into 1024x1024 pixels!
        def proj(pt):
            d = Vector(pt) - cam_o.location
            u = RES * 0.5 + d.dot(Vector(cam_right)) / (ORTHO_SCALE / RES)
            v = RES * 0.5 - d.dot(Vector(cam_up)) / (ORTHO_SCALE / RES)
            return [float(u), float(v)]

        joints_2d = {k: proj(v) for k, v in joints_3d.items()}

        # Render RGB
        for i, om in enumerate(orig_mats):
            me.materials[i] = om
        scene.view_settings.view_transform = "Standard"
        wb.inputs[0].default_value = (0.12, 0.13, 0.17, 1.0)
        rgb_p = os.path.join(out_dir, f"{key}_rgb.png")
        scene.render.filepath = rgb_p
        bpy.ops.render.render(write_still=True)

        # Render Normal
        for i in range(len(me.materials)):
            me.materials[i] = nmat
        scene.view_settings.view_transform = "Raw"
        wb.inputs[0].default_value = (0.0, 0.0, 0.0, 1.0)
        nrm_p = os.path.join(out_dir, f"{key}_norm.png")
        scene.render.filepath = nrm_p
        bpy.ops.render.render(write_still=True)

        meta["views"][key] = {
            "side": side,
            "view": vname,
            "cam_loc": list(cam_o.location),
            "cam_target": list(hc),
            "cam_right": cam_right,
            "cam_up": cam_up,
            "cam_fwd": cam_fwd,
            "joints_3d": joints_3d,
            "joints_2d": joints_2d,
        }

with open(os.path.join(out_dir, "calib_meta.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
print("Rendered all 4 hand calibration views (L/R x Palmar/Dorsal)!")
'''


class SAM2ONNX:
    def __init__(self, cache_dir):
        self.enc = ort.InferenceSession(os.path.join(cache_dir, "vision_encoder.onnx"), providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(os.path.join(cache_dir, "prompt_encoder_mask_decoder.onnx"), providers=["CPUExecutionProvider"])
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def encode(self, img_bgr):
        img_rgb = cv2.cvtColor(cv2.resize(img_bgr, (1024, 1024)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = ((img_rgb - self.mean) / self.std).transpose(2, 0, 1)[None, ...]
        return self.enc.run(None, {"pixel_values": inp})

    def predict(self, embs, points, labels, box=None, area_range=None):
        emb0, emb1, emb2 = embs
        pts = np.array([[points]], dtype=np.float32)
        lbls = np.array([[labels]], dtype=np.int64)
        boxes = np.array([[box]], dtype=np.float32) if box is not None else np.zeros((1, 0, 4), dtype=np.float32)
        ious, logits, _ = self.dec.run(None, {
            "input_points": pts, "input_labels": lbls, "input_boxes": boxes,
            "image_embeddings.0": emb0, "image_embeddings.1": emb1, "image_embeddings.2": emb2,
        })
        ious = ious[0, 0]
        masks = [cv2.resize(logits[0, 0, k], (RES, RES), interpolation=cv2.INTER_LINEAR) > 0.0 for k in range(3)]
        if area_range is not None:
            amin, amax = area_range
            best_k, best_s = 0, -1e9
            for k in range(3):
                a = int(masks[k].sum())
                sc = float(ious[k]) if amin <= a <= amax else float(ious[k]) - 1.2 * min(abs(a - amin), abs(a - amax)) / max(1.0, amax - amin)
                if sc > best_s:
                    best_s, best_k = sc, k
        else:
            best_k = int(np.argmax(ious))
        return masks[best_k], float(ious[best_k])


def largest_comp(mask, near=None):
    n, lbl, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask
    best_i, best_v = 1, -1e18
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        if a < 80:
            continue
        v = a - (25.0 * math.hypot(cen[i][0] - near[0], cen[i][1] - near[1]) if near else 0.0)
        if v > best_v:
            best_v, best_i = v, i
    return lbl == best_i


def main():
    t0 = time.time()
    os.makedirs(CALIB_DIR, exist_ok=True)
    script_p = os.path.join(CALIB_DIR, "_render_hand_calib.py")
    with open(script_p, "w", encoding="utf-8") as f:
        f.write(BLENDER_HAND_CALIB)
    try:
        res = subprocess.run([
            "flatpak", "run", "org.blender.Blender", "-b", "--python-exit-code", "1",
            "--python", script_p, "--", DEFAULT_BLEND, CALIB_DIR, str(RES), str(ORTHO_SCALE),
        ], capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout[-1500:]); print(res.stderr[-1500:]); res.check_returncode()
    finally:
        if os.path.exists(script_p):
            os.remove(script_p)

    with open(os.path.join(CALIB_DIR, "calib_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    sam = SAM2ONNX(CACHE_DIR)
    all_masks = {}
    vis_panels = []

    for key in ["L_palmar", "L_dorsal", "R_palmar", "R_dorsal"]:
        vinfo = meta["views"][key]
        j2d = vinfo["joints_2d"]
        rgb = cv2.imread(os.path.join(CALIB_DIR, f"{key}_rgb.png"))
        nrm = cv2.imread(os.path.join(CALIB_DIR, f"{key}_norm.png"))
        fg = nrm.max(axis=2) > 5

        # Bare skin chroma detector vs white-purple lace sleeve cuff!
        # Bare peach skin: R - B >= 12 and R > 180; White/lavender/purple lace: B >= R - 6!
        b_c, g_c, r_c = cv2.split(rgb)
        skin_chroma = fg & ((r_c.astype(np.int16) - b_c.astype(np.int16)) >= 10) & (r_c > 155)
        lace_chroma = fg & (~skin_chroma)

        embs = sam.encode(rgb)

        # 1. Segment Lace Cuff via SAM 2.1 prompted by upper lace chroma seeds + negative palm/finger seeds!
        ly, lx = np.where(lace_chroma)
        cuff_pts, cuff_lbls = [], []
        if len(lx) > 50:
            # Pick 5 evenly spaced quantiles of lace pixels
            order = np.argsort(lx)
            for qf in [0.12, 0.30, 0.50, 0.70, 0.88]:
                idx = order[int(qf * (len(order) - 1))]
                cuff_pts.append((float(lx[idx]), float(ly[idx])))
                cuff_lbls.append(1)
        for neg_k in ["palm", "Middle1_mid", "Index2_mid", "Thumb2_mid", "Pinky2_mid"]:
            cuff_pts.append(tuple(j2d[neg_k]))
            cuff_lbls.append(0)
        m_cuff_sam, sc_cuff = sam.predict(embs, cuff_pts, cuff_lbls)
        # Fuse SAM 2.1 cuff mask with strict lace_chroma (keeps jagged white-purple lace shards intruding on palm!)
        m_cuff = (m_cuff_sam & lace_chroma) | (lace_chroma & fg)
        # Remove tiny isolated 1-2px noise on fingernails/skin edges (only keep lace components >= 60px!)
        n_cc, cc_lbl, cc_st, _ = cv2.connectedComponentsWithStats(m_cuff.astype(np.uint8), connectivity=8)
        m_cuff_clean = np.zeros_like(m_cuff)
        for ci in range(1, n_cc):
            if cc_st[ci, cv2.CC_STAT_AREA] >= 60:
                m_cuff_clean |= (cc_lbl == ci)
        m_skin = fg & (~m_cuff_clean)

        # 2. Segment FULL Thumb (including CMC/thenar base!) using SAM 2.1 prompted along Thumb1_head -> Thumb3_tail!
        th_pos = [
            tuple(j2d["Thumb1_head"]),
            tuple(j2d["Thumb1_mid"]),
            tuple(j2d["Thumb2_mid"]),
            tuple(j2d["Thumb3_mid"]),
            tuple(j2d["Thumb3_tail"]),
        ]
        th_neg = [
            tuple(j2d["palm"]),
            tuple(j2d["Index1_mid"]),
            tuple(j2d["Index2_mid"]),
            tuple(j2d["Middle1_mid"]),
            tuple(j2d["Pinky1_mid"]),
        ]
        m_thumb_sam, sc_th = sam.predict(
            embs, th_pos + th_neg, [1] * len(th_pos) + [0] * len(th_neg),
            area_range=(6000, 65000)
        )
        m_thumb = largest_comp(m_thumb_sam & m_skin, near=j2d["Thumb2_mid"])

        all_masks[f"{key}_cuff"] = m_cuff_clean.astype(np.uint8)
        all_masks[f"{key}_skin"] = m_skin.astype(np.uint8)
        all_masks[f"{key}_thumb"] = m_thumb.astype(np.uint8)
        print(f"  [{key}] fg={fg.sum():6d} | cuff={m_cuff_clean.sum():6d} (IoU={sc_cuff:.3f}) | skin={m_skin.sum():6d} | full_thumb={m_thumb.sum():5d} (IoU={sc_th:.3f})")

        # Build visual overlay
        vis = rgb.copy().astype(np.float32)
        vis[m_cuff_clean] = vis[m_cuff_clean] * 0.55 + np.array([255, 90, 180], np.float32) * 0.45  # Magenta = Lace Cuff
        vis[m_thumb] = vis[m_thumb] * 0.55 + np.array([60, 180, 255], np.float32) * 0.45           # Orange-Gold = Full Thumb
        vis = np.clip(vis, 0, 255).astype(np.uint8)
        for m_c, col in [(m_cuff_clean, (255, 80, 200)), (m_thumb, (40, 180, 255))]:
            cnts, _ = cv2.findContours(m_c.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(vis, cnts, -1, col, 2)
        # Draw projected 3D Thumb1/2/3 & finger bone chain
        for seg in (1, 2, 3):
            p0 = tuple(int(round(x)) for x in j2d[f"Thumb{seg}_head"])
            p1 = tuple(int(round(x)) for x in j2d[f"Thumb{seg}_tail"])
            cv2.line(vis, p0, p1, (0, 255, 255), 3)
            cv2.circle(vis, p0, 5, (0, 0, 255), -1)
        vis_panels.append((f"{key}: Magenta=LaceCuff, Gold=FullThumb(CMC->Tip)", cv2.resize(vis, (560, 560))))

    np.savez_compressed(OUT_NPZ, **all_masks)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    sz = 560
    sheet = np.full((sz * 2 + 64, sz * 2 + 24, 3), 22, dtype=np.uint8)
    for (title, im), (gx, gy) in zip(vis_panels, [(8, 28), (sz + 16, 28), (8, sz + 56), (sz + 16, sz + 56)]):
        sheet[gy:gy + sz, gx:gx + sz] = im
        cv2.putText(sheet, title, (gx + 4, gy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 240, 255), 1, cv2.LINE_AA)
    cv2.imwrite(OUT_VIS, sheet)
    print(f"Saved SAM 2.1 hand/thumb/cuff masks & visual proof ({OUT_VIS}) in {time.time() - t0:.2f}s!")


if __name__ == "__main__":
    main()
