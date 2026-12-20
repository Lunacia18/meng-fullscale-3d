"""
19_render_hand_comparison.py
============================
Renders BOTH:
  1. 2x5 BEFORE vs AFTER Color Comparison Sheet:
     renders/Meng_Hand_Before_After_Comparison.png
  2. 2x5 AFTER Grey Clay + World-Space Normal-Map QA Sheet:
     validation/hand_after_clay_normal_qa.png

Across all 5 requested states:
  1. 张开 (Open Splay — Dorsal/Manicure view)
  2. 并拢 (Closed Parallel — VMD Neutral Identity pose, Palmar view)
  3. 握拳 (Clenched Fist — Unified single-plane Thumb opposition, zero pierce)
  4. 指点 (Pointing Gesture — Independent Index + curled Middle/Ring/Pinky + Thumb)
  5. 真实动作排布 t=6.9s (VMD f=340) 双手胸前十指交叉合掌 (Real WAVEFILE Clasp!)

Supports `--compose` flag for running PIL sheet assembly in the scratch venv.
"""

import os
import sys
import math
import time
import numpy as np

WORKSPACE = "/home/este/Projects/Blender/梦-建模"
SCRATCH = "/home/este/.gemini/antigravity/brain/733fe3b9-9aca-4be1-9370-34938b1f9d26/scratch"
BEFORE_BLEND = os.path.join(SCRATCH, "Meng_PreHandRig.blend")
AFTER_BLEND = os.path.join(WORKSPACE, "Meng_Imported_Rigged.blend")
STAGE_BLEND = os.path.join(WORKSPACE, "Meng_MMD_Stage_Scene.blend")
BEFORE_CLASP_PNG = os.path.join(SCRATCH, "hand_diag_t6p9_f206.png")

OUT_COLOR_SHEET = os.path.join(WORKSPACE, "renders", "Meng_Hand_Before_After_Comparison.png")
OUT_QA_SHEET = os.path.join(WORKSPACE, "validation", "hand_after_clay_normal_qa.png")

FINGERS_4 = ["Index", "Middle", "Ring", "Pinky"]

if "--compose" not in sys.argv:
    import bpy
    from mathutils import Vector, Quaternion, Euler
else:
    from PIL import Image, ImageDraw, ImageFont


def make_clay_mat():
    m = bpy.data.materials.new("QA_Clay")
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.74, 0.74, 0.76, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.42
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


def make_norm_mat():
    m = bpy.data.materials.new("QA_Normal")
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    vm = nt.nodes.new("ShaderNodeVectorMath")
    vm.operation = "SCALE"
    vm.inputs["Scale"].default_value = 0.5
    va = nt.nodes.new("ShaderNodeVectorMath")
    va.operation = "ADD"
    va.inputs[1].default_value = (0.5, 0.5, 0.5)
    nt.links.new(geom.outputs["Normal"], vm.inputs[0])
    nt.links.new(vm.outputs["Vector"], va.inputs[0])
    nt.links.new(va.outputs["Vector"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return m


def render_4_poses_for_blend(blend_path, prefix, render_clay_norm=False):
    bpy.ops.wm.open_mainfile(filepath=blend_path)
    scene = bpy.context.scene
    arm_obj = bpy.data.objects["Meng_Armature"]
    mesh_obj = bpy.data.objects["Meng_Mesh"]
    bones = arm_obj.data.bones
    pb = arm_obj.pose.bones

    for o in list(scene.objects):
        if o not in (arm_obj, mesh_obj):
            bpy.data.objects.remove(o, do_unlink=True)

    scene.render.engine = "BLENDER_EEVEE"
    if hasattr(scene.eevee, "use_raytracing"):
        scene.eevee.use_raytracing = False
    scene.eevee.taa_render_samples = 20
    scene.render.resolution_x = 520
    scene.render.resolution_y = 520
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"

    world = bpy.data.worlds.new(f"CmpW_{prefix}")
    scene.world = world
    world.node_tree.nodes.clear()
    wo = world.node_tree.nodes.new("ShaderNodeOutputWorld")
    wb = world.node_tree.nodes.new("ShaderNodeBackground")
    wb.inputs[0].default_value = (0.07, 0.065, 0.135, 1.0)
    world.node_tree.links.new(wb.outputs[0], wo.inputs[0])

    for ln, rot, en in [("CL1", (46, 0, 22), 3.0), ("CL2", (125, 0, -42), 1.5)]:
        ld = bpy.data.lights.new(ln, type="SUN")
        ld.energy = en
        if hasattr(ld, "use_shadow"):
            ld.use_shadow = False
        lo = bpy.data.objects.new(ln, ld)
        scene.collection.objects.link(lo)
        lo.rotation_euler = tuple(math.radians(a) for a in rot)

    cd = bpy.data.cameras.new("CmpCam")
    cd.type = "ORTHO"
    cd.ortho_scale = 0.145
    co_cam = bpy.data.objects.new("CmpCam", cd)
    scene.collection.objects.link(co_cam)
    scene.camera = co_cam

    # Mask ONLY Left Hand + cuff so skirt/legs never block close-ups
    me = mesh_obj.data
    hc_rest = bones["Middle1.L"].head_local.copy() + Vector((0.010, -0.004, -0.010))
    dors_L = (bones["Hand.L"].matrix_local.to_3x3() @ Vector((0, 0, 1))).normalized()
    nv = len(me.vertices)
    co_arr = np.empty(nv * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co_arr)
    co_arr = co_arr.reshape((nv, 3))
    m_v = np.flatnonzero((co_arr[:, 0] > 0.25) & (np.linalg.norm(co_arr - np.array(hc_rest)[None, :], axis=1) < 0.115)).tolist()
    vg_m = mesh_obj.vertex_groups.new(name="_CmpHandMask")
    vg_m.add(m_v, 1.0, "REPLACE")
    mmod = mesh_obj.modifiers.new(name="CmpMask", type="MASK")
    mmod.vertex_group = vg_m.name

    for b in pb:
        b.rotation_mode = "QUATERNION"

    mid_dir = (bones["Middle1.L"].tail_local - bones["Middle1.L"].head_local).normalized()
    curl_sgn = {}
    splay_out_sgn = {}
    for fn in FINGERS_4:
        for seg in (1, 2, 3):
            bn = f"{fn}{seg}.L"
            b = bones[bn]
            m = b.matrix_local.to_3x3()
            fd = (b.tail_local - b.head_local).normalized()
            ds = (m @ Vector((0, 0, 1))).normalized()
            xa = (m @ Vector((1, 0, 0))).normalized()
            curl_sgn[bn] = 1.0 if (Quaternion(xa, math.radians(5)) @ fd).dot(-ds) > fd.dot(-ds) else -1.0
            p_side = mid_dir.cross(ds).normalized()
            f_side_pos = (b.head_local - bones["Middle1.L"].head_local).dot(p_side)
            test_f = Quaternion(ds, math.radians(5)) @ fd
            df_side = (test_f - fd).dot(p_side)
            if fn in ("Index", "Ring", "Pinky"):
                splay_out_sgn[bn] = 1.0 if (df_side * f_side_pos) > 0.0 else -1.0
            else:
                splay_out_sgn[bn] = 1.0

    # Unified single-plane anatomical thumb opposition hinge (eliminates Z-kinks!)
    bt1 = bones["Thumb1.L"]
    th1_d = (bt1.tail_local - bt1.head_local).normalized()
    mid2_h = bones["Middle2.L"].head_local
    tgt_oppose = (-dors_L * 0.56 + (mid2_h - bt1.head_local).normalized() * 0.82).normalized()
    th_hinge_w = th1_d.cross(tgt_oppose).normalized()

    def reset_pose():
        for b in pb:
            b.location = (0, 0, 0)
            b.rotation_quaternion = (1, 0, 0, 0)

    def set_f4(fn, d1, d2, d3, splay_out=0.0):
        for seg, dg in enumerate((d1, d2, d3), 1):
            bn = f"{fn}{seg}.L"
            sp = splay_out_sgn[bn] * splay_out if seg == 1 else 0.0
            pb[bn].rotation_quaternion = Euler((math.radians(curl_sgn[bn] * dg), 0.0, math.radians(sp)), "XYZ").to_quaternion()

    def set_thumb_oppose(d1, d2, d3):
        for seg, dg in [(1, d1), (2, d2), (3, d3)]:
            bn = f"Thumb{seg}.L"
            m = bones[bn].matrix_local.to_3x3()
            qw = Quaternion(th_hinge_w, math.radians(dg))
            pb[bn].rotation_quaternion = (m.inverted() @ qw.to_matrix() @ m).to_quaternion()

    def aim(cam_pos, target):
        co_cam.location = cam_pos
        co_cam.rotation_euler = (target - cam_pos).normalized().to_track_quat("-Z", "Y").to_euler()

    clay_m = make_clay_mat() if render_clay_norm else None
    norm_m = make_norm_mat() if render_clay_norm else None
    orig_mats = [s.material for s in mesh_obj.material_slots]

    def snap(tag):
        bpy.context.view_layer.update()
        fp_c = os.path.join(SCRATCH, f"cmp_{prefix}_{tag}.png")
        for s, om in zip(mesh_obj.material_slots, orig_mats):
            s.material = om
        scene.render.filepath = fp_c
        bpy.ops.render.render(write_still=True)
        if render_clay_norm:
            for s in mesh_obj.material_slots:
                s.material = clay_m
            scene.render.filepath = os.path.join(SCRATCH, f"qa_clay_{tag}.png")
            bpy.ops.render.render(write_still=True)
            for s in mesh_obj.material_slots:
                s.material = norm_m
            scene.render.filepath = os.path.join(SCRATCH, f"qa_norm_{tag}.png")
            bpy.ops.render.render(write_still=True)
            for s, om in zip(mesh_obj.material_slots, orig_mats):
                s.material = om

    # 1. 张开 (Open Splay — Dorsal view showing all 5 fingers spread cleanly + manicure!)
    reset_pose()
    set_f4("Index",  -4, -2, 0, splay_out=13.0 if prefix == "after" else 6.0)
    set_f4("Middle", -4, -2, 0, splay_out=0.0)
    set_f4("Ring",   -4, -2, 0, splay_out=8.0)
    set_f4("Pinky",  -4, -2, 0, splay_out=15.0 if prefix == "after" else 8.0)
    set_thumb_oppose(-12.0, -4.0, 0.0)
    aim(hc_rest + dors_L * 0.28, hc_rest)
    snap("01_open")

    # 2. 并拢 (Closed Parallel — VMD Neutral Identity pose, Palmar view!)
    reset_pose()
    aim(hc_rest - dors_L * 0.28, hc_rest)
    snap("02_closed")

    # 3. 握拳 (Clenched Fist — Tight ergonomic curl + smooth unified single-plane Thumb wrap!)
    reset_pose()
    set_f4("Index",  76, 84, 52)
    set_f4("Middle", 78, 86, 54)
    set_f4("Ring",   80, 86, 54)
    set_f4("Pinky",  80, 84, 50)
    set_thumb_oppose(36.0, 26.0, 32.0)
    aim(hc_rest - dors_L * 0.24 + Vector((-0.02, -0.10, 0.02)), hc_rest + Vector((0, 0, 0.005)))
    snap("03_fist")

    # 4. 指点 (Pointing Gesture — Clean straight Index + curled 3 fingers + opposed Thumb!)
    reset_pose()
    set_f4("Index",  -3, 0, 0, splay_out=0.0)
    set_f4("Middle", 78, 86, 54)
    set_f4("Ring",   80, 86, 54)
    set_f4("Pinky",  80, 84, 50)
    set_thumb_oppose(36.0, 24.0, 28.0)
    aim(hc_rest + dors_L * 0.16 + Vector((-0.05, -0.22, 0.04)), hc_rest + Vector((0.006, 0, -0.005)))
    snap("04_point")


def render_after_clasp_f206():
    """Render panel 5 (Real WAVEFILE t=6.9s clasped hands) in Color + Clay + Normal from Meng_MMD_Stage_Scene.blend."""
    bpy.ops.wm.open_mainfile(filepath=STAGE_BLEND)
    scene = bpy.context.scene
    obj = bpy.data.objects["Meng_Mesh"]
    arm = bpy.data.objects["Meng_Armature"]
    scene.frame_set(206)
    bpy.context.view_layer.update()

    dg = bpy.context.evaluated_depsgraph_get()
    ev_arm = arm.evaluated_get(dg)
    pL = ev_arm.pose.bones["Middle1.L"].head.copy()
    pR = ev_arm.pose.bones["Middle1.R"].head.copy()
    mid = 0.5 * (pL + pR) + Vector((0.0, 0.0, -0.012))

    scene.render.engine = "BLENDER_EEVEE"
    if hasattr(scene.eevee, "use_raytracing"):
        scene.eevee.use_raytracing = False
    scene.eevee.taa_render_samples = 20
    scene.render.resolution_x = 520
    scene.render.resolution_y = 520

    cd = bpy.data.cameras.new("ClaspQA")
    cd.lens = 92
    co = bpy.data.objects.new("ClaspQA", cd)
    scene.collection.objects.link(co)
    scene.camera = co
    co.location = mid + Vector((0.015, -0.34, 0.045))
    co.rotation_euler = (mid - co.location).normalized().to_track_quat("-Z", "Y").to_euler()

    # Color
    scene.render.filepath = os.path.join(SCRATCH, "cmp_after_05_clasp.png")
    bpy.ops.render.render(write_still=True)

    # Clay
    cm = make_clay_mat()
    for s in obj.material_slots:
        s.material = cm
    scene.render.filepath = os.path.join(SCRATCH, "qa_clay_05_clasp.png")
    bpy.ops.render.render(write_still=True)

    # Normal
    nm = make_norm_mat()
    for s in obj.material_slots:
        s.material = nm
    scene.render.filepath = os.path.join(SCRATCH, "qa_norm_05_clasp.png")
    bpy.ops.render.render(write_still=True)


def load_font(size):
    for fp in [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/wenquanyi/wqy-zenhei/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def compose_sheets():
    os.makedirs(os.path.dirname(OUT_COLOR_SHEET), exist_ok=True)
    os.makedirs(os.path.dirname(OUT_QA_SHEET), exist_ok=True)

    f_title = load_font(28)
    f_row = load_font(20)
    f_col = load_font(18)

    col_titles = [
        "1. 张开 (Open + 原立绘美甲)",
        "2. 并拢 (Neutral VMD=0)",
        "3. 握拳 (Clenched Fist)",
        "4. 指点 (Pointing Gesture)",
        "5. 真实 WAVEFILE t=6.9s 合掌",
    ]
    tags = ["01_open", "02_closed", "03_fist", "04_point", "05_clasp"]

    tile = 460
    pad = 14
    hdr = 68
    col_h = 36
    row_lbl_w = 54

    def build_2x5(title, row0_label, row0_col, row0_paths, row1_label, row1_col, row1_paths, out_path):
        W = row_lbl_w + 5 * tile + 6 * pad
        H = hdr + col_h + 2 * tile + 3 * pad
        canvas = Image.new("RGB", (W, H), (18, 20, 28))
        draw = ImageDraw.Draw(canvas)
        draw.text((pad, 18), title, fill=(242, 246, 255), font=f_title)

        for ci, ct in enumerate(col_titles):
            x0 = row_lbl_w + pad + ci * (tile + pad)
            draw.rectangle([x0, hdr, x0 + tile, hdr + col_h], fill=(32, 36, 48))
            draw.text((x0 + 12, hdr + 7), ct, fill=(228, 234, 248), font=f_col)

        for ri, (rlbl, rcol, rpaths) in enumerate([(row0_label, row0_col, row0_paths), (row1_label, row1_col, row1_paths)]):
            y0 = hdr + col_h + pad + ri * (tile + pad)
            draw.rectangle([pad, y0, row_lbl_w, y0 + tile], fill=rcol)
            # Draw vertical characters neatly
            for idx_ch, ch in enumerate(rlbl):
                draw.text((pad + 10, y0 + 140 + idx_ch * 28), ch, fill=(255, 255, 255), font=f_row)
            for ci, fp in enumerate(rpaths):
                x0 = row_lbl_w + pad + ci * (tile + pad)
                im = Image.open(fp).convert("RGB")
                # Center-crop if non-square (e.g. before_t6p9_f206.png is 16:9 -> focus center chest clasp!)
                if im.width != im.height:
                    s = min(im.width, im.height)
                    cx = im.width // 2
                    cy = int(im.height * 0.56)
                    top = max(0, min(im.height - s, cy - s // 2))
                    im = im.crop((cx - s // 2, top, cx + s // 2, top + s))
                im = im.resize((tile, tile), Image.LANCZOS)
                canvas.paste(im, (x0, y0))

        canvas.save(out_path)
        print(f"Saved: {out_path}")

    # 1. Color 2x5 Before-vs-After sheet
    before_paths = [os.path.join(SCRATCH, f"cmp_before_{t}.png") for t in tags[:4]] + [BEFORE_CLASP_PNG]
    after_paths = [os.path.join(SCRATCH, f"cmp_after_{t}.png") for t in tags]
    build_2x5(
        "梦 · 方案A无痕手部移植修复前后对比（CC0四边标准手 + 3D图割袖口分离 + 10片美甲 + 精确VMD解算）",
        "修复前", (135, 48, 56), before_paths,
        "修复后", (38, 118, 92), after_paths,
        OUT_COLOR_SHEET,
    )

    # 2. Grey Clay + Normal Map 2x5 QA sheet (all 5 AFTER states!)
    clay_paths = [os.path.join(SCRATCH, f"qa_clay_{t}.png") for t in tags]
    norm_paths = [os.path.join(SCRATCH, f"qa_norm_{t}.png") for t in tags]
    build_2x5(
        "梦 · 修复后手部几何质量审计（上排：白模 Grey Clay / 下排：世界空间法线 World Normal）",
        "白模图", (75, 84, 102), clay_paths,
        "法线图", (92, 62, 138), norm_paths,
        OUT_QA_SHEET,
    )


def main():
    if "--compose" in sys.argv:
        compose_sheets()
        return
    t0 = time.time()
    print("Rendering BEFORE (Meng_PreHandRig.blend) 4 hand poses...")
    render_4_poses_for_blend(BEFORE_BLEND, "before", render_clay_norm=False)
    print("Rendering AFTER  (Meng_Imported_Rigged.blend) 4 hand poses (Color + Clay + Normal)...")
    render_4_poses_for_blend(AFTER_BLEND, "after", render_clay_norm=True)
    print("Rendering AFTER  (Meng_MMD_Stage_Scene.blend f=206) Real WAVEFILE Clasp (Color + Clay + Normal)...")
    render_after_clasp_f206()
    print(f"All renders complete in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
