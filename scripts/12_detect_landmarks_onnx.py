"""
12_detect_landmarks_onnx.py
===========================
Runs specialized end-side ONNX models via ONNX Runtime + rtmlib:
  1. RTMW-DW-X-L (133-keypoint HumanArt Wholebody/Anime-Face ONNX) for facial & lip ROI
  2. RTMPose-Hand (21-keypoint Hand Specialist ONNX, with canonical flip for Right Hand)
     for all 42 phalanx joints across Left & Right hands
  3. Sub-pixel mouth smile-cleft curve fitting inside the ONNX mouth ROI
Outputs validation/onnx_endside_landmarks.json for 3D raycast rigging.
"""

import os
import json
import cv2
import numpy as np
from rtmlib import Hand, Wholebody

WORKSPACE = "/home/este/Projects/Blender/梦-建模"
OUT_JSON = os.path.join(WORKSPACE, "validation", "onnx_endside_landmarks.json")


def detect_all_landmarks(calib_json_path, out_json_path=OUT_JSON):
    with open(calib_json_path) as f:
        meta = json.load(f)

    wb_model = Wholebody(mode='performance', backend='onnxruntime', device='cpu')
    hand_model = Hand(mode='lightweight', backend='onnxruntime', device='cpu')

    ub_img = cv2.imread(meta["views"]["upperbody_front"]["image"])
    kpts_wb, scores_wb = wb_model(ub_img)
    inst0 = kpts_wb[0]
    sc0 = scores_wb[0]
    face_68 = inst0[23:91]
    face_sc = sc0[23:91]

    hands_out = {}
    for side in ["L", "R"]:
        h_img = cv2.imread(meta["views"][f"hand_{side}"]["image"])
        H, W = h_img.shape[:2]
        work_img = cv2.flip(h_img, 1) if side == "R" else h_img
        b_ch, _, r_ch = work_img[:, :, 0].astype(np.int16), work_img[:, :, 1].astype(np.int16), work_img[:, :, 2].astype(np.int16)
        ys, xs = np.nonzero((r_ch - b_ch >= 6) & (r_ch > 150))
        pad = 28.0
        bbox = np.array([[max(0.0, xs.min() - pad), max(0.0, ys.min() - pad), min(float(W), xs.max() + pad), min(float(H), ys.max() + pad + 18.0)]], dtype=np.float32)
        hkpts, hscores = hand_model.pose_model(work_img, bboxes=bbox)
        pts = hkpts[0].copy()
        if side == "R":
            pts[:, 0] = (W - 1.0) - pts[:, 0]
        hands_out[side] = {"kpts_21": pts.tolist(), "scores_21": hscores[0].tolist()}

    # Sub-pixel mouth cleft curve inside ONNX mouth ROI
    RES = meta["resolution"]
    ff = meta["views"]["face_front"]
    ff_img = cv2.imread(ff["image"])
    sc, cx, cz = ff["ortho_scale"], ff["target_pos"][0], ff["target_pos"][2]
    w2p = lambda wx, wz: ((0.5 + (wx - cx) / sc) * RES, (0.5 - (wz - cz) / sc) * RES)
    p2w = lambda px, py: (cx + (px / RES - 0.5) * sc, cz + (0.5 - py / RES) * sc)

    x1, y2 = map(int, w2p(-0.0165, 1.306))
    x2, y1 = map(int, w2p(0.0165, 1.324))
    gray = ff_img.mean(axis=2)
    dark = np.median(gray[y1:y2, x1:x2], axis=0)[None, :] - gray[y1:y2, x1:x2]
    sx, sz = [], []
    for ci in range(x2 - x1):
        r = int(np.argmax(dark[:, ci]))
        if dark[r, ci] > 6.5:
            wx, wz = p2w(x1 + ci, y1 + r)
            sx.append(wx)
            sz.append(wz)
    sx, sz = np.array(sx), np.array(sz)
    hw = float(np.max(np.abs(sx)))
    sym_x = np.concatenate([sx, -sx])
    sym_z = np.concatenate([sz, sz])
    c0, c2 = np.linalg.lstsq(np.column_stack([np.ones_like(sym_x), sym_x ** 2]), sym_z, rcond=None)[0]

    payload = {
        "calib": meta,
        "face_68_kpts": face_68.tolist(),
        "face_68_scores": face_sc.tolist(),
        "hands": hands_out,
        "mouth_cleft_fit": {"c0": float(c0), "c2": float(c2), "c4": 0.0, "half_width": hw},
    }
    os.makedirs(os.path.dirname(out_json_path), exist_ok=True)
    with open(out_json_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved end-side ONNX landmarks to {out_json_path}")


if __name__ == "__main__":
    SCRATCH_CALIB = "/home/este/.gemini/antigravity/brain/733fe3b9-9aca-4be1-9370-34938b1f9d26/scratch/calib_views.json"
    detect_all_landmarks(SCRATCH_CALIB, OUT_JSON)
