#!/usr/bin/env python3
"""
emotion_capture_to_npy.py — turns the app's Emotion Capture files into .npy arrays.

Same idea as console_to_npy.py (signs):
  * the .txt files are the source of truth
  * default = OVERWRITE the output, so re-running on the same files is safe
  * duplicate clips (same member + cam + clip_id, e.g. a file copied twice) are dropped
  * --dry-run only prints the summary

Input  : the *_emotion.txt files from  <phone>/Android/data/.../files/signify_emotion_capture/
Output : <output>/   (one set of arrays for ALL members/cameras/motions together)

    X.npy       (N, 48, 48, 1) float32 0..1     face crop        (same as FER X_*.npy)
    L.npy       (N, 936)       float32          landmarks        (same as FER L_*.npy)
    E.npy       (N, 26)        float32          engineered feats (same function as precompute_engineered_v13.py)
    y.npy       (N,)           int32            7-class label    Angry0 Disgust1 Fear2 Happy3 Neutral4 Sad5 Surprise6
    motion.npy  (N,)           int8             0 still, 1 updown, 2 leftright
    cam.npy     (N,)           int8             0 front, 1 back
    member.npy  (N,)           <U..             member name
    clip.npy    (N,)           int64            clip id  → split by clip/member, never by frame
    pose.npy    (N, 2)         float32          yaw, pitch of that frame
    meta.json                                   counts + class names

Usage:
    python emotion_capture_to_npy.py --dir  ./emotion_files  --output emotion_head_data
    python emotion_capture_to_npy.py --log  vin_front_emotion.txt vin_back_emotion.txt
    python emotion_capture_to_npy.py --dir  ./emotion_files  --dry-run
"""
import argparse
import base64
import glob
import json
import os
import sys
from collections import Counter

import numpy as np

START, END = "===EMO_CLIP_START===", "===EMO_CLIP_END==="
CLASSES7 = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
MOTIONS = ["still", "updown", "leftright"]
CAMS = ["front", "back"]
GROUP_MAP = np.array([1, 1, 1, 0, 3, 1, 2], dtype=np.int32)
CLASS_NAMES4 = ["Positive", "Negative", "Surprise", "Neutral"]

CROP, LM = 48 * 48, 936
FRAME_BYTES = CROP + LM * 4 + 8          # 6056 — must match the app
NUM_LANDMARKS = 468
MIN_FRAMES_GOOD = 30                      # warn if an emotion x motion has fewer


# ── engineered features: EXACT copy of precompute_engineered_v13.py ───────────
def engineered_features_numpy(L_936):
    lm = L_936.reshape(-1, NUM_LANDMARKS, 2).astype(np.float32)
    center = lm.mean(axis=1, keepdims=True)
    c = lm - center
    max_d = np.linalg.norm(c, axis=-1).max(axis=1, keepdims=True)[..., None] + 1e-6
    n = c / max_d

    def dist(a, b):
        return np.linalg.norm(n[:, a] - n[:, b], axis=-1) + 1e-6

    def y(i):
        return n[:, i, 1]

    left_ear_num = dist(159, 145);  left_ear_den = dist(33, 133)
    right_ear_num = dist(386, 374); right_ear_den = dist(362, 263)
    left_ear = left_ear_num / left_ear_den
    right_ear = right_ear_num / right_ear_den
    mouth_h = dist(13, 14)
    mouth_w = dist(61, 291)
    mar = mouth_h / mouth_w
    mouth_center_y = (y(13) + y(14)) / 2.0
    corners_avg = (y(61) + y(291)) / 2.0
    mouth_curve = mouth_center_y - corners_avg
    lb_above = y(159) - y(105)
    rb_above = y(386) - y(334)
    face_aspect = dist(10, 152) / dist(234, 454)
    eye_avg_y = (y(159) + y(386)) / 2.0
    nose_vs_eyes = y(1) - eye_avg_y
    feats = np.stack([
        left_ear, right_ear, mar, mouth_curve,
        dist(61, 133), dist(291, 362), dist(105, 159), dist(334, 386), dist(107, 336),
        lb_above, rb_above, face_aspect, dist(1, 13), dist(152, 14), dist(172, 397), dist(93, 323),
        nose_vs_eyes, np.abs(left_ear - right_ear), np.abs(y(61) - y(291)),
        np.abs(lb_above - rb_above), left_ear_den / right_ear_den, corners_avg - y(1),
        (dist(107, 1) + dist(336, 1)) / 2.0, mouth_w, mouth_h, left_ear_den,
    ], axis=-1).astype(np.float32)
    return feats


# ── parser ────────────────────────────────────────────────────────────────────
def parse_file(path):
    """yield one dict per complete clip"""
    text = open(path, encoding="utf-8").read()
    for part in text.split(START)[1:]:
        if END not in part or "data_b64:" not in part:
            print(f"⚠️  incomplete clip skipped in {os.path.basename(path)}")
            continue
        head, rest = part.split("data_b64:", 1)
        meta = {}
        for line in head.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                meta[k.strip()] = v.strip()
        try:
            raw = base64.b64decode("".join(rest.split(END)[0].split()))
            fb, n = int(meta["frame_bytes"]), int(meta["frames"])
            if fb != FRAME_BYTES or len(raw) != fb * n:
                raise ValueError(f"size {len(raw)} != {fb}*{n}")
            a = np.frombuffer(raw, dtype=np.uint8).reshape(n, fb)
            crops = a[:, :CROP].reshape(n, 48, 48, 1).astype(np.float32) / 255.0
            lms = np.frombuffer(a[:, CROP:CROP + LM * 4].tobytes(), dtype="<f4").reshape(n, LM)
            pose = np.frombuffer(a[:, CROP + LM * 4:].tobytes(), dtype="<f4").reshape(n, 2)
        except Exception as e:
            print(f"⚠️  decode failed (clip {meta.get('clip_id')}): {e}")
            continue
        label = meta.get("label", "")
        if label not in CLASSES7 or meta.get("motion") not in MOTIONS:
            print(f"⚠️  unknown label/motion '{label}'/'{meta.get('motion')}' — skipped")
            continue
        yield dict(meta=meta, crops=crops, lms=lms.astype(np.float32), pose=pose.astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", help="folder with *_emotion.txt files")
    ap.add_argument("--log", nargs="+", help="one or more *_emotion.txt files")
    ap.add_argument("--output", default="emotion_head_data")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    files = []
    if args.dir:
        files += sorted(glob.glob(os.path.join(args.dir, "*_emotion.txt")))
    if args.log:
        files += args.log
    if not files:
        print("❌ Need --dir or --log"); sys.exit(1)

    seen, clips = set(), []
    for f in files:
        before = len(clips)
        for c in parse_file(f):
            m = c["meta"]
            key = (m.get("member"), m.get("cam"), m.get("clip_id"))
            if key in seen:
                print(f"↪ duplicate clip dropped: {key}")
                continue
            seen.add(key)
            clips.append(c)
        print(f"📄 {os.path.basename(f)}: {len(clips) - before} clips")
    if not clips:
        print("⚠️  Nothing to save."); return

    # drop dead frames (all-black crop or non-finite landmarks)
    Xs, Ls, ys, mos, cams, mems, cids, poses = [], [], [], [], [], [], [], []
    dropped = 0
    for c in clips:
        m = c["meta"]
        ok = (c["crops"].reshape(len(c["crops"]), -1).mean(axis=1) > 0.01) & np.isfinite(c["lms"]).all(axis=1)
        dropped += int((~ok).sum())
        k = int(ok.sum())
        if k == 0:
            continue
        Xs.append(c["crops"][ok]); Ls.append(c["lms"][ok]); poses.append(c["pose"][ok])
        ys += [CLASSES7.index(m["label"])] * k
        mos += [MOTIONS.index(m["motion"])] * k
        cams += [CAMS.index(m["cam"]) if m.get("cam") in CAMS else 0] * k
        mems += [m.get("member", "unknown")] * k
        cids += [int(m.get("clip_id", 0))] * k

    X = np.concatenate(Xs); L = np.concatenate(Ls); pose = np.concatenate(poses)
    y = np.array(ys, np.int32); motion = np.array(mos, np.int8); cam = np.array(cams, np.int8)
    member = np.array(mems); clip = np.array(cids, np.int64)

    print(f"\n📊 {len(clips)} clips → {len(y)} frames  ({dropped} dead frames dropped)")
    print("\n📋 frames per emotion x motion (all members/cameras):")
    print(f"{'':10s}{'still':>8s}{'updown':>8s}{'leftright':>10s}")
    low = []
    for e, name in enumerate(CLASSES7):
        row = [int(((y == e) & (motion == m)).sum()) for m in range(3)]
        print(f"{name:10s}{row[0]:8d}{row[1]:8d}{row[2]:10d}")
        low += [(name, MOTIONS[m]) for m in range(3) if row[m] < MIN_FRAMES_GOOD]
    print("\n📋 frames per member + camera:")
    for (mb, cm), n in sorted(Counter(zip(member.tolist(), cam.tolist())).items()):
        print(f"   {mb:>12} | {CAMS[cm]:>5} | {n}")
    print("\n📋 4-class view (what the app uses):",
          {CLASS_NAMES4[g]: int((GROUP_MAP[y] == g).sum()) for g in range(4)})
    if low:
        print(f"\n⚠️  fewer than {MIN_FRAMES_GOOD} frames: " + ", ".join(f"{a}/{b}" for a, b in low))

    if args.dry_run:
        print("\n✅ Dry run — nothing written."); return

    print("\n⚙️  computing engineered features (same function as precompute_engineered_v13.py)…")
    E = engineered_features_numpy(L)
    bad = int((~np.isfinite(E)).sum())
    if bad:
        print(f"⚠️  {bad} NaN/Inf in E — check the landmarks")
    os.makedirs(args.output, exist_ok=True)
    for name, arr in [("X", X), ("L", L), ("E", E), ("y", y), ("motion", motion),
                      ("cam", cam), ("member", member), ("clip", clip), ("pose", pose)]:
        np.save(os.path.join(args.output, f"{name}.npy"), arr)
    with open(os.path.join(args.output, "meta.json"), "w") as f:
        json.dump(dict(classes7=CLASSES7, motions=MOTIONS, cams=CAMS, frames=int(len(y)),
                       clips=len(clips), members=sorted(set(member.tolist()))), f, indent=2)
    print(f"\n🔄 OVERWRITE → {args.output}/  X{X.shape} L{L.shape} E{E.shape}")
    print("✅ Done. Next: fine-tune script (send me a first real capture and I'll match it).")


if __name__ == "__main__":
    main()