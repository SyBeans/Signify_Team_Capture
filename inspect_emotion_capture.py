"""
inspect_emotion_capture.py — check the files from the app's Emotion Capture screen.

Usage:
    python inspect_emotion_capture.py  <file_or_folder> [more files...]  [--sheet out.png]

Prints how many frames you have for every  emotion x motion  (per member + camera)
and, with --sheet, saves a picture of sample face crops so you can see that the
crops really are faces and the labels look right.
"""
import sys, base64, glob, os
import numpy as np

START, END = "===EMO_CLIP_START===", "===EMO_CLIP_END==="
CROP, LM = 48 * 48, 936

def parse_file(path):
    text = open(path, encoding="utf-8").read()
    clips = []
    for part in text.split(START)[1:]:
        if END not in part or "data_b64:" not in part:
            print(f"  (skipping an incomplete clip in {os.path.basename(path)})")
            continue
        head, rest = part.split("data_b64:", 1)
        meta = {}
        for line in head.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                meta[k.strip()] = v.strip()
        b64 = rest.split(END)[0]
        raw = base64.b64decode("".join(b64.split()))
        fb = int(meta["frame_bytes"]); n = int(meta["frames"])
        if len(raw) != fb * n or fb != CROP + LM * 4 + 8:
            print(f"  ⚠ bad size in clip {meta.get('clip_id')}: {len(raw)} bytes, expected {fb}*{n}")
            continue
        a = np.frombuffer(raw, dtype=np.uint8).reshape(n, fb)
        crops = a[:, :CROP].reshape(n, 48, 48)
        lms = np.frombuffer(a[:, CROP:CROP + LM * 4].tobytes(), dtype="<f4").reshape(n, LM)
        pose = np.frombuffer(a[:, CROP + LM * 4:].tobytes(), dtype="<f4").reshape(n, 2)
        clips.append(dict(meta=meta, crops=crops, lms=lms, pose=pose))
    return clips

def main():
    args = sys.argv[1:]
    sheet = None
    if "--sheet" in args:
        i = args.index("--sheet"); sheet = args[i + 1]; del args[i:i + 2]
    files = []
    for a in args:
        files += sorted(glob.glob(os.path.join(a, "*_emotion.txt"))) if os.path.isdir(a) else [a]
    if not files:
        sys.exit("no files given")
    clips = []
    for f in files:
        print("reading", f)
        clips += parse_file(f)

    table = {}
    for c in clips:
        m = c["meta"]
        key = (m["member"], m["cam"], m["label"], m["motion"])
        table[key] = table.get(key, 0) + c["crops"].shape[0]
    print(f"\n{len(clips)} clips, {sum(table.values())} frames\n")
    for (member, cam), _ in sorted({(k[0], k[1]): 0 for k in table}.items()):
        print(f"== {member} / {cam}")
        print(f"{'':10s}{'still':>8s}{'updown':>8s}{'leftright':>10s}")
        for emo in ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]:
            row = [table.get((member, cam, emo, mo), 0) for mo in ("still", "updown", "leftright")]
            print(f"{emo:10s}{row[0]:8d}{row[1]:8d}{row[2]:10d}")
    # pose ranges (is the head really moving?)
    for mo in ("still", "updown", "leftright"):
        ys = np.concatenate([c["pose"][:, 0] for c in clips if c["meta"]["motion"] == mo] or [np.zeros(1)])
        ps = np.concatenate([c["pose"][:, 1] for c in clips if c["meta"]["motion"] == mo] or [np.zeros(1)])
        print(f"pose {mo:10s} yaw range {ys.min():+.2f}..{ys.max():+.2f}   pitch range {ps.min():+.3f}..{ps.max():+.3f}")

    if sheet:
        from PIL import Image
        rows = []
        for emo in ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]:
            tiles = []
            for mo in ("still", "updown", "leftright"):
                cs = [c for c in clips if c["meta"]["label"] == emo and c["meta"]["motion"] == mo]
                if cs:
                    c = cs[0]; idx = np.linspace(0, len(c["crops"]) - 1, 4).astype(int)
                    tiles += [c["crops"][i] for i in idx]
                else:
                    tiles += [np.zeros((48, 48), np.uint8)] * 4
            rows.append(np.concatenate(tiles, axis=1))
        Image.fromarray(np.concatenate(rows, axis=0)).resize((12 * 48 * 2, 7 * 48 * 2), Image.NEAREST).save(sheet)
        print("saved", sheet, " (rows = emotions, columns = still x4 | updown x4 | leftright x4)")

if __name__ == "__main__":
    main()