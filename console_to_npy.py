#!/usr/bin/env python3
"""
console_to_npy.py (v2) — persistent files + overwrite mode (no duplicates).

Default: OVERWRITE — the .txt is the source of truth. Re-processing the
same file replaces the .npy for that (member, cam, label) instead of
appending, so running it twice on the same file is safe.

Add --append if you want the old append behaviour.

Routing:
    custom_data/phone_<cam>_<member>/<LABEL>/X.npy     (custom + REST)
    team_data/phone_<cam>_<member>_old/{X,y}.npy       (FSL-105 guard clips)

Both layouts are picked up by merge_custom_signs.py with no changes.
"""
import argparse
import base64
import json
import os
import re
import sys
from collections import Counter

import numpy as np

# ── label table ────────────────────────────────────────────────────────────
LABELS_CANDIDATES = [
    "labels.json",
    "../Signify_Model/landmarks/merged/master_labels.json",
    "../Signify_Model/landmarks/hand/labels.json",
]
LABELS_JSON = next((p for p in LABELS_CANDIDATES if os.path.exists(p)), None)
if LABELS_JSON is None:
    print("❌ Could not find labels.json"); sys.exit(1)

with open(LABELS_JSON) as f:
    ALL_LABELS = json.load(f)

FSL_MAX_ID = 104        # 0–104 = FSL-105
REST_ID = 105           # pinned
CUSTOM_START = 106


def label_to_id(label: str):
    """Exact match first, then normalized (strip whitespace — handles 'NINE ')."""
    if label in ALL_LABELS:
        return ALL_LABELS.index(label)
    stripped = label.strip()
    for i, l in enumerate(ALL_LABELS):
        if l.strip() == stripped:
            return i
    return None


# ── log line cleanup ───────────────────────────────────────────────────────
_PREFIX_PATTERNS = [
    re.compile(r'flutter\s*\(\s*\d+\):\s*(.*)'),
    re.compile(r'flutter\s*:\s*(.*)'),
]


def strip_prefix(line: str) -> str:
    line = line.strip()
    for pat in _PREFIX_PATTERNS:
        m = pat.search(line)
        if m:
            return m.group(1).strip()
    return line


def parse_member_from_filename(path: str) -> str:
    base = os.path.basename(path)
    base = re.sub(r'\.txt$', '', base)
    parts = base.split('_')
    return parts[0] if len(parts) >= 2 else 'unknown'


# ── parser ─────────────────────────────────────────────────────────────────
def parse_clips(lines, default_member='unknown'):
    in_clip = False
    in_b64 = False
    meta = {}
    b64_parts = []

    def finish():
        if not meta.get('label') or not b64_parts:
            return None
        try:
            raw = base64.b64decode(''.join(b64_parts))
            arr = np.frombuffer(raw, dtype=np.float32).reshape(30, 252)
        except Exception as e:
            print(f"⚠️  decode failed (label={meta.get('label')}): {e}")
            return None
        meta['sequence'] = arr
        meta.setdefault('member', default_member)
        meta.setdefault('cam', 'unknown')
        return dict(meta)

    for raw_line in lines:
        line = strip_prefix(raw_line)

        if line == '===CLIP_START===':
            in_clip, in_b64 = True, False
            meta, b64_parts = {}, []
        elif line == '===CLIP_END===':
            if in_clip:
                clip = finish()
                if clip is not None:
                    yield clip
            in_clip, in_b64 = False, False
            meta, b64_parts = {}, []
        elif in_clip:
            if not in_b64:
                if line == 'data_b64:':
                    in_b64 = True
                elif '=' in line:
                    k, v = line.split('=', 1)
                    meta[k.strip()] = v.strip()
            elif line:
                b64_parts.append(line)


# ── writer ─────────────────────────────────────────────────────────────────
def save_clips(clips, output_root='.', append=False):
    custom = {}       # (cam, member, label) -> [seq, ...]
    old_fsl = {}      # (cam, member) -> [(seq, id), ...]

    for c in clips:
        lid = label_to_id(c['label'])
        if lid is None:
            print(f"⚠️  Unknown label '{c['label']}' — skipping")
            continue
        cam = c.get('cam', 'unknown')
        member = c.get('member', 'unknown')
        if lid <= FSL_MAX_ID:
            old_fsl.setdefault((cam, member), []).append((c['sequence'], lid))
        else:
            custom.setdefault((cam, member, c['label']), []).append(c['sequence'])

    # custom + REST → custom_data/phone_<cam>_<member>/<LABEL>/X.npy
    for (cam, member, label), seqs in custom.items():
        folder = os.path.join(output_root, 'custom_data',
                              f'phone_{cam}_{member}', label)
        os.makedirs(folder, exist_ok=True)
        x_path = os.path.join(folder, 'X.npy')

        new_arr = np.stack(seqs, axis=0).astype(np.float32)
        if append and os.path.exists(x_path):
            old = np.load(x_path)
            combined = np.concatenate([old, new_arr], axis=0)
            print(f"➕ {cam:>5} | {member:>10} | {label:<22} | "
                  f"+{len(new_arr):>3} → {len(combined):>4}")
        else:
            combined = new_arr
            action = "🔄" if os.path.exists(x_path) else "🆕"
            print(f"{action} {cam:>5} | {member:>10} | {label:<22} | "
                  f"{len(new_arr):>3}")
        np.save(x_path, combined)

        with open(os.path.join(folder, 'progress.json'), 'w') as f:
            json.dump({'completed': True, 'total_samples': len(combined)}, f)

    # old FSL → team_data/phone_<cam>_<member>_old/{X,y}.npy
    for (cam, member), items in old_fsl.items():
        folder = os.path.join(output_root, 'team_data',
                              f'phone_{cam}_{member}_old')
        os.makedirs(folder, exist_ok=True)
        x_path = os.path.join(folder, 'X.npy')
        y_path = os.path.join(folder, 'y.npy')

        new_x = np.stack([s for s, _ in items], axis=0).astype(np.float32)
        new_y = np.array([i for _, i in items], dtype=np.int32)

        if append and os.path.exists(x_path):
            old_x = np.load(x_path); old_y = np.load(y_path)
            combined_x = np.concatenate([old_x, new_x], axis=0)
            combined_y = np.concatenate([old_y, new_y], axis=0)
            print(f"➕ {cam:>5} | {member:>10} | FSL-105 (old)           | "
                  f"+{len(new_x):>3} → {len(combined_x):>4}")
        else:
            combined_x, combined_y = new_x, new_y
            action = "🔄" if os.path.exists(x_path) else "🆕"
            print(f"{action} {cam:>5} | {member:>10} | FSL-105 (old)           | "
                  f"{len(new_x):>3}")
        np.save(x_path, combined_x)
        np.save(y_path, combined_y)


# ── main ───────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--log', help='Path to log file')
    ap.add_argument('--stdin', action='store_true', help='Read from stdin')
    ap.add_argument('--output', default='.', help='Output root (default cwd)')
    ap.add_argument('--append', action='store_true',
                    help='Append to existing .npy instead of overwriting. '
                         'Default = OVERWRITE (safe to re-process the same file).')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    if args.stdin:
        lines = sys.stdin
        default_member = 'unknown'
    elif args.log:
        with open(args.log) as f:
            lines = f.readlines()
        default_member = parse_member_from_filename(args.log)
    else:
        print("❌ Need --log or --stdin"); sys.exit(1)

    clips = list(parse_clips(lines, default_member=default_member))
    print(f"\n📊 Parsed {len(clips)} clips")
    if not clips:
        print("⚠️  Nothing to save."); return

    summary = Counter(
        (c.get('member', '?'), c.get('cam', '?'), c['label']) for c in clips)
    print("\n📋 By member + camera + label:")
    for (member, cam, label), n in sorted(summary.items()):
        print(f"   {member:>10} | {cam:>5} | {label:<22} | {n}")

    if args.dry_run:
        print("\n✅ Dry run — nothing written."); return

    mode = "APPEND" if args.append else "OVERWRITE"
    print(f"\n💾 Save mode: {mode}")
    save_clips(clips, args.output, append=args.append)

    print("\n✅ Done. Next:")
    print("   python merge_custom_signs.py")
    print("   python train/train_model_v5.py")
    print("   python convert_v5_tflite.py   # then copy master_labels.json → assets/models/labels.json")


if __name__ == '__main__':
    main()