#!/usr/bin/env python3
"""
hand_span_report.py — compare HAND SIZE and HAND SHAPE across members / phones / cameras
from the sign capture .txt files (the same files console_to_npy.py reads).

    python hand_span_report.py vincent_back.txt jonathan_back.txt mark_back.txt
    python hand_span_report.py --dir captures/                 # every *.txt in a folder
    python hand_span_report.py --dir captures/ --label HELLO   # same sign only (fair comparison)
    python hand_span_report.py --dir captures/ --csv report.csv

Read-only: nothing is written except the optional --csv.

What it measures, per (member, camera), for every hand that is present in a frame
(landmark coordinates exactly as the model sees them, i.e. after the app's rotation):

  span      wrist(0) -> middle-finger base(9) distance. This is the "hand span" the app
            and the v6sb hand-shape normalisation use. Bigger = hand closer / bigger hand.
  palm/sp   palm width (5 -> 17) divided by span        } scale-free SHAPE numbers:
  mid/sp    middle finger length (9 -> 12) / span        } these do not change when the
  idx/sp    index finger length (5 -> 8) / span          } hand moves closer or farther,
  pnk/sp    pinky finger length (17 -> 20) / span        } so differences here are real
  thb/sp    wrist -> thumb tip (0 -> 4) / span           } hand-shape / phone differences.

Shape numbers also change with hand pose (a closed fist is shorter than an open hand),
so compare shapes with --label (same sign) when you can.
"""
import argparse
import base64
import csv
import glob
import os
import re
import sys
from collections import defaultdict

import numpy as np

_PREFIX = [re.compile(r'flutter\s*\(\s*\d+\):\s*(.*)'), re.compile(r'flutter\s*:\s*(.*)')]


def strip_prefix(line):
    line = line.strip()
    for p in _PREFIX:
        m = p.search(line)
        if m:
            return m.group(1).strip()
    return line


def parse_clips(path):
    """Same format as console_to_npy.py: ===CLIP_START=== meta lines, data_b64:, ===CLIP_END===."""
    base = re.sub(r'\.txt$', '', os.path.basename(path))
    parts = base.split('_')
    default_member = parts[0] if len(parts) >= 2 else 'unknown'
    in_clip = in_b64 = False
    meta, b64 = {}, []
    with open(path, errors='replace') as f:
        for raw in f:
            line = strip_prefix(raw)
            if line == '===CLIP_START===':
                in_clip, in_b64, meta, b64 = True, False, {}, []
            elif line == '===CLIP_END===':
                if in_clip and meta.get('label') and b64:
                    try:
                        arr = np.frombuffer(base64.b64decode(''.join(b64)), dtype=np.float32).reshape(30, 252)
                        meta.setdefault('member', default_member)
                        meta.setdefault('cam', 'unknown')
                        meta['seq'] = arr
                        yield dict(meta)
                    except Exception as e:
                        print(f'  decode failed in {path}: {e}', file=sys.stderr)
                in_clip = in_b64 = False
            elif in_clip:
                if not in_b64:
                    if line == 'data_b64:':
                        in_b64 = True
                    elif '=' in line:
                        k, v = line.split('=', 1)
                        meta[k.strip()] = v.strip()
                elif line:
                    b64.append(line)


def hand_measures(seq):
    """seq (30,252) -> list of per-hand-frame dicts (only frames where a hand slot is non-zero)."""
    pos = seq[:, :126].reshape(30, 2, 21, 3)
    out = []
    for t in range(30):
        for h in range(2):
            p = pos[t, h, :, :2]
            if not np.abs(pos[t, h]).sum() > 0:
                continue

            def d(a, b):
                return float(np.linalg.norm(p[a] - p[b]))
            span = d(0, 9)
            if span < 1e-4:
                continue
            out.append(dict(
                span=span, palm=d(5, 17) / span, mid=d(9, 12) / span, idx=d(5, 8) / span,
                pnk=d(17, 20) / span, thb=d(0, 4) / span, two=int((np.abs(pos[t, 0]).sum() > 0) and (np.abs(pos[t, 1]).sum() > 0)),
            ))
    return out


def q(a, p):
    return float(np.percentile(a, p)) if len(a) else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='*')
    ap.add_argument('--dir')
    ap.add_argument('--label', help='only clips of this label (fair shape comparison)')
    ap.add_argument('--small', type=float, default=0.10, help='span below this counts as a small/far hand (default 0.10)')
    ap.add_argument('--csv')
    a = ap.parse_args()

    files = list(a.files)
    if a.dir:
        files += sorted(glob.glob(os.path.join(a.dir, '*.txt')))
    if not files:
        print('Need files or --dir'); sys.exit(1)

    groups = defaultdict(list)       # (member, cam) -> list of per-hand-frame dicts
    clips_n = defaultdict(int)
    clip_frames = defaultdict(int)
    file_stats = {}                  # file -> {member, cam set, clips, labels set}
    for fpath in files:
        fs = file_stats.setdefault(fpath, dict(member='?', cams=set(), clips=0, labels=set()))
        for c in parse_clips(fpath):
            # totals count EVERY clip in the file, even when --label is used
            fs['member'] = c['member']; fs['cams'].add(c['cam'])
            fs['clips'] += 1; fs['labels'].add(c['label'])
            if a.label and c['label'] != a.label:
                continue
            key = (c['member'], c['cam'])
            clips_n[key] += 1
            clip_frames[key] += 30
            groups[key].extend(hand_measures(c['seq']))

    # ---- totals: one line per .txt file, then per member, then everything ----
    print('\nTOTALS PER FILE (all clips, whatever the label)')
    th = f"{'file':<34} {'member':>10} {'cam':>6} {'clips':>6} {'signs':>6}"
    print(th); print('-' * len(th))
    per_member = defaultdict(lambda: [0, set()])
    for fpath, fs in file_stats.items():
        print(f"{os.path.basename(fpath)[:34]:<34} {fs['member']:>10} {'/'.join(sorted(fs['cams'])) or '-':>6} {fs['clips']:>6} {len(fs['labels']):>6}")
        per_member[fs['member']][0] += fs['clips']
        per_member[fs['member']][1] |= fs['labels']
    print('\nTOTALS PER MEMBER (front + back together)')
    for m in sorted(per_member):
        print(f"  {m:>10}: {per_member[m][0]:>6} clips, {len(per_member[m][1])} different signs")
    print(f"  {'ALL':>10}: {sum(v[0] for v in per_member.values()):>6} clips in {len(file_stats)} file(s)")

    if not groups:
        print('\nNo clips found' + (f' for label {a.label}' if a.label else '')); sys.exit(1)

    title = f"label={a.label}" if a.label else "all labels"
    print(f"\nHAND SPAN + SHAPE per member/camera  ({title})")
    print('span = wrist->middle base in model coordinates; ratios are scale-free\n')
    hdr = f"{'member':>10} {'cam':>5} {'clips':>5} {'hands':>6} {'2hand%':>6} | {'span p10':>8} {'median':>7} {'p90':>6} {'<small%':>7} | {'palm/sp':>7} {'mid/sp':>6} {'idx/sp':>6} {'pnk/sp':>6} {'thb/sp':>6}"
    print(hdr)
    print('-' * len(hdr))
    rows = []
    for key in sorted(groups):
        g = groups[key]
        if not g:
            continue
        sp = np.array([x['span'] for x in g])
        row = dict(member=key[0], cam=key[1], clips=clips_n[key], hands=len(g),
                   two=100 * np.mean([x['two'] for x in g]),
                   p10=q(sp, 10), med=q(sp, 50), p90=q(sp, 90), small=100 * np.mean(sp < a.small),
                   palm=q([x['palm'] for x in g], 50), mid=q([x['mid'] for x in g], 50),
                   idx=q([x['idx'] for x in g], 50), pnk=q([x['pnk'] for x in g], 50),
                   thb=q([x['thb'] for x in g], 50))
        rows.append(row)
        print(f"{row['member']:>10} {row['cam']:>5} {row['clips']:>5} {row['hands']:>6} {row['two']:>5.0f}% | "
              f"{row['p10']:>8.3f} {row['med']:>7.3f} {row['p90']:>6.3f} {row['small']:>6.1f}% | "
              f"{row['palm']:>7.3f} {row['mid']:>6.3f} {row['idx']:>6.3f} {row['pnk']:>6.3f} {row['thb']:>6.3f}")

    # ---- plain-language verdict, per camera (compare only like with like) ----
    print()
    for cam in sorted({r['cam'] for r in rows}):
        rs = [r for r in rows if r['cam'] == cam]
        if len(rs) < 2:
            print(f"[{cam}] only one member — nothing to compare yet")
            continue
        meds = np.array([r['med'] for r in rs])
        allmed = float(np.median(meds))
        print(f"[{cam}] span median across members: {meds.min():.3f} .. {meds.max():.3f} (middle {allmed:.3f})")
        for r in rs:
            dev = 100 * (r['med'] / allmed - 1)
            flag = '  <-- noticeably different' if abs(dev) > 20 else ''
            print(f"    {r['member']:>10}: span {dev:+.0f}% vs middle{flag}")
        for name, k in (('palm width', 'palm'), ('middle finger', 'mid'), ('index finger', 'idx'), ('pinky', 'pnk'), ('thumb', 'thb')):
            v = np.array([r[k] for r in rs]); m = float(np.median(v))
            spread = 100 * (v.max() - v.min()) / m
            if spread > 10:
                who = rs[int(np.argmax(np.abs(v - m)))]['member']
                print(f"    shape: {name} ratio differs {spread:.0f}% between members (most different: {who})")
    print()

    if a.csv:
        with open(a.csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f'saved {a.csv}')


if __name__ == '__main__':
    main()