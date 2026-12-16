"""
merge_custom_signs.py (v3 — labels.json order preserved, new signs appended)

Merges:
  1. FSL-105 base (105 classes, IDs 0-104)
  2. All team data from team_data/<member>/ (fine-tune data, IDs 0-104)
  3. All custom signs from custom_data/<member>/<SIGN>/

ID assignment (deterministic, app-safe):
  - IDs 0-104   → FSL-105 (fixed)
  - ID  105     → REST      (ALWAYS pinned — never shifts)
  - IDs 106+    → custom phrases, ORDER PRESERVED from labels.json

Why this version:
  v2 sorted customs alphabetically — adding "APPLE" would insert it at
  ~107 and shift every later ID by 1 → app labels.json breaks for all
  signs after it.
  v3 reads the existing labels.json to get the saved order, keeps every
  existing custom at its current ID, and APPENDS any new folder at the
  end (142, 143, …). Any name works now — no "only X/Y/Z" restriction.

Workflow for a new sign:
  1. Team captures the new label on the phone (typed via "Type new label")
  2. You APPEND the new name at the end of Signify_Capture/labels.json
     (must be before console_to_npy.py — it skips unknown labels)
  3. python console_to_npy.py --log <member>_<cam>.txt
       → custom_data/phone_<cam>_<member>/<NEW_LABEL>/X.npy
  4. python merge_custom_signs.py        (this script)
       → master_labels.json gets the new sign at the end (append-only)
  5. Verify labels.json == master_labels.json (script prints the check)
  6. Copy master_labels.json → signify/assets/models/labels.json
  7. python train_model_v6.py --variant v6sb  (auto-detects class count)
  8. flutter build apk --release → install over the old app (do NOT uninstall)

Output: landmarks/merged/ (matches train_model_v6.py)
"""
import numpy as np
import os
import json

FSL_105_PATH = "../Signify_Model/landmarks/hand"
TEAM_DATA_PATH = "team_data"
CUSTOM_DATA_PATH = "custom_data"
OUTPUT_PATH = "../Signify_Model/landmarks/merged"
os.makedirs(OUTPUT_PATH, exist_ok=True)

# Where to look for the existing labels.json (custom order source)
LABELS_JSON_CANDIDATES = [
    "labels.json",                                            # Signify_Capture/
    "../signify/assets/models/labels.json",                    # production app
    "../plugin_test/assets/models/labels.json",                # capture app picker
    "../Signify_Model/landmarks/merged/master_labels.json",    # previous merge output
]


def _load_existing_labels():
    """Return (labels_list, source_path) or (None, None)."""
    for p in LABELS_JSON_CANDIDATES:
        if not os.path.exists(p):
            continue
        try:
            with open(p) as f:
                obj = json.load(f)
            if (
                isinstance(obj, list)
                and len(obj) >= 106
                and "REST" in obj
                and obj.index("REST") == 105
            ):
                return obj, p
        except Exception:
            pass
    return None, None


# ============================================
# 1. LOAD FSL-105 (IDs 0-104)
# ============================================
print("=" * 60)
print("📥 Loading FSL-105")
print("=" * 60)

X_fsl = np.load(f"{FSL_105_PATH}/X_train.npy")
y_fsl = np.load(f"{FSL_105_PATH}/y_train.npy")
X_fsl_test = np.load(f"{FSL_105_PATH}/X_test.npy")
y_fsl_test = np.load(f"{FSL_105_PATH}/y_test.npy")

print(f"✅ FSL-105 train: {X_fsl.shape}")
print(f"✅ FSL-105 test:  {X_fsl_test.shape}")

all_X = [X_fsl]
all_y = [y_fsl]
all_X_test = [X_fsl_test]
all_y_test = [y_fsl_test]

# ============================================
# 2. LOAD TEAM DATA (IDs 0-104)
# ============================================
print("\n" + "=" * 60)
print("📥 Loading Team Data")
print("=" * 60)

from sklearn.model_selection import train_test_split

members = sorted(
    [
        d
        for d in os.listdir(TEAM_DATA_PATH)
        if os.path.isdir(f"{TEAM_DATA_PATH}/{d}")
    ]
)

if not members:
    print("⚠️  No team data found in team_data/")
else:
    for member in members:
        Xp = f"{TEAM_DATA_PATH}/{member}/X.npy"
        yp = f"{TEAM_DATA_PATH}/{member}/y.npy"

        if not os.path.exists(Xp):
            print(f"⚠️  Skipping {member} (no X.npy)")
            continue

        X_mem = np.load(Xp)
        y_mem = np.load(yp)

        # Drop singleton classes (prevents stratify crash)
        u, c = np.unique(y_mem, return_counts=True)
        singles = u[c < 2]
        if len(singles) > 0:
            mask = ~np.isin(y_mem, singles)
            X_mem = X_mem[mask]
            y_mem = y_mem[mask]
            print(f"⚠️  {member}: Dropped {len(singles)} singleton class(es)")

        try:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X_mem, y_mem, test_size=0.1, random_state=42, stratify=y_mem
            )
        except ValueError:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X_mem, y_mem, test_size=0.1, random_state=42
            )
        all_X.append(X_tr)
        all_y.append(y_tr)
        all_X_test.append(X_te)
        all_y_test.append(y_te)
        print(f"✅ {member}: {len(X_mem)} samples")

# ============================================
# 3. DISCOVER CUSTOM SIGNS — labels.json order preserved, new appended
# ============================================
print("\n" + "=" * 60)
print("📥 Loading Custom Signs")
print("=" * 60)

# Scan folders first
unique_signs_found = set()
if os.path.exists(CUSTOM_DATA_PATH):
    for member in os.listdir(CUSTOM_DATA_PATH):
        member_dir = os.path.join(CUSTOM_DATA_PATH, member)
        if os.path.isdir(member_dir):
            for sign_name in os.listdir(member_dir):
                if os.path.isdir(os.path.join(member_dir, sign_name)):
                    unique_signs_found.add(sign_name)

# Read existing labels.json (custom order source)
existing_labels, labels_src = _load_existing_labels()

if not unique_signs_found:
    print("⚠️  No custom signs found — training will be 105-class only")
    unique_signs = []
    sign_to_id = {}
else:
    if existing_labels:
        print(f"📖 Order source: {labels_src} ({len(existing_labels)} labels)")
        rest_idx = existing_labels.index("REST")
        known_customs = existing_labels[rest_idx + 1 :]  # everything after REST

        ordered_present = [s for s in known_customs if s in unique_signs_found]
        new_ones = sorted(unique_signs_found - set(ordered_present) - {"REST"})

        missing_folders = [
            s for s in known_customs if s not in unique_signs_found
        ]

        if new_ones:
            print(f"🆕 NEW custom sign(s) — will be APPENDED at the end:")
            for s in new_ones:
                print(f"     + {s}")
        if missing_folders:
            print(f"⚠️  In labels.json but no folder in custom_data/: {missing_folders}")

        if "REST" in unique_signs_found:
            unique_signs = ["REST"] + ordered_present + new_ones
        else:
            print("⚠️  No REST folder found — REST would be MISSING at ID 105!")
            unique_signs = ordered_present + new_ones
    else:
        print(
            "⚠️  No readable labels.json found in any candidate path "
            "— falling back to alphabetical (new signs will shift IDs!)"
        )
        unique_signs = sorted(unique_signs_found)
        if "REST" in unique_signs:
            unique_signs.remove("REST")
            unique_signs = ["REST"] + unique_signs

    sign_to_id = {}
    next_id = 105
    for sign in unique_signs:
        sign_to_id[sign] = next_id
        tag = " (pinned)" if sign == "REST" else ""
        print(f"  ✅ Assigned {sign} → ID {next_id}{tag}")
        next_id += 1

# Load custom data by folder name
if unique_signs and os.path.exists(CUSTOM_DATA_PATH):
    for member in os.listdir(CUSTOM_DATA_PATH):
        member_dir = os.path.join(CUSTOM_DATA_PATH, member)
        if not os.path.isdir(member_dir):
            continue

        for sign_name in os.listdir(member_dir):
            sign_dir = os.path.join(member_dir, sign_name)
            if not os.path.isdir(sign_dir):
                continue

            if sign_name not in sign_to_id:
                print(f"⚠️  Skipping {member}/{sign_name} — not in ID map")
                continue

            x_file = os.path.join(sign_dir, "X.npy")
            if not os.path.exists(x_file):
                continue

            X_custom = np.load(x_file)
            if len(X_custom) == 0:
                print(f"⚠️  Skipping {member}/{sign_name} — empty X.npy")
                continue

            y_custom = np.full(
                len(X_custom), sign_to_id[sign_name], dtype=np.int32
            )

            # 90/10 split
            split_idx = int(len(X_custom) * 0.9)
            if split_idx < 1:
                split_idx = 1  # at least 1 train
            all_X.append(X_custom[:split_idx])
            all_y.append(y_custom[:split_idx])
            all_X_test.append(X_custom[split_idx:])
            all_y_test.append(y_custom[split_idx:])

            print(
                f"✅ {member}/{sign_name}: {len(X_custom)} samples "
                f"(ID {sign_to_id[sign_name]})"
            )

# ============================================
# 4. COMBINE
# ============================================
print("\n" + "=" * 60)
print("🔗 Merging")
print("=" * 60)

X_final = np.concatenate(all_X, axis=0)
y_final = np.concatenate(all_y, axis=0)
X_final_test = np.concatenate(all_X_test, axis=0)
y_final_test = np.concatenate(all_y_test, axis=0)

print(f"✅ Merged Train: {X_final.shape}")
print(f"✅ Merged Test:  {X_final_test.shape}")
print(f"✅ Total Classes: {len(np.unique(y_final))}")

expected_classes = 105 + len(unique_signs)
present = set(np.unique(y_final).tolist())
missing = [i for i in range(expected_classes) if i not in present]
if missing:
    print(f"⚠️  Missing classes: {missing[:20]}")
else:
    print(f"✅ All {expected_classes} classes present")

np.save(f"{OUTPUT_PATH}/X_train.npy", X_final)
np.save(f"{OUTPUT_PATH}/y_train.npy", y_final)
np.save(f"{OUTPUT_PATH}/X_test.npy", X_final_test)
np.save(f"{OUTPUT_PATH}/y_test.npy", y_final_test)

# ============================================
# 5. GENERATE master_labels.json
# ============================================
print("\n" + "=" * 60)
print("🏷️  Generating master_labels.json")
print("=" * 60)

master_labels = None

# Try 1: FSL-105 labels.json next to landmarks
if os.path.exists(f"{FSL_105_PATH}/labels.json"):
    with open(f"{FSL_105_PATH}/labels.json") as f:
        master_labels = json.load(f)
    print(f"✅ FSL labels from {FSL_105_PATH}/labels.json")

# Try 2: labels.csv (absolute-ish path)
elif os.path.exists("../Signify_Model/datasets/FSL/labels.csv"):
    import pandas as pd

    df = pd.read_csv("../Signify_Model/datasets/FSL/labels.csv")
    master_labels = df["label"].tolist()
    print("✅ FSL labels from ../Signify_Model/datasets/FSL/labels.csv")

# Try 3: labels.csv (relative)
elif os.path.exists("datasets/FSL/labels.csv"):
    import pandas as pd

    df = pd.read_csv("datasets/FSL/labels.csv")
    master_labels = df["label"].tolist()
    print("✅ FSL labels from datasets/FSL/labels.csv")

# Try 4: labels.json[:105] (from existing_labels if all we have)
elif existing_labels and len(existing_labels) >= 105:
    master_labels = existing_labels[:105]
    print("✅ FSL labels from existing labels.json[:105]")

if master_labels is None:
    print("❌ Could not find FSL-105 labels! Skipping master_labels.json")
else:
    if len(master_labels) > 105:
        print(
            f"⚠️  Source had {len(master_labels)} labels — trimming to first 105 (FSL)"
        )
        master_labels = master_labels[:105]

    if len(master_labels) != 105:
        print(f"⚠️  Expected 105 FSL labels, got {len(master_labels)}")

    # Append custom signs — SAME ORDER as sign_to_id assignment
    for sign in unique_signs:
        master_labels.append(sign)

    with open(f"{OUTPUT_PATH}/master_labels.json", "w") as f:
        json.dump(master_labels, f, indent=2)

    print(f"✅ Saved master_labels.json ({len(master_labels)} labels)")
    print(f"   Last 5: {master_labels[-5:]}")
    rest_pos = master_labels.index("REST") if "REST" in master_labels else -1
    print(f"   REST at index: {rest_pos}")

# ============================================
# 6. SANITY CHECK — labels align with y classes + with labels.json
# ============================================
print("\n" + "=" * 60)
print("🔍 SANITY CHECK")
print("=" * 60)

if master_labels is not None:
    if len(master_labels) == expected_classes:
        print(
            f"✅ labels length ({len(master_labels)}) == "
            f"expected classes ({expected_classes})"
        )
    else:
        print(
            f"❌ MISMATCH: labels has {len(master_labels)}, "
            f"model expects {expected_classes}"
        )

    if "REST" in master_labels:
        rest_idx = master_labels.index("REST")
        if rest_idx == 105:
            print("✅ REST pinned at index 105")
        else:
            print(f"⚠️  REST at index {rest_idx}, expected 105 — check merge logic")

    # ── Cross-check with the source labels.json ──
    if existing_labels is not None:
        print(f"\n🔍 Comparing master_labels.json with {labels_src}")
        print(f"   labels.json     : {len(existing_labels)} labels")
        print(f"   master_labels   : {len(master_labels)} labels")

        if len(master_labels) == len(existing_labels):
            if master_labels == existing_labels:
                print("✅ master_labels.json == labels.json (identical order)")
            else:
                for i, (a, m) in enumerate(zip(existing_labels, master_labels)):
                    if a != m:
                        print(
                            f"❌ FIRST MISMATCH at {i}: "
                            f"labels.json='{a}'  master='{m}'"
                        )
                        break
                else:
                    print("✅ same length, no order difference")
        elif len(master_labels) > len(existing_labels):
            extra = master_labels[len(existing_labels) :]
            print(f"⚠️  master_labels has {len(extra)} extra label(s) not in labels.json:")
            for e in extra:
                print(f"     + {e}")
            print("   → Append these at the END of labels.json before deploying:")
            print(f"     e.g. labels.json += {extra}")
        else:
            lost = existing_labels[len(master_labels) :]
            print(f"⚠️  labels.json has {len(lost)} label(s) not in master_labels:")
            for l in lost:
                print(f"     - {l}")
            print("   → Those classes will be missing from the model after retrain")

    # Print the custom mapping
    print("\n📋 Custom class mapping (app must use this):")
    for i, label in enumerate(master_labels[105:], start=105):
        print(f"   {i}: {label}")

print("\n" + "=" * 60)
print("✅ DONE! Next steps:")
print("=" * 60)
print("""
  1. Check the SANITY CHECK above — if ❌ or ⚠️, fix before training
  2. python train_model_v6.py --variant v6sb
  3. python convert_v6_tflite.py
  4. Copy master_labels.json → signify/assets/models/labels.json
     (and → plugin_test/assets/models/labels.json so the capture picker shows the new labels)
  5. cd signify && flutter build apk --release
  6. Install the new APK OVER the old one (do NOT uninstall — .txt files would be lost)
""")
print("=" * 60)