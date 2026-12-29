import sys, os, shutil, json
import numpy as np
from datetime import datetime

name = sys.argv[1]
d = f"team_data/{name}"
X = np.load(f"{d}/X_partial.npy")
y = np.load(f"{d}/y_partial.npy")
assert len(X) == len(y) and len(X) > 0, "partial files do not match"

for f in ("X.npy", "y.npy"):                    # back up the old ones
    if os.path.exists(f"{d}/{f}"):
        shutil.copy(f"{d}/{f}", f"{d}/{f}.bak")

np.save(f"{d}/X.npy", X)
np.save(f"{d}/y.npy", y)

p = json.load(open(f"{d}/progress.json"))["signs"]
labels = [{"id": int(k), "name": v["name"]} for k, v in p.items() if v.get("samples", 0) > 0]
json.dump(labels, open(f"{d}/labels.json", "w"), indent=2)
print(f"{name}: saved {len(X)} samples, {len(set(y.tolist()))} signs")


completed = sum(1 for v in p.values() if v.get("completed"))
json.dump({
    "member": name,
    "date": datetime.now().isoformat(),
    "signs_completed": completed,
    "signs_in_progress": len(labels) - completed,
    "total_samples": int(len(X)),
    "feature_shape": list(X.shape),
}, open(f"{d}/metadata.json", "w"), indent=2)
print("metadata.json updated")