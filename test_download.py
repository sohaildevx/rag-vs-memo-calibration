"""
FEASIBILITY SPIKE — run BEFORE submitting the abstract (due 6 Dec).

Answers one question: does the MeMo MEMORY checkpoint actually exist and download?
The entire paper rests on it.

Safe on a laptop: needs NO GPU and NO torch/transformers (only huggingface_hub).
Python 3.14 compatible.

Usage:
    python test_download.py          # Stage 1 + 2 only  (instant, ~50 KB)
    python test_download.py --full   # also download full weights (~3 GB)
"""

import sys, time, os

CKPT = "Glow-AI/QWEN2.5-1.5b_instruct-NQA10_step1-5_batchsize512_best_epoch"

# Smaller alternatives from the same collection, if the big one is slow
ALTS = [
    "Glow-AI/QWEN2.5-1.5b_instruct-NQA10_step1-5_batchsize512_best_epoch",
    "Glow-AI/GEMMA3-1b-IT-NQA10_step1-5_batchsize512_best_epoch",
    "Glow-AI/LFM2.5-1.2b_instruct-NQA10_step1-5_batchsize512_best_epoch",
]

try:
    from huggingface_hub import list_repo_files, hf_hub_download
except ImportError:
    print("Installing huggingface_hub ...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"])
    from huggingface_hub import list_repo_files, hf_hub_download

print("=" * 70)
print("STAGE 1 — does the repository exist?")
print("=" * 70)

repo = None
for cand in ALTS:
    try:
        files = list_repo_files(cand)
        print(f"  OK   {cand}")
        repo = cand
        break
    except Exception as e:
        msg = str(e)
        if "404" in msg or "not found" in msg.lower():
            print(f"  404  {cand}  -- not found")
        elif "gated" in msg.lower() or "401" in msg or "403" in msg:
            print(f"  GATED {cand} -- needs login/acceptance")
        else:
            print(f"  ERR  {cand} -- {msg[:100]}")

if repo is None:
    print("\nX  FAIL - no checkpoint reachable.")
    print("   -> STOP. Rewrite the abstract around what IS downloadable.")
    print("      List what exists: https://huggingface.co/collections/Glow-AI/memo-memory-as-a-model")
    sys.exit(1)

print(f"\n  files in repo ({len(files)}):")
for f in sorted(files):
    print(f"    - {f}")

print("\n" + "=" * 70)
print("STAGE 2 — does a small file download? (proves access works)")
print("=" * 70)
try:
    cfg = hf_hub_download(repo, "config.json")
    print(f"  OK   config.json -> {cfg}")
    print(f"       size {os.path.getsize(cfg)} bytes")
except Exception as e:
    print(f"  FAIL {e}")
    sys.exit(1)

# Show the model architecture so we know what we're dealing with
try:
    import json
    arch = json.load(open(cfg)).get("architectures", ["?"])
    print(f"       architecture: {arch}")
except Exception:
    pass

if "--full" not in sys.argv:
    print("\n" + "=" * 70)
    print("STAGE 1 + 2 PASSED  (run with --full to fetch the ~3 GB weights)")
    print("=" * 70)
    print("""
NEXT: run on Google Colab (free T4):
    !python test_download.py --full
    then load it with transformers and generate one string.
""")
    sys.exit(0)

print("\n" + "=" * 70)
print("STAGE 3 — downloading full weights (this takes a while)")
print("=" * 70)
t0 = time.time()
tot = 0
for f in sorted(files):
    if f.endswith((".safetensors", ".bin", ".pt")) or f.endswith("model.safetensors.index.json"):
        p = hf_hub_download(repo, f)
        sz = os.path.getsize(p)
        tot += sz
        print(f"  {sz/1e6:9.1f} MB  {f}   [{(time.time()-t0):.0f}s]")
print(f"\n  total {tot/1e9:.2f} GB in {time.time()-t0:.0f}s")
print("\n  PASS - checkpoint is real and downloadable.")
