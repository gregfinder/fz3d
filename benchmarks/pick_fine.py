"""Pick fine-scan (1.1 um) dev and held-out 128^3 pieces from the public scans (seeded, before any tuning).
Usage: pick_pieces.py OUT_DATA_DIR  -> writes pieces.json next to this script."""
import json, random, sys, os, hashlib, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
B = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
out = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__))
DEV = ["PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr", "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr",
       "PHerc0139/volumes/20260413113053-1.129um-0.2m-59keV-masked.zarr", "PHerc0172/volumes/20241024131839-7.910um-53keV-masked.zarr",
       "PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr"]
HELD = ["PHerc0009B/volumes/20250820154339-2.401um-0.3m-77keV", "PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV",
 "PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV", "PHerc0343P/volumes/20260304131111-2.215um-0.4m-111keV",
 "PHerc0490A/volumes/20250521151210-8.640um-1.2m-116keV", "PHerc0500P2/volumes/20250821110041-0.550um-0.1m-65keV",
 "PHerc0814/volumes/20260521123630-1.129um-0.2m-59keV", "PHerc0814/volumes/20260309142202-2.399um-0.2m-78keV",
 "PHerc0826/volumes/20250821151701-9.362um-1.2m-113keV", "PHerc0841/volumes/20260319124803-2.403um-0.2m-77keV",
 "PHerc0846A/volumes/20260319102732-2.403um-0.2m-77keV", "PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV",
 "PHerc1299/volumes/20260309130042-2.399um-0.2m-78keV", "PHerc1451/volumes/20260319101107-2.399um-0.2m-78keV",
 "PHerc1218/volumes/20250521120456-8.640um-1.2m-116keV", "PHercMAN5/volumes/20260311104824-2.399um-0.2m-78keV",
 "PHercMANBp/volumes/20260427100434-1.129um-0.2m-59keV", "PHercParis3/volumes/20260427095331-2.400um-0.2m-78keV"]
HELD = [h + "-masked.zarr" for h in HELD]
def get(k):
    for t in range(4):
        try: return urllib.request.urlopen(B + k, timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return None
        except Exception: pass
    raise RuntimeError(k)
def job(a):
    split, vol, level, want = a
    meta = json.loads(get(f"{vol}/{level}/.zarray"))
    if meta["chunks"] != [128]*3 or meta["dtype"] != "|u1": return [], (vol, meta["chunks"], meta["dtype"])
    rng = random.Random(f"scroll-entry-fine|{vol}|{level}"); n = [s // 128 for s in meta["shape"]]; got = []
    comp = meta["compressor"]
    if comp: import numcodecs; dec = numcodecs.get_codec(comp).decode
    else: dec = lambda b: b
    for _ in range(3000):
        c = [rng.randint(int(m*.2), max(int(m*.8)-1, 0)) for m in n]
        d = get(f"{vol}/{level}/" + meta["dimension_separator"].join(map(str, c)))
        if d is None: continue
        d = bytes(dec(d))
        if len(d) != 128**3 or 1 - d.count(0)/len(d) < .05: continue
        name = f"{split}_{vol.split('/')[0]}_{vol.split('/')[2].split('-')[1]}_L{level}_{'_'.join(map(str,c))}.raw"
        if any(g["file"] == name for g in got): continue
        open(os.path.join(out, name), "wb").write(d)
        got.append(dict(split=split, volume=vol, level=level, chunk=c, file=name, sha256=hashlib.sha256(d).hexdigest()))
        if len(got) == want: break
    return got, None
T = "-1.129um-0.2m-%dkeV-masked.zarr"
H = ["PHerc0814/volumes/20260521123630"+T%59, "PHercMANBp/volumes/20260427100434"+T%59, "PHerc1667/volumes/20260323082859"+T%59, "PHercParis4/volumes/20260608103018"+T%78]
jobs = [("devfine", DEV[2], 0, 10)] + [("heldfine", v, 0, 8) for v in H]
with ThreadPoolExecutor(5) as ex: r = list(ex.map(job, jobs))
P = [p for g, _ in r for p in g]; print([e for _, e in r if e])
json.dump(P, open(os.path.join(here, "pieces_fine.json"), "w"), indent=1)
print(len(P), sum(p["split"]=="heldfine" for p in P))
