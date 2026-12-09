"""CAD-vs-real part presence check.

Inputs (all pixel-registered to each other):
  real  - photo of the physical assembly
  cad   - CAD render in the same pose
  mask  - stencil image, red channel = part id (StencilValue)
  json  - list of {Name, StencilValue}

Idea: the mask tells us exactly where each part's silhouette should appear in the
photo. A part that is really there produces an image edge along (almost) all of
that silhouette, with matching orientation. A missing part does not: a painted-over
area has no edge, an empty bolt hole is a circle that only touches the hex outline
at six points, and a scribble has edges in random directions.

Score = fraction of the CAD silhouette that has a matching-orientation edge in the
photo within `TOL` px, after letting the part slide up to `SHIFT` px to absorb
small registration error. Present if score >= THRESH.

Usage:
  python inspect_parts.py REAL CAD MASK JSON [--out results]
"""
import argparse
import itertools
import json
import os

import cv2
import numpy as np

WORK_SCALE = 0.5     # process at half resolution (inputs are ~3-4k px wide)
NB = 12              # edge orientation bins (15 deg each); +/-1 bin accepted
TOL = 1              # px (at work scale) an edge may sit off the silhouette
SHIFT = 4            # px local alignment search per part
EDGE_THR = 8.0       # min gradient magnitude to count as an edge
THRESH = 0.62        # set on the 5 provided images (present >= 0.71, absent <= 0.54); recalibrate on more data
MIN_AREA = 125       # px at work scale; smaller = occluded / not visible in this view


def orientation(img, sigma):
    g = cv2.GaussianBlur(img.astype(np.float32), (0, 0), sigma)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return np.hypot(gx, gy), np.mod(np.arctan2(gy, gx), np.pi)


def edge_bins(img):
    """One dilated binary edge map per orientation bin."""
    mag, th = orientation(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 1.2)
    b = (th / np.pi * NB).astype(int) % NB
    k = np.ones((2 * TOL + 1, 2 * TOL + 1), np.uint8)
    return [cv2.dilate(((mag > EDGE_THR) & (b == i)).astype(np.uint8), k) for i in range(NB)]


def silhouette_score(E, pm):
    """Best (coverage, (dx, dy)) of the part silhouette against edge maps E."""
    bmag, bth = orientation(pm * 255, 1.0)
    border = (cv2.morphologyEx(pm, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0) & (bmag > 1)
    ys, xs = np.nonzero(border)
    bins = (bth[ys, xs] / np.pi * NB).astype(int) % NB
    H, W = pm.shape
    best = (0.0, (0, 0))
    for dy, dx in itertools.product(range(-SHIFT, SHIFT + 1), repeat=2):
        yy, xx = np.clip(ys + dy, 0, H - 1), np.clip(xs + dx, 0, W - 1)
        hit = np.zeros(len(ys), bool)
        for o in (-1, 0, 1):
            bb = (bins + o) % NB
            for i in np.unique(bb):
                s = bb == i
                hit[s] |= E[i][yy[s], xx[s]] > 0
        if hit.mean() > best[0]:
            best = (float(hit.mean()), (dx, dy))
    return best


def load_parts(mask_path, json_path):
    with open(json_path) as f:
        entries = next(iter(json.load(f).values()))   # key is the mask file name, varies per dataset
    m = cv2.imread(mask_path)[:, :, 2]
    m = cv2.resize(m, None, fx=WORK_SCALE, fy=WORK_SCALE, interpolation=cv2.INTER_NEAREST)
    parts = []
    for e in entries:
        # opening removes the 1-px anti-aliasing lines the renderer leaves on part borders
        pm = cv2.morphologyEx((m == e["StencilValue"]).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        parts.append({"id": e["StencilValue"], "name": e["Name"], "mask": pm})
    return parts


def inspect(real_path, cad_path, mask_path, json_path):
    real = cv2.imread(real_path)
    if real is None:
        raise FileNotFoundError(real_path)
    real = cv2.resize(real, None, fx=WORK_SCALE, fy=WORK_SCALE, interpolation=cv2.INTER_AREA)
    E = edge_bins(real)
    parts = load_parts(mask_path, json_path)
    if parts[0]["mask"].shape != real.shape[:2]:
        raise ValueError("mask and real image are not the same size / not registered")
    big = max(p["mask"].sum() for p in parts)
    for p in parts:
        area = int(p["mask"].sum())
        if area < MIN_AREA:
            p.update(status="not_visible", score=None, offset=None)
            continue
        if area == big:   # the base body the mask is registered on; always visible
            p.update(status="present", score=1.0, offset=(0, 0))
            continue
        score, off = silhouette_score(E, p["mask"])
        p.update(status="present" if score >= THRESH else "absent", score=round(score, 3),
                 offset=[int(round(v / WORK_SCALE)) for v in off])
    return parts


COLORS = {"present": (60, 200, 60), "absent": (40, 40, 230)}


def draw(img, parts, fill_absent):
    out = img.copy()
    overlay = img.copy()
    for p in parts:
        if p["status"] not in COLORS or p["mask"].sum() == max(q["mask"].sum() for q in parts):
            continue
        c = COLORS[p["status"]]
        cnts, _ = cv2.findContours(p["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if p["status"] == "absent" and fill_absent:
            cv2.drawContours(overlay, cnts, -1, c, -1)
        cv2.drawContours(out, cnts, -1, c, 3)
        x, y, w, h = cv2.boundingRect(p["mask"])
        cv2.putText(out, str(p["id"]), (x, max(y - 6, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(out, str(p["id"]), (x, max(y - 6, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, 2)
    return cv2.addWeighted(overlay, 0.45, out, 0.55, 0) if fill_absent else out


def render_report(real_path, cad_path, parts, out_png):
    s = WORK_SCALE
    real = cv2.resize(cv2.imread(real_path), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cad = cv2.resize(cv2.imread(cad_path), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    left, right = draw(cad, parts, False), draw(real, parts, True)
    for im, t in ((left, "CAD"), (right, "REAL")):
        cv2.putText(im, t, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 4)
    h = left.shape[0]
    legend = np.full((h, 620, 3), 255, np.uint8)
    y = 40
    for status, title in (("present", "PRESENT"), ("absent", "ABSENT in real"), ("not_visible", "Not visible in this view (cannot verify)")):
        rows = [p for p in parts if p["status"] == status]
        cv2.putText(legend, f"{title}: {len(rows)}", (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                    COLORS.get(status, (130, 130, 130)), 2)
        y += 30
        for p in rows:
            sc = "" if p["score"] is None else f"  ({p['score']:.2f})"
            cv2.putText(legend, f"{p['id']:>2} {p['name'][:42]}{sc}", (25, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1)
            y += 21
        y += 15
    cv2.imwrite(out_png, np.hstack([left, right, legend]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("real"); ap.add_argument("cad"); ap.add_argument("mask"); ap.add_argument("json")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    parts = inspect(a.real, a.cad, a.mask, a.json)
    os.makedirs(a.out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(a.real))[0]
    tag = os.path.basename(os.path.dirname(os.path.abspath(a.real)))
    base = os.path.join(a.out, f"{tag}_{stem}")
    render_report(a.real, a.cad, parts, base + "_report.png")
    with open(base + "_report.json", "w") as f:
        json.dump([{k: p[k] for k in ("id", "name", "status", "score", "offset")} for p in parts], f, indent=2)
    print(f"\n{a.real}")
    for p in parts:
        if p["status"] != "not_visible":
            print(f"  {p['status'].upper():8} {p['id']:>2}  {p['name']:<45} score={p['score']}")
    hidden = [p["id"] for p in parts if p["status"] == "not_visible"]
    print(f"  not visible in this view (cannot verify): {hidden}")
    print(f"  -> {base}_report.png")


if __name__ == "__main__":
    main()
