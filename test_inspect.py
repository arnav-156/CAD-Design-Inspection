"""Checks the detector against the hand-labelled ground truth of the provided data.
Run: python test_inspect.py
"""
from inspect_parts import inspect

D = "data/"
TC1 = (D + "FG_00.png", D + "Mask_00_00.bmp", D + "0000.json")
TC2 = (D + "TestCase2/FG_00.png", D + "TestCase2/Mask_00_00.bmp", D + "TestCase2/0000.json")

# real image -> stencil ids that are visibly missing (everything else visible must be present)
CASES = {
    D + "BG_00.png": (TC1, set()),
    D + "BG_00_TestImage.png": (TC1, {10, 24}),       # top-right washer + bolt painted out
    D + "BG_00_TestImage2.png": (TC1, set()),         # top-right bolt moved, still present
    D + "BG_00_TestImage3.png": (TC1, {25}),          # top-left bolt head scribbled out
    D + "TestCase2/BG_00.png": (TC2, {30, 31}),       # top two plate bolts missing (holes)
}

if __name__ == "__main__":
    for real, ((cad, mask, js), missing) in CASES.items():
        parts = inspect(real, cad, mask, js)
        absent = {p["id"] for p in parts if p["status"] == "absent"}
        assert absent == missing, f"{real}: got absent {sorted(absent)}, expected {sorted(missing)}"
        print("ok", real, "absent:", sorted(absent))
    print("all passed")
