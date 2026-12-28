"""Are the files of this repository the ones whose SHA-256 prefixes (first 16 digits)
were written in the plans before the runs?"""

import glob, hashlib, os, re

R = os.path.dirname(os.path.abspath(__file__)) + "/../"
files = {}
for d, sub, names in os.walk(R):
    sub[:] = [s for s in sub if s not in (".git", "__pycache__")]
    for f in names:
        p = os.path.join(d, f)
        files.setdefault(hashlib.sha256(open(p, "rb").read()).hexdigest()[:16], []).append(os.path.relpath(p, R))
missing = 0
for p in sorted(glob.glob(R + "criteria/plans_ko/*.md")):
    for h in re.findall(r"\b[0-9a-f]{16}\b", open(p, encoding="utf-8").read()):
        missing += h not in files
        print(f'{os.path.basename(p):45}{h}  {", ".join(files.get(h, ["NOT FOUND"]))}')
print("all found" if not missing else f"{missing} not found")
