import os, re
from pathlib import Path
from context import PROJECT, INPUTS, TARGET, NETWORKS, HERE
OBS = (TARGET,)
DETECTOR = re.compile(r"^toltec(\d+)_(\d{6})_(\d+)_(\d+)_.+\.nc$")
TELESCOPE = re.compile(r"^(?:tel_toltec|lmt|tel)_.*_(\d{6})_\d+_\d+(?:\.nc|_.*\.nc)$")
HK = re.compile(r"^toltec_hk_.*_(\d{6})_\d+_\d+\.nc$")
LINK_DIRS = ("toltec/tcs", "toltec/ics", "lmt", "lmt/tcs", "tel", "tel_toltec",
             "toltec_hk", "toltec/tcs/toltec_hk", "tel/tcs", "telescope")
def directories(root):
    # TolProj supports both flat and native acquisition trees. List directory
    # entries only; header and content verification belongs to the compute node.
    bases = [root, *(root / str(obs) for obs in OBS)]
    result = set()
    for base in bases:
        for name in ("", *LINK_DIRS, *(f"toltec{i}" for i in range(13))):
            folder = base / name
            if folder.is_dir():
                result.add(folder)
        for branch in ("toltec/tcs", "toltec/ics"):
            folder = base / branch
            if folder.is_dir():
                result.update(p for p in folder.iterdir() if p.is_dir())
    return sorted(result)


def inspect_raw(root):
    files, ambiguous = {}, set()
    observations = {obs: {"tune": {}, "map_or_point": {}, "telescope": []} for obs in OBS}
    for folder in directories(root):
        for path in folder.iterdir():
            det = DETECTOR.fullmatch(path.name)
            if det:
                nw, obs, sub, scan = map(int, det.groups())
                if obs not in OBS or sub != 0 or scan not in (1, 2):
                    continue
                if scan == 1 and path.name.endswith("_tune.nc"):
                    role = "tune"
                elif scan == 2 and re.search(r"_\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}\.nc$",path.name):
                    role = "map_or_point"
                else:
                    continue
            else:
                tel = TELESCOPE.fullmatch(path.name)
                if tel and int(tel[1]) in OBS and "recomputed" not in path.name:
                    role, obs = "telescope", int(tel[1])
                elif (hk := HK.fullmatch(path.name)) and int(hk[1]) in OBS:
                    role = "housekeeping"
                else:
                    continue
            if not path.is_file():
                ambiguous.add(f"Missing regular file for {path}")
                continue
            if path.name in files:
                if not os.path.samefile(path, files[path.name]):
                    ambiguous.add(f"Distinct files named {path.name}")
                continue
            files[path.name] = str(path)
            if role in ("tune","map_or_point"):
                table = observations[obs][role]
                if nw in table:
                    ambiguous.add(f"Multiple {role} occurrences for {obs} NW{nw}")
                table[nw] = path.name
            elif role == "telescope":
                observations[obs][role].append(path.name)
    issues = sorted(ambiguous)
    if not root.is_dir():
        issues.insert(0, f"{root} must be a directory or a link to a readable acquisition directory")
    elif PROJECT.resolve().is_relative_to(root.resolve()):
        issues.insert(0, f"{root} resolves to the project or one of its parents")
    for obs, rows in observations.items():
        tunes = set(rows["tune"])
        science = set(rows["map_or_point"])
        if not science or science != tunes:
            issues.append(f"{obs} detector or same-observation tune inputs missing: science={sorted(science)}, tunes={sorted(tunes)}")
        if not any(re.search(r"_0+_0*2(?:[_.])", name) for name in rows["telescope"]):
            issues.append(f"{obs} has no original telescope stream in the inspected layout")

    for obs, row in observations.items():
        if set(row["map_or_point"]) != set(NETWORKS):
            issues.append(f"Unexpected physical network set for {obs}: {sorted(row['map_or_point'])}")
    if issues:
        raise ValueError("\n".join(issues))
    INPUTS.mkdir(parents=True, exist_ok=True)
    for name, src in files.items():
        dst = INPUTS / name
        if not dst.exists():
            dst.symlink_to(Path(src).resolve(strict=True))
        if not dst.samefile(src):
            raise ValueError(f"Conflicting raw binding: {dst}")
    for row in observations.values():
        for name in row["tune"].values():
            report = Path(name).with_suffix(".txt").name
            src = (HERE / "reference/kmp" / report).resolve(strict=True)
            dst = INPUTS / report
            if not dst.exists():
                dst.symlink_to(src)
            if not dst.samefile(src):
                raise ValueError(f"Conflicting KMP binding: {dst}")
    return observations
