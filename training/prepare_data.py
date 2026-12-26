"""Extract only selected labeled 2014 scenes and prepare a split manifest."""
import argparse
import json
import shutil
from pathlib import Path
from zipfile import ZipFile

TRAIN = {"Adirondack", "Pipes", "Playroom", "Playtable", "PlaytableP", "Recycle", "Vintage"}
VALIDATION = {"Jadeplant", "Shelves"}
QUICK = {"Adirondack", "Pipes", "Playroom", "Recycle"}
EXTRA = {"Backpack", "Bicycle1", "Cable", "Classroom1", "Couch", "Flowers", "Mask", "Shopvac", "Sticks", "Storage", "Sword1", "Sword2", "Umbrella"}
EXTRA_VAL = {"Bicycle1", "Classroom1"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    train = QUICK if args.quick else TRAIN
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    records = []
    with ZipFile(args.archive_dir/"MiddEval3-data-H.zip") as images, ZipFile(args.archive_dir/"MiddEval3-GT0-H.zip") as labels:
        for scene in sorted(train | VALIDATION):
            directory = f"MiddEval3/trainingH/{scene}"
            destination = root/scene
            destination.mkdir(exist_ok=True)
            for filename in ("im0.png", "im1.png", "calib.txt"):
                (destination/filename).write_bytes(images.read(f"{directory}/{filename}"))
            (destination/"disp0GT.pfm").write_bytes(labels.read(f"{directory}/disp0GT.pfm"))
            records.append({"scene":scene, "group":"Playtable" if scene == "PlaytableP" else scene,
                            "split":"train" if scene in train else "validation",
                            "left":f"{scene}/im0.png", "right":f"{scene}/im1.png",
                            "calibration":f"{scene}/calib.txt", "ground_truth":f"{scene}/disp0GT.pfm"})
    if not args.quick:
        for scene in sorted(EXTRA):
            source = args.archive_dir/"extra"/f"{scene}-perfect"
            destination = root/scene
            destination.mkdir(exist_ok=True)
            for original, filename in [("im0.png","im0.png"),("im1.png","im1.png"),
                                       ("calib.txt","calib.txt"),("disp0.pfm","disp0GT.pfm")]:
                shutil.copyfile(source/original, destination/filename)
            records.append({"scene":scene, "group":scene,
                            "split":"validation" if scene in EXTRA_VAL else "train",
                            "left":f"{scene}/im0.png", "right":f"{scene}/im1.png",
                            "calibration":f"{scene}/calib.txt", "ground_truth":f"{scene}/disp0GT.pfm"})
    group_roles = {}
    for record in records:
        role = group_roles.setdefault(record["group"], record["split"])
        assert role == record["split"], "Scene group crosses the split"
    manifest = {"source":"Middlebury 2014 (MiddEval3 half resolution plus additional perfect scenes)",
                "run":"quick" if args.quick else "all 21 non-test scene groups",
                "scene_groups":len(group_roles),
                "scenes":records, "reserved_test":["Motorcycle", "MotorcycleE", "Piano", "PianoL"],
                "non2014_excluded":["ArtL", "Teddy"], "unused":sorted((TRAIN-train)|EXTRA) if args.quick else []}
    (root/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(manifest,indent=2))


if __name__ == "__main__":
    main()
