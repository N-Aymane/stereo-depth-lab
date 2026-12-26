import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

EXTRA = ["Backpack", "Bicycle1", "Cable", "Classroom1", "Couch", "Flowers", "Mask", "Shopvac", "Sticks", "Storage", "Sword1", "Sword2", "Umbrella"]
BENCHMARK = "https://vision.middlebury.edu/stereo/submit3/zip/"
SCENES = "https://vision.middlebury.edu/stereo/data/scenes2014/datasets/"

def fetch(task):
    url, destination = task
    if destination.exists() and destination.stat().st_size:
        print("Already downloaded", destination)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix+".part")
    subprocess.run(["curl", "--fail", "--location", "--retry", "2", "--output", str(partial), url], check=True)
    partial.replace(destination)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    tasks = [(BENCHMARK+name, args.directory/name) for name in ("MiddEval3-data-H.zip","MiddEval3-GT0-H.zip")]
    if not args.quick:
        for name in EXTRA:
            for filename in ("im0.png","im1.png","calib.txt","disp0.pfm"):
                scene = name+"-perfect"
                tasks.append((SCENES+scene+"/"+filename, args.directory/"extra"/scene/filename))
    with ThreadPoolExecutor(max_workers=6) as executor:
        list(executor.map(fetch,tasks))

if __name__ == "__main__":
    main()
