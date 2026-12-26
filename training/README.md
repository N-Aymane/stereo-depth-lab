# Disparity refinement training

The optional learned method is a small three-scale residual U-Net trained on labeled Middlebury 2014 imagery. It accepts the left RGB image, a nearest-filled SGBM disparity map normalized by its disparity search range, and a binary mask of original valid matches. The model predicts a bounded residual. It uses the existing camera geometry for depth.

## Data and scene groups

The experiment used all 21 publicly labeled 2014 scene groups available after reserving Motorcycle and Piano, including their alternate exposures, exclusively for final testing. The split has 17 training groups (18 image pairs, because Playtable has an alternate exposure) and four validation groups (Bicycle1, Classroom1, Jadeplant, Shelves). ArtL and Teddy are from other Middlebury datasets and were excluded. Full scene lists are stored in the report. The four-scene pilot experiment was performed before final training; its report is saved separately.

- [Official benchmark half-resolution archives](https://vision.middlebury.edu/stereo/submit3/)
- [Official 2014 additional scenes](https://vision.middlebury.edu/stereo/data/scenes2014/)

## Reproduce the experiment

Use Python 3.11, Node.js, and Chromium. From the project root:

    python -m pip install -r training/requirements.txt
    npm install --no-save playwright
    npx playwright install chromium
    python training/download_data.py dataset/archives
    python training/prepare_data.py --archive-dir dataset/archives --output-dir dataset/prepared
    node training/prepare_pixels.mjs dataset/prepared
    python training/train_refiner.py --dataset-dir dataset/prepared --output-dir dataset/results --architecture deep --epochs 14 --steps 65 --patch 112 --batch-size 8 --seed 23 --threads 4

Set STEREO_BROWSER_PATH to a compatible installed Chromium executable if you use one instead of the Playwright-managed browser. The preparation script uses the app's Canvas high-quality resizing and exact 960-pixel longest-side rule, with matching calibration and disparity scaling. The trainer uses OpenCV 4.11 and the runtime SGBM parameters. The experiment uses geometrically valid random crops only, with additional sampling centered on reference-labeled SGBM gaps. No flip or rescaling augmentation is applied.

The pilot command uses --quick on the download and preparation steps, then uses --architecture tiny --epochs 6 --steps 45 --patch 80. Both use fixed seed 23.

The CPU trainer uses weighted masked L1 loss and AdamW. It evaluates the held-out validation scene groups after every epoch and saves the checkpoint with the lowest validation selection score. It exports ONNX and checks it against PyTorch, including dynamic padded input dimensions and an SHA-256 digest. The full 22 prepared image pairs and original dataset archives are excluded from Git.

## Saved evidence

- [Training notebook with recorded outputs](../notebooks/Disparity_Refinement_Training.ipynb)
- [Original Colab pipeline notebook](../notebooks/Middlebury_Visualization.ipynb)
- [Full measured data analysis](data-analysis.json)
- [Pilot comparison metrics](quick-test-report.json)
- [Training history, validation metrics, split and ONNX hash](../public/models/disparity-refiner-report.json)
- [Saved PyTorch checkpoint](disparity-refiner.pt)
- [ONNX model](../public/models/disparity-refiner.onnx)
- [Final held-out production browser evaluation](deployed-browser-test.json) (disparity and depth errors, object distances and inference timing)

The app uses the ONNX checkpoint and leaves the original StereoSGBM map and StereoBM comparison accessible. It includes a simple hole-filling baseline, region-specific disparity and depth errors, a visualization of inferred pixels, and browser inference timing. The model's usefulness must be judged from these recorded comparisons; coverage of filled pixels does not establish their accuracy.
