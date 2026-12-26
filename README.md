# Stereo Depth Lab

A browser app for Sujet 23. It uses Next.js 16.5.1 and runs the stereo and recognition stages on the visitor’s CPU. Custom images and calibration files stay in the browser.

## Run locally

Use Node.js 22 or newer.

```sh
npm ci
npm run dev
```

Open http://localhost:3000. Start with **Motorcycle**, turn on **Scanlines**, then use **Compute disparity**, **View depth**, and **Recognize objects** in order. The first use of disparity and object recognition downloads their respective runtimes from the app’s host.

Uploads need a rectified left/right pair of the same size. An optional Middlebury-style `calib.txt` must describe the original upload size and provide `cam0`, `doffs`, and `baseline`. The app always offers relative depth. It offers metres when the pair has valid calibration. Use the map with a pointer, or focus it and use Enter and the arrow keys.

## How it works

- The scene viewer provides shared horizontal guides for visual alignment. The demo scenes are already rectified.
- The browser worker runs OpenCV StereoSGBM through Pyodide on images downscaled to at most 960 pixels on the longest side. Disparity is in working-image pixels.
- Depth uses `Z = fx * baseline / (disparity + doffs)` with scaled calibration. Relative depth uses the median valid depth as the reference. With missing calibration, it uses normalized inverse disparity.
- A pretrained YOLOv8n-seg model runs through ONNX Runtime Web. The app measures pixels inside each predicted instance mask and reports median straight-line distance to its visible surface when metric depth is available. Detections need at least 20 valid depth pixels and 10% mask coverage for a measurement.

## Benchmark and 3D reconstruction

Open **Disparity** to see the official left-view Middlebury ground truth, the StereoSGBM absolute error map, and matching metrics. Choose **Compare with StereoBM** to add its disparity map and measurements. Both algorithms search the same range and use the same color scale in the comparison. The CPU times measure grayscale conversion and matching after the runtime loads.

MAE and RMSE measure disparity error over reference pixels with valid estimates. Bad 3 px counts estimates more than three working-image pixels from the reference, plus missing estimates, over all valid reference pixels. The coverage column indicates how much of the reference was matched. Custom uploads without ground truth show image coverage and CPU time.

Open **Depth** for the interactive point cloud. Drag to rotate or use the Rotate, Tilt, and Zoom sliders. The viewer projects calibrated depth to camera coordinates using X = (x - cx) Z / fx and Y = (y - cy) Z / fy. It samples approximately 16,000 points and clips the farthest 2 percent of sampled valid points for viewing. Custom uploads require valid calibration for this metric reconstruction.

The benchmark maps are derived from the official Motorcycle-perfect and Piano-perfect `disp0.pfm` files. Their raw pixel disparities are nearest-neighbor sampled at the working-image dimensions and scaled by the horizontal resize factor. Invalid values are represented by NaN. See [Middlebury disparity format](https://vision.middlebury.edu/stereo/submit3/upload-format.html).

## Learned disparity refinement

Choose **Run trained CNN** in the Disparity stage to run a supervised, residual U-Net on the left image and original StereoSGBM disparity. It estimates missing disparities alongside learned corrections, and reports MAE, RMSE, bad-pixel rate and coverage against the reference when available. Expand **Training evidence** for the recorded epochs and scene split. In Depth and Objects, the Depth source control lets you use either StereoSGBM or the trained CNN. The existing classical results stay accessible.

See [training instructions](training/README.md) for the dataset, reproducible CPU training command, checkpoint, and measured learning history. [The original visualization notebook](notebooks/Middlebury_Visualization.ipynb) and [the API and security description](docs/ARCHITECTURE_API_SECURITY.md) are included. Inference uses the small ONNX model on the device, with no training service required.

## Verify

```sh
npm test
npm run typecheck
npm run build
```

The production build writes a static site to `out/`. The build and dev commands copy pinned runtime assets into `public/runtime/` automatically. The application uses root-relative asset URLs and is intended to be served at the root of a site.

## Vercel

For a personal, non-commercial course demo, import the Git repository into Vercel Hobby and set **Root Directory** to `stereo-depth-web` if the repository contains this folder. Leave the framework preset at **Next.js** and build command at `npm run build`. Leave the Output Directory override disabled so the Next.js preset detects the static export. There are no environment variables or server functions. Usage still counts toward Vercel's static transfer limits. Before publishing, verify that your distribution of the model and sample assets follows the upstream terms.

- [Next.js static exports](https://nextjs.org/docs/app/guides/static-exports)
- [Vercel Hobby](https://vercel.com/docs/plans/hobby)
- [Vercel limits](https://vercel.com/docs/limits)

## Data and model credits

- The Motorcycle-perfect and Piano-perfect stereo images and calibration come from [Middlebury Stereo 2014](https://vision.middlebury.edu/stereo/data/scenes2014/). The app uses lossless WebP copies at 1440 pixels wide with adjusted calibration. See Scharstein et al., *High-Resolution Stereo Datasets with Subpixel-Accurate Ground Truth*, GCPR 2014.
- The OpenCV and NumPy wheels are from [Pyodide 314.0.8](https://pyodide.org/en/stable/usage/packages-in-pyodide.html). Their hashes are in the lockfile bundled with the pinned Pyodide package.
- The bundled [YOLOv8n-seg ONNX export](https://github.com/akbartus/Yolov8-Segmentation-on-Browser/tree/c7e7d43d609e9dcf8fbf56d2206eaa4ce991d604/model) is based on Ultralytics YOLOv8. See the [Ultralytics license terms](https://www.ultralytics.com/license). Model SHA-256 is `f7bf6aafaa44ed018a4009f459a5d8f310318e9c08df7ce981dff24b4d096cdd`.
