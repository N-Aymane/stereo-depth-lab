# Stereo Depth Lab

Build a responsive Next.js web app for demonstrating the four stages of Sujet 23. Use the latest stable Next.js release at implementation and keep the work in this folder.

## In scope

- Start from the Middlebury workflow in the existing Colab notebook and offer built-in scenes.
- Accept custom rectified left and right images of matching dimensions, with optional Middlebury-style calibration. Report relative depth when calibration is missing and metric results when calibration is valid.
- Show the left and right images and provide a horizontal alignment check for rectified stereo pairs.
- Compute correspondence with CPU StereoSGBM and display estimated disparity.
- Convert disparity into relative depth by triangulation and show metric depth when valid calibration is available.
- Recognize objects with a pretrained model and estimate straight-line distance to visible object surfaces when calibration and valid depth are available.
- Assess a Vercel Hobby deployment for a non-commercial course demo.

## Proposed experience

Open a sample scene into a large stereo viewer. Step through Alignment, Disparity, Depth, and Objects in the same workspace. Keep image comparisons, depth legends, and object distances next to the pixels they describe. The first release targets desktop and mobile browsers.

## Proposed implementation

Deploy a static Next.js app on Vercel Hobby. Keep uploaded images on the device and process them inside a Web Worker. Use the packaged OpenCV Python bindings through Pyodide WebAssembly. This exposes the same StereoSGBM interface as the Colab notebook. Run pretrained segmentation with ONNX Runtime Web using a model whose distribution terms fit the demo.

Verify disparity and depth against the Colab notebook on one Middlebury scene. Test custom uploads with valid calibration, missing calibration, and mismatched image dimensions. Measure loading and processing on desktop and mobile browsers. Check keyboard controls, responsive layout, and clear progress and error messages.

- [OpenCV.js bindings](https://raw.githubusercontent.com/opencv/opencv/4.x/platforms/js/opencv_js.config.py)
- [ONNX Runtime Web deployment](https://onnxruntime.ai/docs/tutorials/web/deploy.html)
- [Vercel Hobby plan](https://vercel.com/docs/plans/hobby)

## Design direction

The main element is a stereo comparison viewer. Keep the scene and analysis controls in one compact rail and put the image legend or object table directly below the viewer. On phones, stack the controls, viewer, and results. Use a blue-gray instrument palette with unbleached white text surfaces and reserve vivid color for the measurement overlays.

## Build and verification

1. Prove that the browser worker computes real StereoSGBM on one Middlebury pair and compare it with the notebook.
2. Build the responsive Next.js viewer and wire in built-in scenes and validated custom uploads.
3. Add the triangulated depth views and object segmentation with 3D distance estimation.
4. Verify both input flows in desktop and mobile browsers and prepare the app for a Vercel Hobby deployment.

The browser implementation was verified against the notebook settings in desktop OpenCV. Browser checks used Edge at desktop and mobile viewport sizes. Exact performance depends on the browser and device.
