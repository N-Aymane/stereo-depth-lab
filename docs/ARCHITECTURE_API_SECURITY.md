# Application architecture, API and security (Sujet 23)

## Architecture and API

The site is a static Next.js export. The React interface validates files, prepares a working stereo pair and sends structured messages to a dedicated browser Web Worker. OpenCV runs in Pyodide/WASM and the two neural models use ONNX Runtime Web/WASM. The data layer consists of bundled stereo samples and optional local user files. The rendering layer displays the result maps, numeric evaluations, a sampled 3D point cloud and object distances.

The application's processing API is the asynchronous Web Worker message interface. It is local to the browser because inference and reconstruction run on the user's CPU. HTTP is used to retrieve the static site, the WASM runtime, the pretrained and trained ONNX models and dataset assets. Image processing requires no remote REST service, API key or server-side upload.

| Request kind | Request fields | Successful result |
|---|---|---|
| alignment | left/right ImageData RGBA arrays, width, height, optional calibration | Feature match count, vertical offsets, alignment status |
| stereo | left/right RGBA arrays, width, height, optional calibration, algorithm (sgbm or bm) | Floating-point disparity, depth, coverage, search range and matching time |
| refine | left RGBA, initial SGBM disparity, width, height, search range, optional calibration | Simple-filled and learned-refined disparity/depth results and browser timings |
| objects | left RGBA, width, height, depth array and optional calibration | Detected objects, confidence, bounding boxes, mask coverage and distance |

The worker responds with an object containing result or error. Requests are serialized by the UI while a computation is active. The app never transmits uploaded images, disparity maps or measurements to a server. Static file requests use the same origin.

## Security and input validation

- Uploads are checked for supported image file signatures, size of at most 20 MB per image, and decoded dimensions under 30 megapixels and 12,000 pixels per side. The two images must have matching dimensions. Calibration files are capped at 64 KB and validated for matching image dimensions, finite camera parameters and positive focal length/baseline.
- An ORB feature-matching check warns about suspected vertical misalignment or insufficient evidence. Scanline guides remain available. The feature check is approximate and does not perform geometric rectification.
- The browser verifies the SHA-256 digest of each ONNX model before creating an inference session.
- HTTPS, content-type sniffing protection, referrer policy, permissions policy, frame protection and a Content Security Policy are configured for production via vercel.json.
- User-provided image and calibration data are retained locally in browser memory. No user account, uploaded-file storage, database or paid inference service is required.
- When calibration is absent, the depth estimate is relative. A learned prediction on unfamiliar or poorly aligned data may be unreliable. Original SGBM results are always available.

The CNN estimates values in regions that SGBM left unmatched. Distances and 3D points remain estimates of visible surfaces. The application is an educational demonstration rather than a certified measuring instrument.
