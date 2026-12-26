"""Train a small U-Net disparity refiner using labeled Middlebury scenes."""
import argparse
import io
import json
import math
import random
import time
from pathlib import Path
import hashlib

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Refiner(nn.Module):
    """Two-scale residual U-Net: RGB, initial disparity, and validity mask."""

    multiple = 4

    def __init__(self):
        super().__init__()
        def block(in_channels, out_channels):
            return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1),
                                 nn.ReLU(), nn.Conv2d(out_channels, out_channels, 3, padding=1),
                                 nn.ReLU())
        self.encoder1 = block(5, 8)
        self.encoder2 = block(8, 16)
        self.bridge = block(16, 24)
        self.decoder2 = block(24 + 16, 16)
        self.decoder1 = block(16 + 8, 8)
        self.output = nn.Conv2d(8, 1, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features):
        one = self.encoder1(features)
        two = self.encoder2(F.avg_pool2d(one, 2))
        bridge = self.bridge(F.avg_pool2d(two, 2))
        up = self.decoder2(torch.cat((F.interpolate(bridge, scale_factor=2, mode="nearest"), two), 1))
        up = self.decoder1(torch.cat((F.interpolate(up, scale_factor=2, mode="nearest"), one), 1))
        seed, valid = features[:, 3:4], features[:, 4:5]
        residual_scale = 0.08 * valid + 0.45 * (1 - valid)
        return torch.clamp(seed + residual_scale * torch.tanh(self.output(up)), 0, 1)


class DeepRefiner(nn.Module):
    """Three-scale residual U-Net for the full experiment, still under one MB."""
    multiple = 8

    def __init__(self):
        super().__init__()
        def block(in_channels, out_channels):
            return nn.Sequential(nn.Conv2d(in_channels,out_channels,3,padding=1), nn.ReLU(),
                                 nn.Conv2d(out_channels,out_channels,3,padding=1), nn.ReLU())
        self.encoder1 = block(5,8)
        self.encoder2 = block(8,16)
        self.encoder3 = block(16,24)
        self.bridge = block(24,40)
        self.decoder3 = block(40+24,24)
        self.decoder2 = block(24+16,16)
        self.decoder1 = block(16+8,8)
        self.output = nn.Conv2d(8,1,1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features):
        one = self.encoder1(features)
        two = self.encoder2(F.avg_pool2d(one,2))
        three = self.encoder3(F.avg_pool2d(two,2))
        bridge = self.bridge(F.avg_pool2d(three,2))
        up = self.decoder3(torch.cat((F.interpolate(bridge,scale_factor=2,mode="nearest"),three),1))
        up = self.decoder2(torch.cat((F.interpolate(up,scale_factor=2,mode="nearest"),two),1))
        up = self.decoder1(torch.cat((F.interpolate(up,scale_factor=2,mode="nearest"),one),1))
        seed, valid = features[:,3:4], features[:,4:5]
        scale = 0.04*valid + 0.5*(1-valid)
        return torch.clamp(seed + scale*torch.tanh(self.output(up)), 0, 1)


def read_pfm(data):
    stream = io.BytesIO(data)
    if stream.readline().strip() != b"Pf":
        raise ValueError("Expected grayscale PFM disparity")
    width, height = map(int, stream.readline().split())
    scale = float(stream.readline())
    # Middlebury stores pixel disparities directly; the sign indicates byte order.
    values = np.frombuffer(stream.read(), dtype="<f4" if scale < 0 else ">f4")
    return np.flipud(values.reshape(height, width)).astype(np.float32).copy()


def fill_initial(disparity):
    """Nearest same-row match; if a row is empty, copy its nearest populated row."""
    height, width = disparity.shape
    valid = np.isfinite(disparity) & (disparity >= 0)
    if not valid.any():
        raise ValueError("The stereo matcher produced no valid disparities")
    x = np.arange(width)[None, :]
    left = np.maximum.accumulate(np.where(valid, x, -width), axis=1)
    right = np.minimum.accumulate(np.where(valid, x, 2 * width)[:, ::-1], axis=1)[:, ::-1]
    nearest = np.where(x-left <= right-x, left, right)
    seed = disparity[np.arange(height)[:, None], np.clip(nearest, 0, width-1)]
    rows = np.flatnonzero(valid.any(axis=1))
    for row in np.flatnonzero(~valid.any(axis=1)):
        seed[row] = seed[rows[np.abs(rows-row).argmin()]]
    return seed, valid


def preprocess(left, right, truth, ndisp, geometry):
    height, width = left.shape[:2]
    search = min(max(16, math.ceil(ndisp/16)*16), ((width-10)//16)*16)
    block = 5
    matcher = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=search, blockSize=block,
        P1=8*block**2, P2=32*block**2, disp12MaxDiff=1,
        uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    raw = matcher.compute(cv2.cvtColor(left, cv2.COLOR_RGB2GRAY),
                          cv2.cvtColor(right, cv2.COLOR_RGB2GRAY))
    disparity = raw.astype(np.float32)/16
    disparity[raw < 0] = np.nan
    seed, valid = fill_initial(disparity)
    denom = float(search-1)
    features = np.concatenate((left.transpose(2, 0, 1)/255.0,
                               (seed/denom)[None], valid[None]), axis=0).astype(np.float32)
    gt_valid = np.isfinite(truth) & (truth >= 0)
    # Keep original GT separately for evaluation; invalid labels contribute no loss.
    target = np.where(gt_valid, truth/denom, 0).astype(np.float32)
    return dict(features=features, target=target, mask=gt_valid.astype(np.float32),
                disparity=disparity, truth=truth, denom=denom, geometry=geometry)


def decode_rgb(data):
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Image decoding failed")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_scenes(dataset_dir):
    manifest = json.loads((dataset_dir/"manifest.json").read_text())
    scenes = {}
    for entry in manifest["scenes"]:
        name = entry["scene"]
        if name.lower().startswith(("motorcycle", "piano")):
            raise RuntimeError("Final test scene appeared in training or validation")
        folder = dataset_dir/name
        size = json.loads((folder/"working-size.json").read_text())
        width, height = size["width"], size["height"]
        left, right = [
            np.fromfile(folder/f"{side}.rgba", np.uint8).reshape(height, width, 4)[:, :, :3].copy()
            for side in ("left", "right")
        ]
        original_truth = read_pfm((dataset_dir/entry["ground_truth"]).read_bytes())
        oh, ow = original_truth.shape
        if (ow, oh) != (size["original_width"], size["original_height"]):
            raise ValueError(f"{name} reference dimensions do not match input")
        # Nearest sample at output pixel centers, then scale horizontal disparity.
        x = np.minimum(ow-1, np.floor((np.arange(width)+0.5)*ow/width).astype(int))
        y = np.minimum(oh-1, np.floor((np.arange(height)+0.5)*oh/height).astype(int))
        sx = width/ow
        truth = original_truth[np.ix_(y, x)]*sx
        truth[~np.isfinite(truth) | (truth < 0)] = np.nan
        fields = dict(line.split("=", 1) for line in (dataset_dir/entry["calibration"]).read_text().splitlines() if "=" in line)
        fx = float(fields["cam0"].strip("[]").split(";")[0].split()[0])*sx
        geometry = {"fx":fx, "baseline":float(fields["baseline"])/1000,
                    "offset":float(fields["doffs"])*sx}
        record = preprocess(left, right, truth, float(fields["ndisp"])*sx, geometry)
        record.update(split=entry["split"], size=size)
        scenes[name] = record
        print(f"Loaded {name}: {record['truth'].shape}, valid labels {record['mask'].mean():.1%}", flush=True)
    return scenes, manifest


def batches(records, rng, batch_size=8, patch=80, focus_holes=False):
    features, targets, masks = [], [], []
    for _ in range(batch_size):
        record = records[rng.integers(len(records))]
        height, width = record["truth"].shape
        if focus_holes and rng.random() < 0.5 and len(record["hole_positions"]):
            cy,cx = record["hole_positions"][rng.integers(len(record["hole_positions"]))]
            y = int(np.clip(cy-patch//2,0,height-patch))
            x = int(np.clip(cx-patch//2,0,width-patch))
        else:
            y = rng.integers(height-patch+1)
            x = rng.integers(width-patch+1)
        features.append(record["features"][:, y:y+patch, x:x+patch])
        targets.append(record["target"][None, y:y+patch, x:x+patch])
        masks.append(record["mask"][None, y:y+patch, x:x+patch])
    return (torch.from_numpy(np.stack(values)) for values in (features, targets, masks))


@torch.no_grad()
def predict(model, features):
    tensor = torch.from_numpy(features[None])
    height, width = features.shape[1:]
    padding = (0, (-width)%model.multiple, 0, (-height)%model.multiple)
    tensor = F.pad(tensor, padding, mode="replicate")
    return model(tensor)[0, 0, :height, :width].numpy()


def error_subset(estimate, truth, mask, geometry):
    valid = mask & np.isfinite(estimate) & (estimate >= 0)
    count = int(mask.sum())
    matched = int(valid.sum())
    errors = np.abs(estimate[valid]-truth[valid])
    fx_baseline = geometry["fx"]*geometry["baseline"]
    offset = geometry["offset"]
    depth_mask = valid & (estimate+offset > 0) & (truth+offset > 0)
    depth_error = np.abs(fx_baseline/(estimate[depth_mask]+offset) -
                         fx_baseline/(truth[depth_mask]+offset))
    return {
        "reference_pixels":count, "estimated_pixels":matched,
        "mae_px":float(errors.mean()) if matched else None,
        "rmse_px":float(np.sqrt(np.mean(errors**2))) if matched else None,
        "coverage":matched/count if count else None,
        "bad3":float(((errors > 3).sum()+count-matched)/count) if count else None,
        "depth_mae_m":float(depth_error.mean()) if depth_error.size else None,
        "depth_rmse_m":float(np.sqrt(np.mean(depth_error**2))) if depth_error.size else None,
        "depth_evaluated_pixels":int(depth_mask.sum()),
    }


def metrics(estimate, record):
    truth = record["truth"]
    ref = np.isfinite(truth) & (truth >= 0)
    sgbm_valid = np.isfinite(record["disparity"]) & (record["disparity"] >= 0)
    geometry = record["geometry"]
    overall = error_subset(estimate, truth, ref, geometry)
    overall["sgbm_valid"] = error_subset(estimate, truth, ref & sgbm_valid, geometry)
    overall["sgbm_empty"] = error_subset(estimate, truth, ref & ~sgbm_valid, geometry)
    return overall


def data_analysis(records):
    result = {}
    for name, record in records.items():
        truth = record["truth"]
        values = truth[np.isfinite(truth) & (truth >= 0)]
        histogram, edges = np.histogram(values, bins=12)
        result[name] = {"split":record["split"], "dimensions":record["size"],
            "reference_invalid_fraction":1-float(values.size/truth.size),
            "disparity_px":{"min":float(values.min()), "max":float(values.max()),
                            "mean":float(values.mean()), "std":float(values.std()),
                            "median":float(np.median(values)), "histogram":histogram.tolist(),
                            "bin_edges":edges.tolist()},
            "sgbm":metrics(record["disparity"], record)}
    return result


def evaluate(model, records):
    model.eval()
    results = {}
    for name, record in records.items():
        estimate = predict(model, record["features"])*record["denom"]
        results[name] = {
            "sgbm":metrics(record["disparity"], record),
            "filled_seed":metrics(record["features"][3]*record["denom"], record),
            "refined":metrics(estimate, record),
        }
    return results


def verify_onnx(model, features, path):
    import onnxruntime as ort
    height, width = features.shape[1:]
    source = F.pad(torch.from_numpy(features[None]), (0, (-width)%model.multiple, 0, (-height)%model.multiple), mode="replicate")
    with torch.no_grad():
        expected = model(source).numpy()
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = session.run(["refined"], {"features":source.numpy()})[0]
    error = np.abs(actual-expected)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
    return {"max_absolute_normalized_error":float(error.max()), "mean_absolute_normalized_error":float(error.mean()),
            "shape":list(actual.shape), "passed":True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--steps", type=int, default=65)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--architecture", choices=("tiny","deep"), default="tiny")
    parser.add_argument("--patch", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)
    records, manifest = load_scenes(args.dataset_dir)
    validation = {name:record for name, record in records.items() if record["split"] == "validation"}
    train = {name:record for name, record in records.items() if record["split"] == "train"}
    assert len(validation) >= 2
    assert len(train) >= 4
    for record in train.values():
        record["hole_positions"] = np.argwhere((record["features"][4] == 0) & (record["mask"] > 0))
    model = DeepRefiner() if args.architecture == "deep" else Refiner()
    if args.patch % model.multiple:
        raise ValueError("Patch size must be divisible by the model downsampling factor")
    start_time = time.perf_counter()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.00015)
    initial_validation = evaluate(model, validation)
    print("Initial validation:", json.dumps(initial_validation), flush=True)
    history, best_score, best, best_epoch = [], float("inf"), None, None
    for epoch in range(1, args.epochs+1):
        model.train()
        epoch_loss = 0.0
        for _ in range(args.steps):
            features, targets, mask = batches(list(train.values()), rng, args.batch_size, args.patch, args.architecture=="deep")
            pred = model(features)
            # Masked L1, with greater emphasis on the regions where SGBM has no match.
            weights = mask*(1+2*(1-features[:, 4:5]))
            loss = (torch.abs(pred-targets)*weights).sum()/weights.sum().clamp_min(1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()
        val = evaluate(model, validation)
        mean_bad3 = float(np.mean([item["refined"]["bad3"] for item in val.values()]))
        mean_mae = float(np.mean([item["refined"]["mae_px"] for item in val.values()]))
        row = {"epoch":epoch, "train_masked_l1":epoch_loss/args.steps, "validation_bad3":mean_bad3,
               "validation_mae_px":mean_mae}
        history.append(row)
        score = mean_bad3 + 0.005*mean_mae
        if score < best_score:
            best_score = score
            best_epoch = epoch
            best = {name:value.detach().clone() for name,value in model.state_dict().items()}
        print(json.dumps(row), flush=True)
    model.load_state_dict(best)
    final_validation = evaluate(model, validation)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Legacy ONNX exporter supports dynamic height/width directly. Both must be divisible by four.
    model.eval()
    sample = torch.zeros(1, 5, args.patch, args.patch)
    torch.onnx.export(model, sample, args.output_dir/"disparity-refiner.onnx",
        input_names=["features"], output_names=["refined"],
        dynamic_axes={"features":{2:"height",3:"width"}, "refined":{2:"height",3:"width"}},
        opset_version=17, dynamo=False)
    torch.save(model.state_dict(), args.output_dir/"disparity-refiner.pt")
    model_path = args.output_dir/"disparity-refiner.onnx"
    parity = verify_onnx(model, next(iter(validation.values()))["features"], model_path)
    sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
    analysis = data_analysis(records)
    (args.output_dir/"data-analysis.json").write_text(json.dumps(analysis, indent=2)+"\n")
    params = sum(p.numel() for p in model.parameters())
    report = {"model":"Residual U-Net", "architecture":args.architecture, "parameters":params, "training_device":"CPU",
              "training_seconds":time.perf_counter()-start_time, "pytorch_version":torch.__version__, "opencv_version":cv2.__version__,
              "seed":args.seed, "epochs":args.epochs, "best_epoch":best_epoch, "steps_per_epoch":args.steps,
              "batch_size":args.batch_size, "patch_size":args.patch, "pad_multiple":model.multiple, "train_scenes":sorted(train),
              "validation_scenes":sorted(validation), "holdout_scenes":manifest["reserved_test"],
              "history":history, "initial_validation":initial_validation, "validation":final_validation,
              "split_manifest":manifest, "onnx_sha256":sha256, "onnx_parity":parity,
              "settings":{"working_longest_side":960,"sgbm_block_size":5,"sgbm_mode":"SGBM_3WAY",
                          "normalization":"disparity/(numDisparities-1)","loss":"weighted masked L1","optimizer":"AdamW"}}
    (args.output_dir/"disparity-refiner-report.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
