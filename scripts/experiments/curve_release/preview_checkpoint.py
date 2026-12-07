"""Run one verified CURVE perception checkpoint on an RGB image using the repo's own preprocessing."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from camera_semantic_perception.geometry import letterbox_bgr, restore_class_ids
from common.bridge import load_target_model, sha256_file


def predict(path, expected_digest, image, weights):
    if sha256_file(path) != expected_digest.lower():
        raise ValueError('Checkpoint digest differs from the published model index')
    loaded = load_target_model(path, 'cpu', weights=weights)
    x, geom = letterbox_bgr(image)
    with torch.inference_mode():
        _, lanes = loaded.model(torch.from_numpy(x).unsqueeze(0))
        mask = lanes.argmax(1)[0].cpu().numpy().astype(np.uint8)
    return restore_class_ids(mask, geom)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('sha256',help='SHA-256 of this .pt member in the release index')
    p.add_argument('rgb',type=Path)
    p.add_argument('output',type=Path,help='Lossless PNG of the lane head class IDs (0–3)')
    p.add_argument('--weights',choices=['ema','model'],default='model',help='Use ema for baseline/best_mean.pt and model for the 10k/18k states')
    args=p.parse_args()
    if args.output.suffix.lower()!='.png':
        p.error('Choose a PNG output for the class ID mask')
    image=cv2.imread(str(args.rgb),cv2.IMREAD_COLOR)
    if image is None:
        p.error(f'Could not read {args.rgb}')
    torch.set_num_threads(1)
    ids=predict(args.checkpoint,args.sha256,image,args.weights)
    if not cv2.imwrite(str(args.output),ids):
        raise OSError(f'Could not write {args.output}')
    print('Lane class pixel counts (background / white / yellow / stop):', np.bincount(ids.ravel(),minlength=4).tolist())
