#!/usr/bin/env python3
"""Generate local Clipstral parity fixtures using Mistral's Hugging Face code."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer


def read_frames(path, count, square=False):
    capture = cv2.VideoCapture(str(path))
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < 1:
            raise ValueError(f"cannot decode {path}")
        frames = []
        for i in np.linspace(0, total - 1, count).round().astype(int):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"cannot decode frame {i} of {path}")
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if square:
                # Save the exact crop shared by the upstream keep-ratio
                # processor and the Go image API.
                side = min(image.size)
                left, top = ((extent - side) // 2 for extent in image.size)
                image = image.crop((left, top, left + side, top + side))
            frames.append(image)
        return frames
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("media", type=Path, help="directory with the official image_00.jpg, image_01.jpg and video_02.mp4")
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--video-size", type=int, default=112)
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--video-only", action="store_true", help="skip the text and image reference passes")
    parser.add_argument("--square-video", action="store_true", help="center-crop sampled source frames before keep-ratio processing")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    model = AutoModel.from_pretrained(args.checkpoint, trust_remote_code=True, dtype=torch.float32, local_files_only=True).eval()

    def processor(size):
        return AutoImageProcessor.from_pretrained(
            args.checkpoint, trust_remote_code=True, local_files_only=True, size=size
        )

    video_processor = processor(args.video_size)
    texts = [
        "iconic windmill",
        "a gothic cathedral",
        "a statue in a sunny square",
        "Eine gotische Kathedrale – 東京の風景",
        "e\u0301  Café 42\n\n光🙂",
        "a dog running in a field",
        "a bird taking flight",
        "a ship sailing on the ocean",
        "",
    ]
    reference = {"texts": [], "images": [], "videos": []}
    with torch.inference_mode():
        if not args.video_only:
            tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=True, local_files_only=True)
            image_processor = processor(args.image_size)
            for text in texts:
                tokens = tokenizer(text, return_tensors="pt")
                embedding = model.get_text_features(tokens.input_ids, tokens.attention_mask)[0]
                reference["texts"].append({"text": text, "ids": tokens.input_ids[0].tolist(), "embedding": embedding.tolist()})
            for i in range(2):
                image = Image.open(args.media / f"image_{i:02}.jpg").convert("RGB")
                file = f"image_{i:02}.png"
                image.save(args.output / file)
                pixels = image_processor(image)["pixel_values"]
                embedding = model.get_image_features(pixels)[0]
                reference["images"].append({"file": file, "size": args.image_size, "embedding": embedding.tolist()})
        frames = read_frames(args.media / "video_02.mp4", args.frames, args.square_video)
        files = []
        for i, frame in enumerate(frames):
            file = f"frame_{i:02}.png"
            frame.save(args.output / file)
            files.append(file)
        pixels = torch.stack(video_processor(frames)["pixel_values"])
        embedding = model.get_video_features([pixels])[0]
        reference["videos"].append({
            "files": files,
            "size": args.video_size,
            "width": pixels.shape[-1],
            "height": pixels.shape[-2],
            "embedding": embedding.tolist(),
        })
    (args.output / "reference.json").write_text(json.dumps(reference), encoding="utf-8")


if __name__ == "__main__":
    main()
