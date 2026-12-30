"""Turn images and sentences into vectors that can be compared.

CLIP was trained on pictures with captions, so an image and a sentence that
describes it end up close together. All vectors have length 1, so the dot
product of two vectors is their cosine similarity.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

TILES = 5
MODEL, WEIGHTS = "ViT-B-32", "laion2b_s34b_b79k"


def cut_tiles(image, count=TILES):
    """`count` squares as high as the image, evenly spaced from left to right.

    `prepare` keeps only the middle square of a wide image. On a 1242 x 375 image,
    5 squares cover everything, overlap by 42%, and the middle one is what `prepare` keeps.
    """
    side = image.height
    lefts = [round(i * (image.width - side) / (count - 1)) for i in range(count)]
    return [image.crop((left, 0, left + side, side)) for left in lefts]


class Encoder:
    def __init__(self, model=MODEL, weights=WEIGHTS):
        import open_clip  # here, so that the rest of the project works without PyTorch
        import torch
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, _, self.prepare = open_clip.create_model_and_transforms(model, pretrained=weights)
        self.model = self.model.to(self.device).eval()
        self.tokenize = open_clip.get_tokenizer(model)

    def images(self, paths, batch=32):
        """(N, D) float32. Each image is scaled and cropped to a square by `prepare`."""
        return self._encode(paths, batch, lambda image: [image])[:, 0]

    def tiles(self, paths, batch=8):
        """(N, TILES, D) float32."""
        return self._encode(paths, batch, cut_tiles)

    def _encode(self, paths, batch, cut):
        """(N, pictures per image, D). `cut` turns one image into a list of pictures."""
        load = lambda path: self.torch.stack([self.prepare(p) for p in cut(Image.open(path).convert("RGB"))])
        parts = []
        # Reading PNGs takes longer than the model, so several are read at once.
        with self.torch.inference_mode(), ThreadPoolExecutor(4) as pool:
            for i in range(0, len(paths), batch):
                pictures = self.torch.stack(list(pool.map(load, paths[i:i + batch])))
                vectors = self.model.encode_image(pictures.flatten(0, 1).to(self.device), normalize=True)
                parts.append(vectors.float().cpu().numpy().reshape(*pictures.shape[:2], -1))
        return np.concatenate(parts)

    def text(self, sentence):
        """(D,) float32."""
        with self.torch.inference_mode():
            vector = self.model.encode_text(self.tokenize([sentence]).to(self.device), normalize=True)
        return vector[0].float().cpu().numpy()
