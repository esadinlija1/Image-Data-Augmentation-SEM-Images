from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class ImageFolderDataset(Dataset):

    def __init__(self, root, transform=None):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"root not a directory: {self.root}")

        self.class_names = sorted([d.name for d in self.root.iterdir()
                                   if d.is_dir()])
        self._cls_to_idx = {c: i for i, c in enumerate(self.class_names)}
        self.transform = transform

        self.items = []   # list of (path, class_name, class_idx)
        for c in self.class_names:
            for p in sorted((self.root / c).iterdir()):
                if p.suffix.lower() in IMG_EXT:
                    self.items.append((p, c, self._cls_to_idx[c]))

        if not self.items:
            raise RuntimeError(f"no images found under {self.root}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, class_name, y = self.items[i]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return {"x": img, "class_name": class_name, "y": y}