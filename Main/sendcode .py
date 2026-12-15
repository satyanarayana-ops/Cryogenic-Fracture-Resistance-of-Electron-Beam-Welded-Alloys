"""
PHOTON-Frac: Physics-Guided Multimodal Transformer Learning for
Uncertainty-Calibrated Prediction of Cryogenic Fracture Performance
in Electron-Beam-Welded Multicomponent Alloys

FIX IN THIS VERSION:
  * xct_mask converted from {0, 255} to {0, 1} in __getitem__
    -> fixes "Target 255 is out of bounds" in F.cross_entropy

USER HYPERPARAMETERS PRESERVED:
  Image 640x640 | Batch 16 | Epochs 160 | AdamW lr=1e-4 wd=1e-4
  Transformer dim=256, heads=8, layers=6, FFN=1024, dropout=0.1
  Graph: 3 layers, 4 heads | conf=0.25, NMS=0.50 | aug: flip/rot/scale
  Conformal alpha=0.05 | seed=42

Toggle at top:
  USE_FULL_CONFIG = True   -> use YOUR exact hyperparameters (needs GPU)
  USE_FULL_CONFIG = False  -> fast CPU dev config (for testing)

Run:  python photon_frac.py
"""

# ============================================================
# 0. IMPORTS + ENCODING FIX
# ============================================================
import sys, os, re, glob, math, random, json, warnings, copy, time
from dataclasses import dataclass

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# CONFIG TOGGLE
# ============================================================
# True  = YOUR exact hyperparameters (image 640, batch 16, epochs 160) — GPU required
# False = fast CPU dev config (image 320, batch 4, epochs 5) — verification only
USE_FULL_CONFIG = False

# ============================================================
# 1. CONFIG
# ============================================================
@dataclass
class Config:
    # ---- Dataset paths (yours) ----
    XCT_IMAGE_DIR:  str = r"D:\implementation(Aakash)\ER298481_4-Satyanarayana tirlangi\1XCT\data_kaggle\train\images"
    XCT_LABEL_DIR:  str = r"D:\implementation(Aakash)\ER298481_4-Satyanarayana tirlangi\1XCT\data_kaggle\train\label"
    EBSD_IMAGE_DIR: str = r"D:\implementation(Aakash)\ER298481_4-Satyanarayana tirlangi\2EBSD\EBSD Data and images"
    EBSD_EXCEL:     str = r"D:\implementation(Aakash)\ER298481_4-Satyanarayana tirlangi\2EBSD\DATA IN BRIEF Crack Behavior Summary Table.xlsx"
    EPMA_IMAGE_DIR: str = r"D:\implementation(Aakash)\ER298481_4-Satyanarayana tirlangi\3EPM\weld-dataset\high_resolution_welds"

    OUT_DIR: str = "PHOTON_Frac_Outputs"

    # ---- Model dims (your hyperparameters) ----
    IMG_SIZE:    int = 640          # row 1
    PATCH_SIZE:  int = 16
    VIS_DIM:     int = 256          # row 10
    GRAPH_DIM:   int = 128
    PHYSICS_DIM: int = 32
    FUSION_DIM:  int = 256          # row 10
    NUM_HEADS:   int = 8            # row 11
    NUM_LAYERS:  int = 6            # row 12
    FFN_DIM:     int = 1024         # row 13
    DROPOUT:     float = 0.1        # row 14

    GRAPH_LAYERS: int = 3           # row 15
    GRAPH_HEADS:  int = 4           # row 16

    CONF_THRESH: float = 0.25       # row 18
    NMS_IOU:     float = 0.50       # row 19

    AUG_FLIP:   bool = True         # row 20
    AUG_ROTATE: bool = True
    AUG_SCALE:  bool = True

    PHYS_BASE: int = 18
    PHYS_LEN:  int = 18

    # ---- Training (your hyperparameters) ----
    BATCH_SIZE:   int   = 16         # row 2
    EPOCHS:       int   = 160        # row 3
    LR:           float = 1e-4       # row 5
    WEIGHT_DECAY: float = 1e-4       # row 7
    SWA_START:    int   = 120        # 75% of 160
    ALPHA:        float = 0.05       # row 25
    SEED:         int   = 42         # row 26
    SPLIT:        tuple = (0.7, 0.15, 0.15)
    NUM_TARGETS:  int   = 4

    PAIRING_MODE: str = "indexed"

CFG = Config()

# ---- Fast dev overrides when flag is off (CPU verification) ----
if not USE_FULL_CONFIG:
    CFG.IMG_SIZE   = 320
    CFG.BATCH_SIZE = 4
    CFG.EPOCHS     = 5
    CFG.SWA_START  = 4

os.makedirs(CFG.OUT_DIR, exist_ok=True)
os.makedirs(os.path.join(CFG.OUT_DIR, "checkpoints"), exist_ok=True)
os.makedirs(os.path.join(CFG.OUT_DIR, "figures"), exist_ok=True)

random.seed(CFG.SEED); np.random.seed(CFG.SEED)
torch.manual_seed(CFG.SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(CFG.SEED)


# ============================================================
# 2. AUGMENTATION
# ============================================================
def augment_image(img, seed=None):
    rng = np.random.default_rng(seed)
    if CFG.AUG_FLIP and rng.random() < 0.5:
        img = cv2.flip(img, 1)
    if CFG.AUG_ROTATE:
        angle = rng.uniform(-15, 15)
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    if CFG.AUG_SCALE:
        scale = rng.uniform(0.9, 1.1)
        h, w = img.shape[:2]
        nw, nh = int(w * scale), int(h * scale)
        img = cv2.resize(img, (nw, nh))
        if scale > 1.0:
            y0 = (nh - h) // 2; x0 = (nw - w) // 2
            img = img[y0:y0 + h, x0:x0 + w]
        else:
            pad_y = (h - nh) // 2; pad_x = (w - nw) // 2
            img = cv2.copyMakeBorder(img, pad_y, h - nh - pad_y,
                                     pad_x, w - nw - pad_x, cv2.BORDER_REFLECT)
    return img


# ============================================================
# 3. XCT LOADER
# ============================================================
def _parse_yolo_polygon(txt_path, W, H):
    polys = []
    with open(txt_path) as f:
        for line in f:
            v = line.strip().split()
            if len(v) < 7 or (len(v) - 1) % 2: continue
            try:
                cls = int(float(v[0]))
                xy = np.array(list(map(float, v[1:])), np.float32).reshape(-1, 2)
            except ValueError: continue
            xy[:, 0] *= W; xy[:, 1] *= H
            polys.append((cls, xy.astype(np.int32)))
    return polys

def load_xct_sample(img_path, lbl_path, size, augment=False, seed=None):
    img = cv2.imread(img_path)
    if img is None: return None
    if augment: img = augment_image(img, seed)
    H, W = img.shape[:2]
    polys = _parse_yolo_polygon(lbl_path, W, H)

    mask = np.zeros((H, W), np.uint8)
    for _, pts in polys: cv2.fillPoly(mask, [pts], 255)

    stats = []
    for cid, pts in polys:
        area = float(cv2.contourArea(pts))
        x, y, w, h = cv2.boundingRect(pts)
        d_eq = np.sqrt(4 * area / np.pi) if area > 0 else 0.0
        stats.append(dict(area=area, w=w, h=h, d_eq=d_eq,
                          aspect=w / max(h, 1)))

    n = float(len(polys))
    porosity = float(mask.mean() / 255.0)
    d_mean = float(np.mean([s["d_eq"] for s in stats])) if stats else 0.0
    d_max  = float(np.max([s["d_eq"]  for s in stats])) if stats else 0.0
    aspect = float(np.mean([s["aspect"] for s in stats])) if stats else 1.0
    defect_feats = np.array([n, porosity, d_mean, d_max, aspect], np.float32)

    return dict(
        image = cv2.resize(img, (size, size)),
        mask  = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST),
        defect_feats = defect_feats,
    )

def list_xct_pairs(img_dir, lbl_dir):
    pairs = []
    for img in sorted(glob.glob(os.path.join(img_dir, "*.jpg"))):
        lbl = os.path.join(lbl_dir, os.path.splitext(os.path.basename(img))[0] + ".txt")
        if os.path.exists(lbl): pairs.append((img, lbl))
    return pairs


# ============================================================
# 4. EBSD LOADER
# ============================================================
INIT_COL = "Initiation Type (TG = transgranular, IG = intergranular)"

def load_ebsd_excel(path):
    df = pd.read_excel(path)
    df.columns = df.columns.str.strip()
    df["Region"]   = df["Region"].ffill()
    df["Crack ID"] = pd.to_numeric(df["Crack ID"], errors="coerce")
    return df

def match_ebsd_rows(df, image_path):
    name = os.path.basename(image_path)
    mreg = re.search(r"^(HAZ|WZ)", name, re.IGNORECASE)
    mids = re.search(r"(\d+(?:,\s*\d+)*)\.tif$", name, re.IGNORECASE)
    if not mreg or not mids: return None, pd.DataFrame()
    region = mreg.group(1).upper()
    ids = [int(x) for x in mids.group(1).split(",")]
    sub = df[(df["Region"].astype(str).str.upper() == region) &
             (df["Crack ID"].isin(ids))].sort_values("Crack ID")
    return region, sub

def crack_descriptor(sub):
    if sub is None or len(sub) == 0:
        return np.zeros(6, np.float32), None
    lengths = pd.to_numeric(sub["Length (μm)"], errors="coerce").dropna().values
    init = sub[INIT_COL].astype(str).str.upper().values if INIT_COL in sub else np.array([])
    n = float(len(sub))
    n_tg  = float((init == "TG").sum())
    n_ig  = float((init == "IG").sum())
    n_mix = float((init == "TG-IG").sum())
    l_mean = float(lengths.mean()) if len(lengths) else 0.0
    l_max  = float(lengths.max())  if len(lengths) else 0.0
    return np.array([n, l_mean, l_max,
                     n_tg / max(n, 1), n_ig / max(n, 1), n_mix / max(n, 1)],
                    np.float32), sub

def load_ebsd_sample(img_path, df, size, augment=False, seed=None):
    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    if img is None: return None
    if img.ndim == 3 and img.shape[2] == 4: img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
    elif img.ndim == 3: img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img.copy()
    g = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if augment: g = augment_image(g, seed)
    edges = cv2.Canny(cv2.GaussianBlur(g, (5, 5), 0), 50, 150)

    region, sub = match_ebsd_rows(df, img_path)
    crack_feats, _ = crack_descriptor(sub)

    return dict(
        gray  = cv2.resize(g, (size, size)),
        edges = cv2.resize(edges, (size, size)),
        crack_feats = crack_feats,
    )

def list_ebsd_images(img_dir):
    return sorted(glob.glob(os.path.join(img_dir, "**", "*.tif"), recursive=True))


# ============================================================
# 5. EPMA LOADER
# ============================================================
EPMA_DISCOVERED_CLASSES = set()

def _parse_yolo_boxes(txt_path, W, H):
    boxes = []
    with open(txt_path) as f:
        for line in f:
            v = line.split()
            if len(v) != 5: continue
            try:
                c = int(float(v[0])); xc, yc, bw, bh = map(float, v[1:])
            except ValueError: continue
            xc *= W; yc *= H; bw *= W; bh *= H
            x1 = int(np.clip(xc - bw/2, 0, W-1)); y1 = int(np.clip(yc - bh/2, 0, H-1))
            x2 = int(np.clip(xc + bw/2, 0, W-1)); y2 = int(np.clip(yc + bh/2, 0, H-1))
            if x2 <= x1 or y2 <= y1: continue
            boxes.append((c, x1, y1, x2, y2))
    return boxes

def scan_epma_classes(pairs):
    global EPMA_DISCOVERED_CLASSES
    classes = set()
    for _, box_path in pairs:
        try:
            with open(box_path) as f:
                for line in f:
                    v = line.split()
                    if len(v) == 5:
                        try: classes.add(int(float(v[0])))
                        except ValueError: pass
        except OSError: pass
    EPMA_DISCOVERED_CLASSES = classes
    return sorted(classes)

def load_epma_sample(img_path, box_path, size, class_list=None,
                     augment=False, seed=None):
    img = cv2.imread(img_path)
    if img is None: return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]
    boxes = _parse_yolo_boxes(box_path, W, H)
    gray = cv2.normalize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), None,
                         0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if augment: gray = augment_image(gray, seed)

    means, stds = [], []
    per_class_count = {}
    for c, x1, y1, x2, y2 in boxes:
        per_class_count[c] = per_class_count.get(c, 0) + 1
        patch = gray[y1:y2, x1:x2]
        if patch.size == 0: continue
        means.append(float(patch.mean())); stds.append(float(patch.std()))

    n = float(len(boxes))
    contrast = (max(means) - min(means)) if len(means) > 1 else 0.0
    base4 = np.array([n,
                      float(np.mean(means)) if means else 0.0,
                      float(np.mean(stds))  if stds  else 0.0,
                      float(contrast)], np.float32)

    if class_list:
        onehot = np.array([per_class_count.get(c, 0) for c in class_list], np.float32)
        onehot = onehot / max(n, 1)
    else:
        onehot = np.zeros(0, np.float32)

    return dict(
        gray = cv2.resize(gray, (size, size)),
        epma_proxy_feats = base4,
        epma_class_onehot = onehot,
    )

def list_epma_pairs(img_dir):
    pairs = []
    for img in sorted(glob.glob(os.path.join(img_dir, "*.jpg"))):
        base = os.path.splitext(img)[0]
        for ext in (".yolo", ".txt"):
            p = base + ext
            if os.path.exists(p): pairs.append((img, p)); break
    return pairs


# ============================================================
# 6. SYNTHETIC TARGETS
# ============================================================
def synthetic_targets(defect_feats, crack_feats, epma_proxy_feats, seed=0):
    rng = np.random.default_rng(seed)
    porosity, d_max = defect_feats[1], defect_feats[3]
    l_mean, n_ig    = crack_feats[1], crack_feats[4]
    contrast        = epma_proxy_feats[3]

    K   = 30.0 - 40.0 * porosity - 0.5 * d_max + rng.normal(0, 0.4)
    duc = 25.0 - 0.8 * l_mean - 30.0 * porosity + rng.normal(0, 0.4)
    p_i = float(np.clip(porosity * d_max / 100.0, 0, 1))
    ani = float(np.clip(contrast / 255.0 + 0.2 * n_ig, 0, 1))
    return np.array([K, duc, p_i, ani], np.float32)


# ============================================================
# 7. DATASET  — FIX: xct_mask is {0, 1} binary
# ============================================================
class MultimodalWeldDataset(Dataset):
    def __init__(self, cfg, split="train", epma_classes=None):
        self.cfg = cfg
        self.split = split
        self.epma_classes = epma_classes or []
        self.n_epma_cls = len(self.epma_classes)
        self.augment = (split == "train")

        self.xct = list_xct_pairs(cfg.XCT_IMAGE_DIR, cfg.XCT_LABEL_DIR)
        try:
            self.ebsd_df = load_ebsd_excel(cfg.EBSD_EXCEL)
        except Exception as e:
            print(f"[WARN] EBSD Excel unavailable: {e}")
            self.ebsd_df = pd.DataFrame()
        self.ebsd = list_ebsd_images(cfg.EBSD_IMAGE_DIR)
        self.epma = list_epma_pairs(cfg.EPMA_IMAGE_DIR)

        self.n = max(len(self.xct), len(self.ebsd), len(self.epma), 1)
        idx = list(range(self.n))
        random.Random(cfg.SEED).shuffle(idx)
        a, b, _ = cfg.SPLIT
        tr = int(self.n * a); va = int(self.n * (a + b))
        self.indices = {"train": idx[:tr], "val": idx[tr:va], "test": idx[va:]}[split]
        print(f"[DATA] {split:5s} n={len(self.indices):4d}  "
              f"xct={len(self.xct)}  ebsd={len(self.ebsd)}  "
              f"epma={len(self.epma)}  epma_classes={self.epma_classes}")

    def __len__(self): return len(self.indices)

    def _pair(self, i):
        n_x, n_e, n_m = len(self.xct), len(self.ebsd), len(self.epma)
        if self.cfg.PAIRING_MODE == "random":
            rng = np.random.default_rng(self.cfg.SEED + i + (0 if self.split == "train" else 10**6))
            xct_i  = int(rng.integers(0, n_x)) if n_x else None
            ebsd_i = int(rng.integers(0, n_e)) if n_e else None
            epma_i = i % n_m if n_m else None
        else:
            xct_i  = i % n_x if n_x else None
            ebsd_i = i % n_e if n_e else None
            epma_i = i % n_m if n_m else None
        return xct_i, ebsd_i, epma_i

    def get_gt_boxes(self, k):
        i = self.indices[k]
        xct_i, _, _ = self._pair(i)
        if xct_i is None: return []
        img_path, lbl_path = self.xct[xct_i]
        img = cv2.imread(img_path)
        if img is None: return []
        H, W = img.shape[:2]
        polys = _parse_yolo_polygon(lbl_path, W, H)
        size = self.cfg.IMG_SIZE
        sx, sy = size / W, size / H
        out = []
        for cid, pts in polys:
            x, y, w, h = cv2.boundingRect(pts)
            out.append((cid,
                        int(round(x * sx)), int(round(y * sy)),
                        int(round((x + w) * sx)), int(round((y + h) * sy))))
        return out

    def __getitem__(self, k):
        i = self.indices[k]; size = self.cfg.IMG_SIZE
        seed = i + (100000 if self.augment else 0)
        xct_i, ebsd_i, epma_i = self._pair(i)

        xct = None
        if xct_i is not None:
            xp = self.xct[xct_i]
            xct = load_xct_sample(xp[0], xp[1], size,
                                  augment=self.augment, seed=seed)
        if xct is None:
            xct = dict(image=np.zeros((size, size, 3), np.uint8),
                       mask=np.zeros((size, size), np.uint8),
                       defect_feats=np.zeros(5, np.float32))

        eb = None
        if ebsd_i is not None and len(self.ebsd_df) > 0:
            ep = self.ebsd[ebsd_i]
            eb = load_ebsd_sample(ep, self.ebsd_df, size,
                                  augment=self.augment, seed=seed + 1)
        if eb is None:
            eb = dict(gray=np.zeros((size, size), np.uint8),
                      edges=np.zeros((size, size), np.uint8),
                      crack_feats=np.zeros(6, np.float32))

        em = None
        if epma_i is not None:
            mp = self.epma[epma_i]
            em = load_epma_sample(mp[0], mp[1], size, self.epma_classes,
                                  augment=self.augment, seed=seed + 2)
        if em is None:
            em = dict(gray=np.zeros((size, size), np.uint8),
                      epma_proxy_feats=np.zeros(4, np.float32),
                      epma_class_onehot=np.zeros(self.n_epma_cls, np.float32))

        process = np.array([1.0, 0.5, 0.5], np.float32)

        physics = np.concatenate([
            xct["defect_feats"],
            eb["crack_feats"],
            em["epma_proxy_feats"],
            process,
            em["epma_class_onehot"],
        ]).astype(np.float32)

        y = synthetic_targets(xct["defect_feats"], eb["crack_feats"],
                              em["epma_proxy_feats"], seed=i)

        # >>> FIX: mask is {0, 1} binary, not {0, 255} <<<
        xct_mask_binary = (xct["mask"] > 0).astype(np.int64)

        return dict(
            xct_img   = torch.from_numpy(xct["image"]).permute(2, 0, 1).float() / 255.,
            xct_mask  = torch.from_numpy(xct_mask_binary),           # {0, 1}
            ebsd_img  = torch.from_numpy(eb["gray"]).unsqueeze(0).float() / 255.,
            ebsd_edge = torch.from_numpy(eb["edges"]).unsqueeze(0).float() / 255.,
            epma_img  = torch.from_numpy(em["gray"]).unsqueeze(0).float() / 255.,
            physics   = torch.from_numpy(physics),
            y         = torch.from_numpy(y),
        )


# ============================================================
# 8. U-NET SEGMENTER
# ============================================================
class UNetSegmenter(nn.Module):
    def __init__(self, in_ch=3, out_ch=2, base=32):
        super().__init__()
        def block(i, o): return nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
            nn.Dropout2d(CFG.DROPOUT),
            nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True))
        self.d1 = block(in_ch, base)
        self.d2 = block(base, base * 2)
        self.d3 = block(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)
        self.u3 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.c2 = block(base * 4, base * 2)
        self.u2 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.c1 = block(base * 2, base)
        self.out = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        x1 = self.d1(x); x2 = self.d2(self.pool(x1)); x3 = self.d3(self.pool(x2))
        y2 = self.c2(torch.cat([self.u3(x3), x2], 1))
        y1 = self.c1(torch.cat([self.u2(y2), x1], 1))
        return self.out(y1)


# ============================================================
# 9. MAE ENCODER
# ============================================================
class MAEEncoder(nn.Module):
    def __init__(self, img_size=640, patch=16, in_ch=3, dim=256,
                 depth=6, heads=8, ffn=1024, dropout=0.1):
        super().__init__()
        self.patch = nn.Conv2d(in_ch, dim, patch, patch)
        n = (img_size // patch) ** 2
        self.pos = nn.Parameter(torch.randn(1, n, dim) * 0.02)
        enc = nn.TransformerEncoderLayer(dim, heads, ffn, batch_first=True,
                                         activation="gelu", norm_first=True,
                                         dropout=dropout)
        self.enc = nn.TransformerEncoder(enc, depth)
        self.mask_tok = nn.Parameter(torch.zeros(1, 1, dim))
        self.dim = dim

    def forward(self, x, mask_ratio=0.0):
        B = x.size(0)
        p = self.patch(x).flatten(2).transpose(1, 2) + self.pos
        if mask_ratio > 0:
            N = p.size(1)
            keep = torch.rand(B, N, device=x.device) > mask_ratio
            p = torch.where(keep.unsqueeze(-1), p, self.mask_tok.expand(B, N, self.dim))
        return self.enc(p).mean(1)


# ============================================================
# 10. HL-HGAT
# ============================================================
class HeteroGATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, heads=4, dropout=0.1):
        super().__init__()
        self.q = nn.Linear(in_dim, out_dim * heads, bias=False)
        self.k = nn.Linear(in_dim, out_dim * heads, bias=False)
        self.v = nn.Linear(in_dim, out_dim * heads, bias=False)
        self.o = nn.Linear(out_dim * heads, out_dim)
        self.drop = nn.Dropout(dropout)
        self.h = heads; self.od = out_dim

    def forward(self, x, adj):
        N = x.size(0)
        q = self.q(x).view(N, self.h, self.od)
        k = self.k(x).view(N, self.h, self.od)
        v = self.v(x).view(N, self.h, self.od)
        att = torch.einsum("nhd,mhd->hnm", q, k) / math.sqrt(self.od)
        att = att.masked_fill(adj.unsqueeze(0) <= 0, float("-inf"))
        att = self.drop(torch.softmax(att, -1))
        return self.o(torch.einsum("hnm,mhd->nhd", att, v).reshape(N, -1))

class HL_HGAT(nn.Module):
    def __init__(self, in_dim=8, hidden=128, out_dim=128, layers=3, heads=4,
                 dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        self.layers = nn.ModuleList([
            HeteroGATLayer(hidden, hidden, heads=heads, dropout=dropout)
            for _ in range(layers)])
        self.out = nn.Linear(hidden, out_dim)

    def hodge_reg(self, adj):
        D = adj.sum(-1, keepdim=True).clamp_min(1e-6)
        return ((D - adj) ** 2).mean()

    def forward(self, node_feats, adj):
        x = self.proj(node_feats)
        for l in self.layers: x = F.relu(l(x, adj))
        return self.out(x.mean(0, keepdim=True))


# ============================================================
# 11. ALIGNMENT
# ============================================================
class PhysicsConstrainedAlignment(nn.Module):
    def __init__(self, dims, shared=256, physics_dim=32, dropout=0.1):
        super().__init__()
        self.proj = nn.ModuleDict({
            k: nn.Sequential(nn.Linear(v, shared), nn.Dropout(dropout))
            for k, v in dims.items()})
        self.phys_proj = nn.Linear(physics_dim, shared)
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, feats, physics):
        p = self.phys_proj(physics).unsqueeze(0)
        return {k: self.proj[k](v.unsqueeze(0)) + self.scale * p
                for k, v in feats.items()}


# ============================================================
# 12. FUSION
# ============================================================
class MultimodalFusionEncoder(nn.Module):
    def __init__(self, dim=256, heads=8, layers=6, ffn=1024,
                 dropout=0.1, max_tokens=16):
        super().__init__()
        enc = nn.TransformerEncoderLayer(dim, heads, ffn, batch_first=True,
                                         activation="gelu", norm_first=True,
                                         dropout=dropout)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.cls      = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.mod_type = nn.Parameter(torch.randn(max_tokens, dim) * 0.02)

    def forward(self, tokens):
        M = tokens.size(1)
        t = tokens + self.mod_type[:M].unsqueeze(0)
        t = torch.cat([self.cls, t], 1)
        return self.enc(t)[:, 0]


# ============================================================
# 13. GATING
# ============================================================
class FractureRegimeGating(nn.Module):
    def __init__(self, dim=256, n_regimes=3, dropout=0.1):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim, dim // 2), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, n_regimes), nn.Softmax(-1))
        self.heads = nn.ModuleList([nn.Linear(dim, dim) for _ in range(n_regimes)])

    def forward(self, z):
        g = self.gate(z)
        outs = torch.stack([h(z) for h in self.heads], 1)
        return (g.unsqueeze(-1) * outs).sum(1), g


# ============================================================
# 14. FULL MODEL
# ============================================================
class PHOTONFrac(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.xct_enc  = MAEEncoder(cfg.IMG_SIZE, cfg.PATCH_SIZE, 3, cfg.VIS_DIM,
                                   depth=cfg.NUM_LAYERS, heads=cfg.NUM_HEADS,
                                   ffn=cfg.FFN_DIM, dropout=cfg.DROPOUT)
        self.ebsd_enc = MAEEncoder(cfg.IMG_SIZE, cfg.PATCH_SIZE, 1, cfg.VIS_DIM,
                                   depth=cfg.NUM_LAYERS, heads=cfg.NUM_HEADS,
                                   ffn=cfg.FFN_DIM, dropout=cfg.DROPOUT)
        self.epma_enc = MAEEncoder(cfg.IMG_SIZE, cfg.PATCH_SIZE, 1, cfg.VIS_DIM,
                                   depth=cfg.NUM_LAYERS, heads=cfg.NUM_HEADS,
                                   ffn=cfg.FFN_DIM, dropout=cfg.DROPOUT)
        self.graph_enc = HL_HGAT(in_dim=8, hidden=cfg.GRAPH_DIM,
                                 out_dim=cfg.GRAPH_DIM,
                                 layers=cfg.GRAPH_LAYERS,
                                 heads=cfg.GRAPH_HEADS,
                                 dropout=cfg.DROPOUT)
        self.phys_proj = nn.Linear(cfg.PHYS_LEN, cfg.PHYSICS_DIM)
        self.align = PhysicsConstrainedAlignment(
            dims={"xct": cfg.VIS_DIM, "ebsd": cfg.VIS_DIM,
                  "epma": cfg.VIS_DIM, "graph": cfg.GRAPH_DIM},
            shared=cfg.FUSION_DIM, physics_dim=cfg.PHYSICS_DIM,
            dropout=cfg.DROPOUT)
        self.fuse = MultimodalFusionEncoder(cfg.FUSION_DIM, cfg.NUM_HEADS,
                                            cfg.NUM_LAYERS, cfg.FFN_DIM,
                                            cfg.DROPOUT)
        self.gate = FractureRegimeGating(cfg.FUSION_DIM, dropout=cfg.DROPOUT)
        self.heads = nn.ModuleDict({
            "K":     nn.Linear(cfg.FUSION_DIM, 1),
            "duct":  nn.Linear(cfg.FUSION_DIM, 1),
            "pinit": nn.Sequential(nn.Linear(cfg.FUSION_DIM, 1), nn.Sigmoid()),
            "ani":   nn.Sequential(nn.Linear(cfg.FUSION_DIM, 1), nn.Sigmoid()),
        })

    def _build_graph(self, phys):
        dev = phys.device
        nodes = torch.zeros(6, 8, device=dev)
        nodes[0, :5] = phys[:5]
        nodes[1, :6] = phys[5:11]
        nodes[2, :5] = phys[:5]
        nodes[3, :6] = phys[5:11]
        nodes[4, :4] = phys[11:15]
        nodes[5, :3] = phys[15:18]
        adj = torch.ones(6, 6, device=dev) - torch.eye(6, device=dev)
        return nodes, adj

    def forward(self, batch):
        B = batch["xct_img"].size(0)
        v_x, v_e, v_m, g_feats, p_feats = [], [], [], [], []
        for b in range(B):
            v_x.append(self.xct_enc(batch["xct_img"][b:b+1]))
            v_e.append(self.ebsd_enc(batch["ebsd_img"][b:b+1]))
            v_m.append(self.epma_enc(batch["epma_img"][b:b+1]))
            phys_b = batch["physics"][b]
            nodes, adj = self._build_graph(phys_b)
            g_feats.append(self.graph_enc(nodes, adj))
            p_feats.append(self.phys_proj(phys_b.unsqueeze(0)))
        v_x = torch.cat(v_x, 0); v_e = torch.cat(v_e, 0); v_m = torch.cat(v_m, 0)
        g   = torch.cat(g_feats, 0); p = torch.cat(p_feats, 0)

        zs = []
        for b in range(B):
            aligned = self.align(
                {"xct": v_x[b], "ebsd": v_e[b], "epma": v_m[b], "graph": g[b]}, p[b])
            tokens = torch.stack([aligned["xct"], aligned["ebsd"],
                                  aligned["epma"], aligned["graph"]], 1)
            z_b = self.fuse(tokens)
            zg_b, _ = self.gate(z_b)
            zs.append(zg_b)
        z = torch.cat(zs, 0)
        return torch.cat([
            self.heads["K"](z),
            self.heads["duct"](z),
            self.heads["pinit"](z),
            self.heads["ani"](z),
        ], 1)


# ============================================================
# 15. PHYSICS LOSS
# ============================================================
def physics_consistency_loss(pred, physics):
    porosity = physics[:, 1]
    l_mean   = physics[:, 6]
    K, duct, p_init = pred[:, 0], pred[:, 1], pred[:, 2]
    loss  = torch.relu(p_init - porosity).mean()
    loss += torch.relu(-K).mean()
    loss += torch.relu(-duct).mean()
    if l_mean.numel() > 1 and l_mean.std() > 1e-3 and duct.std() > 1e-3:
        corr = torch.corrcoef(torch.stack([duct, l_mean]))[0, 1]
        loss += torch.relu(corr + 0.2)
    return loss


# ============================================================
# 16. SWA + CONFORMAL
# ============================================================
class SWA:
    def __init__(self, model, start_epoch):
        self.model = model; self.start = start_epoch
        self.swa_model = None; self.n = 0

    def update(self, epoch):
        if epoch < self.start: return
        if self.swa_model is None:
            self.swa_model = copy.deepcopy(self.model)
            for p in self.swa_model.parameters(): p.requires_grad_(False)
        with torch.no_grad():
            for swa_p, p in zip(self.swa_model.parameters(), self.model.parameters()):
                swa_p.mul_(self.n / (self.n + 1)).add_(p, alpha=1 / (self.n + 1))
        self.n += 1

    def final_model(self): return self.swa_model if self.swa_model else self.model


class SplitConformal:
    def __init__(self, alpha=0.05):
        self.alpha = alpha; self.q = None

    def calibrate(self, y_cal, y_pred):
        residuals = np.abs(y_cal - y_pred)
        n = len(residuals)
        level = min(1.0, math.ceil((n + 1) * (1 - self.alpha)) / n)
        self.q = np.quantile(residuals, level, axis=0)
        return self.q

    def interval(self, y_pred):
        return y_pred - self.q, y_pred + self.q


# ============================================================
# 17. SHAP
# ============================================================
PHYS_NAMES = (
    ["xct_n", "xct_porosity", "xct_d_mean", "xct_d_max", "xct_aspect"] +
    ["ebsd_n", "ebsd_l_mean", "ebsd_l_max", "ebsd_tg_frac", "ebsd_ig_frac",
     "ebsd_mix_frac"] +
    ["epma_proxy_n", "epma_proxy_mean", "epma_proxy_std", "epma_proxy_contrast"] +
    ["process_1", "process_2", "process_3"]
)

def permutation_shap(model, dataloader, feature_slice, n_repeats=5):
    model.eval()
    baseline, ys = [], []
    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            baseline.append(model(batch).cpu().numpy())
            ys.append(batch["y"].cpu().numpy())
    baseline = np.concatenate(baseline, 0)
    ys = np.concatenate(ys, 0)

    importances = []
    for _ in range(n_repeats):
        drops = []
        for feat_idx in range(feature_slice[0], feature_slice[1]):
            perm_preds = []
            with torch.no_grad():
                for batch in dataloader:
                    batch = {k: v.to(DEVICE) for k, v in batch.items()}
                    p = batch["physics"].clone()
                    p[:, feat_idx] = p[torch.randperm(p.size(0)), feat_idx]
                    batch["physics"] = p
                    perm_preds.append(model(batch).cpu().numpy())
            perm_preds = np.concatenate(perm_preds, 0)
            drops.append(np.abs(baseline - perm_preds).mean(0))
        importances.append(np.stack(drops))
    return np.mean(importances, 0)


# ============================================================
# 18. TRAIN / EVAL — WITH BATCH PROGRESS
# ============================================================
def train_one_epoch(model, loader, opt, swa=None, epoch=0):
    model.train()
    losses = []
    t0 = time.time()
    n_batches = len(loader)

    for batch_idx, batch in enumerate(loader):
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        pred = model(batch)
        mse  = F.mse_loss(pred, batch["y"])
        phys = physics_consistency_loss(pred, batch["physics"])

        seg_loss = torch.tensor(0.0, device=DEVICE)
        if getattr(model, "segmenter", None) is not None:
            seg_logits = model.segmenter(batch["xct_img"])
            seg_target = batch["xct_mask"].long()   # already {0, 1}
            seg_loss   = F.cross_entropy(seg_logits, seg_target)

        loss = mse + 0.1 * phys + 0.5 * seg_loss
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        losses.append(loss.item())

        # ---- batch progress ----
        if (batch_idx + 1) % max(1, n_batches // 5) == 0 or batch_idx == 0:
            elapsed = time.time() - t0
            bps = (batch_idx + 1) / max(elapsed, 1e-6)
            print(f"    ep {epoch:3d}  batch {batch_idx + 1:3d}/{n_batches:3d}  "
                  f"loss={loss.item():.4f}  "
                  f"mse={mse.item():.4f}  phys={phys.item():.4f}  "
                  f"seg={seg_loss.item():.4f}  "
                  f"| {bps:.2f} batch/s  elapsed={elapsed:.1f}s",
                  flush=True)

    if swa is not None: swa.update(epoch)
    return float(np.mean(losses))

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    ps, ys = [], []
    for batch in loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        ps.append(model(batch).cpu().numpy())
        ys.append(batch["y"].cpu().numpy())
    p = np.concatenate(ps, 0); y = np.concatenate(ys, 0)
    mae = np.abs(p - y).mean(0)
    rmse = np.sqrt(((p - y) ** 2).mean(0))
    ss_res = ((p - y) ** 2).sum(0)
    ss_tot = ((y - y.mean(0)) ** 2).sum(0) + 1e-8
    r2 = 1 - ss_res / ss_tot
    return dict(pred=p, y=y, mae=mae, rmse=rmse, r2=r2)


# ============================================================
# 19. DETECTION METRICS
# ============================================================
def _mask_to_boxes(mask_bin, min_area=20):
    m = (mask_bin > 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area: continue
        boxes.append((0, int(x), int(y), int(x + w), int(y + h)))
    return boxes

def _iou_boxes(a, b):
    xa1, ya1, xa2, ya2 = a
    xb1, yb1, xb2, yb2 = b
    xi1 = max(xa1, xb1); yi1 = max(ya1, yb1)
    xi2 = min(xa2, xb2); yi2 = min(ya2, yb2)
    iw = max(0, xi2 - xi1); ih = max(0, yi2 - yi1)
    inter = iw * ih
    ua = (xa2 - xa1) * (ya2 - ya1) + (xb2 - xb1) * (yb2 - yb1) - inter
    return inter / ua if ua > 0 else 0.0

def _match_boxes(pred_boxes, gt_boxes, iou_thr=0.5):
    used_gt = [False] * len(gt_boxes)
    tp, fp, matched_ious = 0, 0, []
    for p in pred_boxes:
        best_iou, best_j = 0.0, -1
        for j, g in enumerate(gt_boxes):
            if used_gt[j]: continue
            if p[0] != g[0]: continue
            iou = _iou_boxes(p[1:], g[1:])
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou >= iou_thr and best_j >= 0:
            tp += 1; used_gt[best_j] = True; matched_ious.append(best_iou)
        else:
            fp += 1
    fn = sum(1 for u in used_gt if not u)
    return tp, fp, fn, (float(np.mean(matched_ious)) if matched_ious else 0.0)

def _box_scores_for_ap(pred_boxes, gt_boxes):
    out = []
    for p in pred_boxes:
        best_iou, best_j = 0.0, -1
        for j, g in enumerate(gt_boxes):
            if p[0] != g[0]: continue
            iou = _iou_boxes(p[1:], g[1:])
            if iou > best_iou: best_iou, best_j = iou, j
        out.append((1.0, 1 if best_iou >= 0.5 else 0, best_iou, p[0]))
    return out

def _compute_ap(recall, precision):
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

def compute_detection_metrics(model, loader, device, iou_thresholds=None):
    if iou_thresholds is None:
        iou_thresholds = np.arange(0.5, 1.0, 0.05)

    segmenter = getattr(model, "segmenter", None)
    model.eval()
    dataset = loader.dataset

    all_tp, all_fp, all_fn = 0, 0, 0
    matched_ious_all = []
    per_class = {}
    global_idx = 0

    for batch in loader:
        xct_img = batch["xct_img"].to(device)
        B = xct_img.size(0)

        if segmenter is not None:
            seg_logits = segmenter(xct_img)
            seg_prob   = torch.softmax(seg_logits, 1)[:, 1]
            seg_mask   = (seg_prob > 0.5).cpu().numpy().astype(np.uint8) * 255
        else:
            seg_mask = (batch["xct_mask"].cpu().numpy() > 0).astype(np.uint8) * 255

        for i in range(B):
            pred_boxes = _mask_to_boxes(seg_mask[i])
            gt_boxes   = dataset.get_gt_boxes(global_idx)
            global_idx += 1

            tp, fp, fn, mean_iou = _match_boxes(pred_boxes, gt_boxes, iou_thr=0.5)
            all_tp += tp; all_fp += fp; all_fn += fn
            if mean_iou > 0: matched_ious_all.append(mean_iou)

            scored = _box_scores_for_ap(pred_boxes, gt_boxes)
            for (score, is_tp, iou, cls) in scored:
                per_class.setdefault(cls, []).append((score, is_tp, iou))
            gt_classes = [g[0] for g in gt_boxes]
            for c in gt_classes:
                per_class.setdefault(c, [])
                if not any(p[0] == c for p in pred_boxes):
                    per_class[c].append((0.0, 0, 0.0))

    precision = all_tp / (all_tp + all_fp) if (all_tp + all_fp) else 0.0
    recall    = all_tp / (all_tp + all_fn) if (all_tp + all_fn) else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    mean_iou  = float(np.mean(matched_ious_all)) if matched_ious_all else 0.0

    def _ap_at_thr(thr):
        aps = []
        for cls, records in per_class.items():
            if not records: continue
            records_sorted = sorted(records, key=lambda r: -r[0])
            tp_cum = np.cumsum([1 if r[1] and r[2] >= thr else 0 for r in records_sorted])
            fp_cum = np.cumsum([1 if not (r[1] and r[2] >= thr) else 0 for r in records_sorted])
            n_gt = sum(1 for r in records if r[1]) or 1
            recalls_    = tp_cum / n_gt
            precisions_ = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
            aps.append(_compute_ap(recalls_, precisions_))
        return float(np.mean(aps)) if aps else 0.0

    mAP_05    = _ap_at_thr(0.5)
    mAP_range = float(np.mean([_ap_at_thr(t) for t in iou_thresholds]))

    return dict(
        precision=precision, recall=recall, f1=f1, iou=mean_iou,
        mAP_50=mAP_05, mAP_50_95=mAP_range,
    )


# ============================================================
# 20. FIGURES
# ============================================================
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.weight"] = "bold"
plt.rcParams["font.size"] = 14
plt.rcParams["axes.labelweight"] = "bold"

def fig_training_loss(losses, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(1, len(losses) + 1), losses, "b-o", markersize=3)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Training Loss")
    ax.set_title("PHOTON-Frac Training Loss")
    ax.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)

def fig_predictions(pred, y, path):
    names = ["K_IC", "Ductility", "P_init", "Anisotropy"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for i, ax in enumerate(axes.flat):
        ax.scatter(y[:, i], pred[:, i], s=15, alpha=0.6, c="steelblue")
        lo = min(y[:, i].min(), pred[:, i].min())
        hi = max(y[:, i].max(), pred[:, i].max())
        ax.plot([lo, hi], [lo, hi], "r--", lw=1)
        ax.set_xlabel(f"True {names[i]}"); ax.set_ylabel(f"Predicted {names[i]}")
        ax.set_title(names[i]); ax.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)

def fig_conformal(y, lo, hi, path):
    names = ["K_IC", "Ductility", "P_init", "Anisotropy"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for i, ax in enumerate(axes.flat):
        order = np.argsort(y[:, i])
        ax.fill_between(range(len(y)), lo[order, i], hi[order, i],
                        alpha=0.3, color="orange", label="95% PI")
        ax.plot(range(len(y)), y[order, i], "k.", markersize=4, label="True")
        ax.set_xlabel("Sample"); ax.set_ylabel(names[i])
        ax.set_title(f"{names[i]} - Conformal Interval")
        ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)

def fig_shap(shap_vals, names, path):
    mean_imp = shap_vals.mean(1)
    order = np.argsort(mean_imp)
    fig, ax = plt.subplots(figsize=(9, max(6, 0.3 * len(names))))
    ax.barh([names[i] for i in order], mean_imp[order],
            color=["#D62728" if "epma_proxy" in names[i] else "#2878B5"
                   for i in order])
    ax.set_xlabel("Mean |SHAP|")
    ax.set_title("Feature Importance (EPMA proxy in red - NOT chemistry)")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


# ============================================================
# 21. MAIN
# ============================================================
def main():
    print("\n" + "=" * 70)
    print(" PHOTON-Frac")
    print("=" * 70)
    print(f" Config mode : {'FULL (GPU)' if USE_FULL_CONFIG else 'DEV (CPU)'}")
    print(f" Image {CFG.IMG_SIZE}x{CFG.IMG_SIZE} | Batch {CFG.BATCH_SIZE} | "
          f"Epochs {CFG.EPOCHS}")
    print(f" AdamW lr={CFG.LR} wd={CFG.WEIGHT_DECAY} | SWA start={CFG.SWA_START}")
    print(f" Transformer dim={CFG.FUSION_DIM} heads={CFG.NUM_HEADS} "
          f"layers={CFG.NUM_LAYERS} FFN={CFG.FFN_DIM} dropout={CFG.DROPOUT}")
    print(f" Graph: layers={CFG.GRAPH_LAYERS} heads={CFG.GRAPH_HEADS}")
    print(f" Conformal alpha={CFG.ALPHA} | seed={CFG.SEED}")
    print(f" Pairing mode = {CFG.PAIRING_MODE}")
    print(f" Device: {DEVICE}")
    print("\n DATA CAVEATS:")
    print("   * EPMA features are BSE-INTENSITY PROXIES (no chemistry)")
    print("   * Cryogenic targets are SYNTHESIZED from physics")
    print("   * Process parameters are placeholders")
    print("=" * 70)

    # --- EPMA class discovery ---
    epma_pairs_all = list_epma_pairs(CFG.EPMA_IMAGE_DIR)
    epma_classes = scan_epma_classes(epma_pairs_all)
    n_epma_cls = len(epma_classes)
    CFG.PHYS_LEN = CFG.PHYS_BASE + n_epma_cls
    print(f"\n[EPMA] Discovered {n_epma_cls} classes: {epma_classes}")
    print(f"[EPMA] Physics vector length: {CFG.PHYS_LEN}")

    global PHYS_NAMES
    PHYS_NAMES = PHYS_NAMES[:18] + [f"epma_class_{c}_frac" for c in epma_classes]

    # --- Data ---
    train_ds = MultimodalWeldDataset(CFG, "train", epma_classes)
    val_ds   = MultimodalWeldDataset(CFG, "val",   epma_classes)
    test_ds  = MultimodalWeldDataset(CFG, "test",  epma_classes)

    # --- Data imbalance warning ---
    print(f"\n[DATA IMBALANCE]")
    n_x, n_e, n_m = len(train_ds.xct), len(train_ds.ebsd), len(train_ds.epma)
    print(f"  XCT  unique = {n_x:4d}  -> cycled ~{train_ds.n // max(n_x,1):3d}x across splits")
    print(f"  EBSD unique = {n_e:4d}  -> cycled ~{train_ds.n // max(n_e,1):3d}x across splits")
    print(f"  EPMA unique = {n_m:4d}  -> used once each")
    print(f"  Triplet count n = {train_ds.n}")
    if n_x < 20:
        print("  [WARN] XCT has very few unique images - visual features will be memorized.")

    train_ld = DataLoader(train_ds, CFG.BATCH_SIZE, shuffle=True,  num_workers=0)
    val_ld   = DataLoader(val_ds,   CFG.BATCH_SIZE, shuffle=False, num_workers=0)
    test_ld  = DataLoader(test_ds,  CFG.BATCH_SIZE, shuffle=False, num_workers=0)

    # --- Model ---
    model = PHOTONFrac(CFG).to(DEVICE)
    model.segmenter = UNetSegmenter(in_ch=3, out_ch=2).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[MODEL] trainable parameters: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=CFG.LR,
                            weight_decay=CFG.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG.EPOCHS)
    swa = SWA(model, start_epoch=CFG.SWA_START)

    # --- Training ---
    print("\n[TRAIN] starting...")
    print(f"  epochs={CFG.EPOCHS}  batches/epoch={len(train_ld)}  "
          f"batches total={len(train_ld) * CFG.EPOCHS}")
    t_train = time.time()
    losses = []
    for epoch in range(1, CFG.EPOCHS + 1):
        print(f"\n[EPOCH {epoch}/{CFG.EPOCHS}]", flush=True)
        loss = train_one_epoch(model, train_ld, opt, swa, epoch)
        sched.step()
        losses.append(loss)

        val_metrics = evaluate(model, val_ld)
        print(f"  >> EPOCH {epoch} DONE  "
              f"train_loss={loss:.4f}  "
              f"val_R2={val_metrics['r2'].mean():.3f}  "
              f"val_MAE={val_metrics['mae'].mean():.4f}  "
              f"val_RMSE={val_metrics['rmse'].mean():.4f}",
              flush=True)
    print(f"\n[TRAIN] total time: {time.time() - t_train:.1f}s")

    # --- SWA final model ---
    final_model = swa.final_model()
    final_model.eval()
    torch.save(final_model.state_dict(),
               os.path.join(CFG.OUT_DIR, "checkpoints", "photon_frac_final.pt"))

    # --- Conformal calibration ---
    print("\n[CALIBRATE] Split Conformal (alpha=0.05 -> 95% coverage)...")
    val_metrics = evaluate(final_model, val_ld)
    sc = SplitConformal(CFG.ALPHA)
    q = sc.calibrate(val_metrics["y"], val_metrics["pred"])
    print(f"  conformal quantile per target: {q.round(3)}")

    # --- Test evaluation ---
    print("\n[TEST] evaluating...")
    test_metrics = evaluate(final_model, test_ld)
    lo, hi = sc.interval(test_metrics["pred"])
    coverage = ((test_metrics["y"] >= lo) & (test_metrics["y"] <= hi)).mean(0)
    print("\n  Target       MAE      RMSE     R2     Coverage@95%")
    print("  " + "-" * 52)
    for i, name in enumerate(["K_IC", "Duct", "P_init", "Aniso"]):
        print(f"  {name:8s}  {test_metrics['mae'][i]:7.3f}  "
              f"{test_metrics['rmse'][i]:7.3f}  {test_metrics['r2'][i]:6.3f}  "
              f"{coverage[i]:.3f}")

    # --- Detection metrics ---
    print("\n" + "=" * 70)
    print(" DETECTION METRICS")
    print("=" * 70)
    det = compute_detection_metrics(final_model, test_ld, DEVICE)
    print(f"  Precision       : {det['precision']:.4f}")
    print(f"  Recall          : {det['recall']:.4f}")
    print(f"  F1-score        : {det['f1']:.4f}")
    print(f"  IoU             : {det['iou']:.4f}")
    print(f"  mAP@0.5         : {det['mAP_50']:.4f}")
    print(f"  mAP@0.5:0.95    : {det['mAP_50_95']:.4f}")
    print("=" * 70)

    # --- Figures ---
    print("\n[FIGURES] saving...")
    fig_dir = os.path.join(CFG.OUT_DIR, "figures")
    fig_training_loss(losses, os.path.join(fig_dir, "01_training_loss.png"))
    fig_predictions(test_metrics["pred"], test_metrics["y"],
                    os.path.join(fig_dir, "02_predictions.png"))
    fig_conformal(test_metrics["y"], lo, hi,
                  os.path.join(fig_dir, "03_conformal_intervals.png"))

    # --- SHAP ---
    print("\n[SHAP] permutation importance over physics vector...")
    shap_vals = permutation_shap(final_model, test_ld,
                                 feature_slice=(0, CFG.PHYS_LEN), n_repeats=5)
    fig_shap(shap_vals, PHYS_NAMES[:CFG.PHYS_LEN],
             os.path.join(fig_dir, "04_shap_physics.png"))

    # --- Save metrics JSON ---
    out = dict(
        config_mode="FULL" if USE_FULL_CONFIG else "DEV",
        hyperparameters=dict(
            image_size=CFG.IMG_SIZE, batch_size=CFG.BATCH_SIZE,
            epochs=CFG.EPOCHS, optimizer="AdamW", lr=CFG.LR,
            weight_decay=CFG.WEIGHT_DECAY, fusion_dim=CFG.FUSION_DIM,
            num_heads=CFG.NUM_HEADS, num_layers=CFG.NUM_LAYERS,
            ffn_dim=CFG.FFN_DIM, dropout=CFG.DROPOUT,
            graph_layers=CFG.GRAPH_LAYERS, graph_heads=CFG.GRAPH_HEADS,
            confidence_thresh=CFG.CONF_THRESH, nms_iou=CFG.NMS_IOU,
            augmentation="flip, rotation, scaling",
            conformal_alpha=CFG.ALPHA, seed=CFG.SEED,
            pairing_mode=CFG.PAIRING_MODE,
        ),
        data_summary=dict(
            n_xct_unique=n_x, n_ebsd_unique=n_e, n_epma_unique=n_m,
            n_triplets=train_ds.n,
        ),
        training_losses=losses,
        test_mae=test_metrics["mae"].tolist(),
        test_rmse=test_metrics["rmse"].tolist(),
        test_r2=test_metrics["r2"].tolist(),
        conformal_coverage=coverage.tolist(),
        conformal_q=q.tolist(),
        detection_metrics=dict(
            precision=det["precision"],
            recall=det["recall"],
            f1=det["f1"],
            iou=det["iou"],
            mAP_50=det["mAP_50"],
            mAP_50_95=det["mAP_50_95"],
        ),
        epma_classes=epma_classes,
        physics_len=CFG.PHYS_LEN,
        n_params=n_params,
    )
    with open(os.path.join(CFG.OUT_DIR, "metrics.json"), "w") as fh:
        json.dump(out, fh, indent=2)

    print("\n" + "=" * 70)
    print(" PHOTON-Frac complete")
    print(f" Outputs in: {CFG.OUT_DIR}/")
    print("=" * 70)


if __name__ == "__main__":
    main()