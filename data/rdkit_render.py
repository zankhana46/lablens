"""Render a SMILES string to an image in a randomized style.

Three small pieces:
  sample_style  - draw random style parameters (pure randomness, no drawing)
  render        - draw the molecule from SMILES + a Style (deterministic)
  save          - write the image as JPEG or PNG according to the Style

Because a Style fully determines the image, we store it in each example's
metadata and can regenerate any image exactly.
"""

from __future__ import annotations

import io
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageFilter
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

POLAR_ATOMS = frozenset({7, 8})  # N, O


@dataclass(frozen=True)
class RenderConfig:
    seed: int
    canvas_px: tuple[int, int]
    black_white_prob: float
    bond_width: tuple[float, float]
    rotate_prob: float
    explicit_methyl_prob: float
    polar_h_prob: float
    font_scale: tuple[float, float]
    noise_prob: float
    noise_sigma: tuple[float, float]
    blur_prob: float
    blur_radius: tuple[float, float]
    jpeg_prob: float
    jpeg_quality: tuple[int, int]


@dataclass(frozen=True)
class Style:
    width: int
    height: int
    black_white: bool
    bond_width: float
    rotate: float
    explicit_methyl: bool
    polar_h: bool
    font_scale: float
    noise_sigma: float  # 0 = no noise
    noise_seed: int
    blur_radius: float  # 0 = no blur
    jpeg_quality: int | None  # None = save as PNG

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(path: Path) -> RenderConfig:
    raw = yaml.safe_load(path.read_text())
    return RenderConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})


def rng_for(seed: int, key: str) -> random.Random:
    """A random generator unique to one example, so output never depends on loop order."""
    return random.Random(f"{seed}:{key}")


def sample_style(rng: random.Random, cfg: RenderConfig) -> Style:
    return Style(
        width=rng.randint(*cfg.canvas_px),
        height=rng.randint(*cfg.canvas_px),
        black_white=rng.random() < cfg.black_white_prob,
        bond_width=round(rng.uniform(*cfg.bond_width), 2),
        rotate=round(rng.uniform(0, 360), 1) if rng.random() < cfg.rotate_prob else 0.0,
        explicit_methyl=rng.random() < cfg.explicit_methyl_prob,
        polar_h=rng.random() < cfg.polar_h_prob,
        font_scale=round(rng.uniform(*cfg.font_scale), 2),
        noise_sigma=round(rng.uniform(*cfg.noise_sigma), 2) if rng.random() < cfg.noise_prob else 0.0,
        noise_seed=rng.getrandbits(32),
        blur_radius=round(rng.uniform(*cfg.blur_radius), 2) if rng.random() < cfg.blur_prob else 0.0,
        jpeg_quality=rng.randint(*cfg.jpeg_quality) if rng.random() < cfg.jpeg_prob else None,
    )


def _with_polar_hydrogens(mol: Chem.Mol) -> Chem.Mol:
    idxs = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() in POLAR_ATOMS and a.GetTotalNumHs() > 0]
    return Chem.AddHs(mol, onlyOnAtoms=idxs) if idxs else mol


def render(smiles: str, style: Style) -> Image.Image:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"unparseable SMILES: {smiles}")
    if style.polar_h:
        mol = _with_polar_hydrogens(mol)

    drawer = rdMolDraw2D.MolDraw2DCairo(style.width, style.height)
    opts = drawer.drawOptions()
    opts.bondLineWidth = style.bond_width
    opts.rotate = style.rotate
    opts.explicitMethyl = style.explicit_methyl
    opts.baseFontSize = style.font_scale
    if style.black_white:
        opts.useBWAtomPalette()
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    img = Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGB")
    return degrade(img, style.blur_radius, style.noise_sigma, style.noise_seed)


def degrade(img: Image.Image, blur_radius: float, noise_sigma: float, noise_seed: int) -> Image.Image:
    """Optional Gaussian blur, then per-pixel noise. 0 disables each. Shared with the plot renderer."""
    if blur_radius > 0:
        img = img.filter(ImageFilter.GaussianBlur(blur_radius))
    if noise_sigma > 0:
        noise = np.random.default_rng(noise_seed).normal(0, noise_sigma, (img.height, img.width, 1))
        img = Image.fromarray(np.clip(np.asarray(img) + noise, 0, 255).astype(np.uint8))
    return img


def save_image(img: Image.Image, stem: Path, jpeg_quality: int | None) -> Path:
    """Write as JPEG at the given quality, or PNG if None; returns the final path."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    if jpeg_quality is None:
        path = stem.with_suffix(".png")
        img.save(path)
    else:
        path = stem.with_suffix(".jpg")
        img.save(path, "JPEG", quality=jpeg_quality)
    return path


def save(img: Image.Image, stem: Path, style: Style) -> Path:
    return save_image(img, stem, style.jpeg_quality)
