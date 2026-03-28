from __future__ import annotations

from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
from skimage.data import shepp_logan_phantom
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio
from skimage.transform import resize


def create_output_dir(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)


def load_phantom(size: int = 256) -> np.ndarray:
    """
    Load and resize the Shepp-Logan phantom.
    This is a standard synthetic image widely used in tomographic and MRI experiments.
    """
    phantom = shepp_logan_phantom()
    phantom = resize(phantom, (size, size), anti_aliasing=True)
    return phantom.astype(np.float32)


def fft2c(image: np.ndarray) -> np.ndarray:
    """
    Centered 2D FFT.
    """
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(image)))


def ifft2c(kspace: np.ndarray) -> np.ndarray:
    """
    Centered 2D inverse FFT.
    """
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(kspace)))


def create_cartesian_mask(shape: Tuple[int, int], acceleration: int = 4, center_fraction: float = 0.08) -> np.ndarray:
    """
    Create a simple Cartesian undersampling mask:
    - keeps every Nth k-space line
    - preserves a fully sampled low-frequency center band
    """
    h, w = shape
    mask = np.zeros((h, w), dtype=np.float32)

    # Keep every acceleration-th row
    mask[::acceleration, :] = 1.0

    # Fully sample center band
    center_h = max(1, int(h * center_fraction))
    start = h // 2 - center_h // 2
    end = start + center_h
    mask[start:end, :] = 1.0

    return mask


def reconstruct_from_kspace(image: np.ndarray, mask: np.ndarray) -> dict:
    """
    Simulate MRI acquisition and reconstruction from undersampled k-space.
    """
    kspace_full = fft2c(image)
    kspace_under = kspace_full * mask

    recon_full = np.abs(ifft2c(kspace_full))
    recon_under = np.abs(ifft2c(kspace_under))

    mse = mean_squared_error(recon_full, recon_under)
    psnr = peak_signal_noise_ratio(recon_full, recon_under, data_range=recon_full.max() - recon_full.min())

    return {
        "image": image,
        "kspace_full": kspace_full,
        "kspace_under": kspace_under,
        "recon_full": recon_full,
        "recon_under": recon_under,
        "mask": mask,
        "mse": float(mse),
        "psnr": float(psnr),
    }


def save_visualization(results: dict, output_dir: Path) -> None:
    """
    Save a summary figure of the reconstruction pipeline.
    """
    image = results["image"]
    recon_full = results["recon_full"]
    recon_under = results["recon_under"]
    mask = results["mask"]
    kspace_full = results["kspace_full"]
    kspace_under = results["kspace_under"]

    # Log-scale magnitude for k-space display
    kspace_full_vis = np.log1p(np.abs(kspace_full))
    kspace_under_vis = np.log1p(np.abs(kspace_under))
    error_map = np.abs(recon_full - recon_under)

    plt.figure(figsize=(14, 10))

    plt.subplot(2, 3, 1)
    plt.imshow(image, cmap="gray")
    plt.title("Original Phantom")
    plt.axis("off")

    plt.subplot(2, 3, 2)
    plt.imshow(kspace_full_vis, cmap="gray")
    plt.title("Full k-Space (log scale)")
    plt.axis("off")

    plt.subplot(2, 3, 3)
    plt.imshow(mask, cmap="gray")
    plt.title("Undersampling Mask")
    plt.axis("off")

    plt.subplot(2, 3, 4)
    plt.imshow(recon_full, cmap="gray")
    plt.title("Full Reconstruction")
    plt.axis("off")

    plt.subplot(2, 3, 5)
    plt.imshow(recon_under, cmap="gray")
    plt.title("Undersampled Reconstruction")
    plt.axis("off")

    plt.subplot(2, 3, 6)
    plt.imshow(error_map, cmap="hot")
    plt.title("Absolute Error Map")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_dir / "reconstruction_summary.png", dpi=220, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(6, 6))
    plt.imshow(kspace_under_vis, cmap="gray")
    plt.title("Undersampled k-Space (log scale)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_dir / "undersampled_kspace.png", dpi=220, bbox_inches="tight")
    plt.close()


def print_summary(results: dict) -> None:
    print("\n=== MRI Reconstruction Summary ===")
    print(f"MSE  : {results['mse']:.6f}")
    print(f"PSNR : {results['psnr']:.2f} dB")
    print("Saved outputs to the output/ directory.")


def main() -> None:
    root_dir = Path(__file__).resolve().parent.parent
    output_dir = root_dir / "output"
    create_output_dir(output_dir)

    image = load_phantom(size=256)
    mask = create_cartesian_mask(image.shape, acceleration=4, center_fraction=0.08)
    results = reconstruct_from_kspace(image, mask)

    save_visualization(results, output_dir)
    print_summary(results)


if __name__ == "__main__":
    main()