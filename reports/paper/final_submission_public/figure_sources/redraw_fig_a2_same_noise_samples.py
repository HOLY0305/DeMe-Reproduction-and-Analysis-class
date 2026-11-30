from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "assets" / "paired_samples").is_dir())
SELECTION_CSV = PACKAGE_ROOT / "figure_sources" / "data" / "figure6_paired_sample_selection.csv"
SCALE_CSV = PACKAGE_ROOT / "figures" / "coordinate_redraw_v1" / "data" / "figure4_scale_curve.csv"
SAMPLES_ROOT = REPO_ROOT / "assets" / "paired_samples"
OUTPUT = PACKAGE_ROOT / "figures" / "fig_a2_same_noise_samples.png"
PAPER_COPY = OUTPUT

INK = "#25313C"
BLUE_GRAY = "#68788F"
BLUE = "#3778A8"
WINE = "#831E40"
FRAME = "#D8DCE1"
WHITE = "#FFFFFF"

FONT_PATH = Path(r"C:\Windows\Fonts\arial.ttf")
if FONT_PATH.exists():
    font_manager.fontManager.addfont(str(FONT_PATH))

mpl.rcParams.update(
    {
        "figure.facecolor": WHITE,
        "savefig.facecolor": WHITE,
        "font.family": "Arial",
        "font.size": 9,
        "text.color": INK,
        "axes.unicode_minus": False,
        "savefig.bbox": "tight",
    }
)

MODEL_ORDER = ("P8_EMA_raw", "P10_equal", "P11_s0p5")
MODEL_STYLE = {
    "P8_EMA_raw": ("Raw", BLUE_GRAY),
    "P10_equal": ("Equal", BLUE),
    "P11_s0p5": (r"Scaled $s=0.5$", WINE),
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    records = [
        row
        for row in read_csv(SELECTION_CSV)
        if int(row["sample_index"]) < 6 and row["model_id"] in MODEL_ORDER
    ]
    if len(records) != 18 or not all(row["verified"].lower() == "true" for row in records):
        raise ValueError("Expected 18 verified paired-sample records for noise indices 00–05.")

    by_key = {(int(row["sample_index"]), row["model_id"]): row for row in records}
    for sample_index in range(6):
        group = [by_key[(sample_index, model_id)] for model_id in MODEL_ORDER]
        for field in ("noise_sha256", "sampler", "seed"):
            if len({row[field] for row in group}) != 1:
                raise ValueError(f"Paired samples differ in {field} for noise {sample_index:02d}.")

    scale_values = {round(float(row["s"]), 2): float(row["FID"]) for row in read_csv(SCALE_CSV)}
    fids = {
        "P8_EMA_raw": scale_values[0.0],
        "P10_equal": scale_values[1.0],
        "P11_s0p5": scale_values[0.5],
    }

    # Two compact blocks keep the six noise cases readable at single-column width.
    fig = plt.figure(figsize=(7.1, 3.55), facecolor=WHITE)
    grid = fig.add_gridspec(
        5,
        9,
        width_ratios=(1.10, 1, 1, 1, 0.18, 1.10, 1, 1, 1),
        height_ratios=(0.28, 0.38, 1, 1, 1),
        left=0.015,
        right=0.985,
        top=0.985,
        bottom=0.025,
        wspace=0.035,
        hspace=0.065,
    )

    block_specs = ((0, 0, 3, "a", "Noise 00–02"), (5, 3, 6, "b", "Noise 03–05"))
    for label_col, first_index, last_index, panel, title in block_specs:
        image_start = label_col + 1
        title_ax = fig.add_subplot(grid[0, label_col : image_start + 3])
        title_ax.axis("off")
        title_ax.text(
            0.5,
            0.5,
            f"({panel}) {title}",
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            color=INK,
        )

        for offset, model_id in enumerate(MODEL_ORDER):
            ax = fig.add_subplot(grid[1, image_start + offset])
            ax.axis("off")
            label, color = MODEL_STYLE[model_id]
            ax.text(
                0.5,
                0.69,
                label,
                ha="center",
                va="center",
                fontsize=10.5,
                fontweight="bold",
                color=color,
            )
            ax.text(
                0.5,
                0.13,
                f"FID {fids[model_id]:.3f}",
                ha="center",
                va="center",
                fontsize=9.0,
                fontweight="bold",
                color=color,
            )

        for row_num, sample_index in enumerate(range(first_index, last_index), start=2):
            row_ax = fig.add_subplot(grid[row_num, label_col])
            row_ax.axis("off")
            row_ax.text(
                0.5,
                0.5,
                f"Noise {sample_index:02d}",
                ha="center",
                va="center",
                fontsize=9.3,
                fontweight="bold",
                color=INK,
            )

            for offset, model_id in enumerate(MODEL_ORDER):
                record = by_key[(sample_index, model_id)]
                relative = record["relative_path"].replace("\\", "/")
                prefix = "assets/paired_samples/"
                if not relative.startswith(prefix):
                    raise ValueError(f"Unexpected sample path in selection table: {relative}")
                sample_path = SAMPLES_ROOT / relative[len(prefix) :]
                with Image.open(sample_path) as source:
                    image = source.convert("RGB")
                    if image.size != (32, 32):
                        raise ValueError(f"Expected a 32×32 sample: {sample_path}")
                    ax = fig.add_subplot(grid[row_num, image_start + offset])
                    ax.imshow(image, interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_xlim(-0.5, 31.5)
                ax.set_ylim(31.5, -0.5)
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_color(FRAME)
                    spine.set_linewidth(0.7)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=600, pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
