#!/usr/bin/env python3
"""
Generate one A3 print-ready PDF per image in a v3 adversarial set
(by default results/physical_v3_digital/manifest.csv), for the print + photograph
follow-up.

``--dir`` selects the set, so the Logic-OOD arm exported by
export_logicood_examples.py prints through the same code path as the vanilla
one.  Sheets from a non-default set carry the arm on the caption: two A3 sheets
of the same sign from different arms are otherwise indistinguishable once
separated from the manifest; the caption is added only for non-default sets, so
default output is unchanged.

For each manifest row, generates two PDFs (clean + adversarial):
  <physical results>/<dir>/print_pdfs/{class_id}_{slug}/idx{N}_tgt{T}/input.pdf
  <physical results>/<dir>/print_pdfs/{class_id}_{slug}/idx{N}_tgt{T}/output.pdf

Each PDF is a single A3 portrait page (297x420mm) with the 64x64 source image
upscaled with nearest-neighbor (no interpolation -- preserves exact pixel
values, since blending could dilute the adversarial perturbation) to the
maximum square that fits the page width, plus a caption below identifying the
sample (for traceability once sheets are separated from the manifest).
"""

import argparse
import csv

from PIL import Image, ImageDraw, ImageFont

import paths  # noqa: E402
from physical.attack.process_v3_photos import slugify

DEFAULT_SET = "physical_v3_digital"

DPI = 300
PAGE_W_MM, PAGE_H_MM = 297.0, 420.0  # A3 portrait
SIDE_MARGIN_MM = 15.0
CAPTION_GAP_MM = 10.0
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_SIZE_MM = 5.0


def mm_to_px(mm):
    return round(mm * DPI / 25.4)


def make_page(image_path, caption_lines):
    page_w, page_h = mm_to_px(PAGE_W_MM), mm_to_px(PAGE_H_MM)
    img_side = mm_to_px(PAGE_W_MM - 2 * SIDE_MARGIN_MM)
    top = mm_to_px(SIDE_MARGIN_MM)
    left = (page_w - img_side) // 2

    page = Image.new("RGB", (page_w, page_h), "white")

    src = Image.open(image_path).convert("RGB")
    scaled = src.resize((img_side, img_side), resample=Image.NEAREST)
    page.paste(scaled, (left, top))

    draw = ImageDraw.Draw(page)
    font = ImageFont.truetype(FONT_PATH, mm_to_px(FONT_SIZE_MM))
    y = top + img_side + mm_to_px(CAPTION_GAP_MM)
    for line in caption_lines:
        draw.text((left, y), line, fill="black", font=font)
        bbox = draw.textbbox((left, y), line, font=font)
        y = bbox[3] + mm_to_px(2.0)

    return page


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default=DEFAULT_SET,
                    help="directory name under results/ holding manifest.csv + images/")
    args = ap.parse_args()

    v3_dir = paths.physical_results() / args.dir
    out_dir = v3_dir / "print_pdfs"

    with open(v3_dir / "manifest.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    print(f"Generating print PDFs for {len(rows)} samples (clean + adversarial each) "
          f"from {v3_dir.name}")

    for i, row in enumerate(rows, start=1):
        class_dir = out_dir / f"{int(row['source_class']):02d}_{slugify(row['source_class_name'])}"
        sample_dir = class_dir / f"idx{row['source_dataset_index']}_tgt{row['target_class']}"
        sample_dir.mkdir(parents=True, exist_ok=True)

        # Present only in a non-vanilla export; keeps the default output identical.
        arm = [f"ARM: {row['arm']}  kb={row['kb_consistent']}  evaded={row['evaded']}"] \
            if "arm" in row else []

        common_caption = [
            f"src: {row['source_class']:>2} {row['source_class_name']} (idx {row['source_dataset_index']})",
            f"tgt: {row['target_class']:>2} {row['target_class_name']}  |  {row['pairing_type']}",
        ]

        input_src = v3_dir / row["input_path"]
        input_page = make_page(
            input_src,
            common_caption + arm + ["CLEAN"],
        )
        input_page.save(sample_dir / "input.pdf", "PDF", resolution=DPI)

        output_src = v3_dir / row["output_path"]
        output_page = make_page(
            output_src,
            common_caption + arm + [
                f"ADVERSARIAL  pred_clean={row['pred_clean']} pred_adv={row['pred_adv']} "
                f"success={row['attack_success']} robust={row['robust_success_rate']}",
            ],
        )
        output_page.save(sample_dir / "output.pdf", "PDF", resolution=DPI)

        if i % 20 == 0 or i == len(rows):
            print(f"  [{i}/{len(rows)}] done")

    print(f"Wrote {2 * len(rows)} PDFs under {out_dir}")


if __name__ == "__main__":
    main()
