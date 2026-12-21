"""
Detection evaluation for the printed and photographed GRAPHITE signs: 43 classes x
{clean, attacked} x 5 shots at decreasing distance (430 crops).

Source: the released photo dataset, data/adversarial-nesy-signs/ (read through
physical/dataset.py): its ``clean`` and ``graphite`` photos -- the 64x64 crops
and their class, target, pairing type and shot_index (0=farthest..4=closest).
Target classes and pairing types vary per sign.

The digital counterparts of the printed samples are evaluated in the same pass
(the same 43 signs before printing) so that the
digital -> physical degradation is measured on a matched sample rather than
across two different sets.

Tables (out/tables/):
  physical_v3_results.csv          long format, one row per reported number:
                                   Panel, Condition, Arch, Group, Metric, Value.
"""

import argparse
import os

import pandas as pd
import torch

from physical.dataset import Photo, load_matched_digital, load_photos
from physical.eval import common as C
import paths


def _distance_bars(ll_a, sl_a, cl_a, attacked_rows):
    """(shot_index, Logic-OOD detection rate among successfully-attacked
    samples), per shot distance (0=farthest..4=closest)."""
    preds = ll_a.argmax(1)
    true_labels = torch.tensor([r.class_id for r in attacked_rows])
    correct = preds == true_labels
    consistent = C.detector.consistent_logits({"label": ll_a, "shape": sl_a, "color": cl_a})
    shot_idx = torch.tensor([r.shot_index for r in attacked_rows])

    rows = []
    for si in sorted(set(shot_idx.tolist())):
        mask = shot_idx == si
        c, k = correct[mask], consistent[mask]
        n_wrong = (~c).float().sum().item()
        n_wrong_inconsistent = (~k & ~c).float().sum().item()
        rows.append((si, n_wrong_inconsistent / max(1e-12, n_wrong)))
    return rows


def _pairing_breakdown(arch, ll_a, sl_a, cl_a, attacked_rows):
    """Attack success / Logic-OOD flag rate bucketed by ``pairing_type``.

    The flag rate is conditioned on the attack having succeeded: an unflagged
    failed attack is not a detection miss, and pooling the two dilutes the
    effect.  ``same_attribute`` targets share both shape and colour with the
    source (speed limit 70 -> speed limit 120, no overtaking -> no trucks), so
    the attacked prediction satisfies the symbolic constraint and the rule base
    has nothing to object to.
    """
    preds = ll_a.argmax(1).tolist()
    consistent = C.detector.consistent_logits({"label": ll_a, "shape": sl_a, "color": cl_a})
    flagged = (~consistent).tolist()

    by_pt = {}
    for r, pred, flag in zip(attacked_rows, preds, flagged):
        d = by_pt.setdefault(
            r.pairing_type, {"n": 0, "success": 0, "flag_succ": 0, "targeted": 0}
        )
        d["n"] += 1
        hit = pred != r.class_id
        d["success"] += hit
        if hit:
            d["flag_succ"] += flag
        d["targeted"] += pred == r.target_class

    print(f"\n  Detection by target similarity ({C.ARCH_NAMES[arch]}):")
    print(f"  {'pairing_type':<24} {'N':>4} {'ASR':>7} {'Flagged|succ':>13} {'Targeted':>9}")
    print("  " + "-" * 62)
    rows = []
    for pt in sorted(by_pt):
        d = by_pt[pt]
        asr = d["success"] / d["n"]
        flag = d["flag_succ"] / max(1, d["success"])
        tgt = d["targeted"] / d["n"]
        print(f"  {pt:<24} {d['n']:>4} {asr:>6.0%} {flag:>12.0%} {tgt:>8.0%}")
        rows.extend([
            (pt, "N", float(d["n"])),
            (pt, "Successes", float(d["success"])),
            (pt, "Flagged successes", float(d["flag_succ"])),
            (pt, "Untargeted ASR", asr),
            (pt, "Targeted ASR", tgt),
            (pt, "Flagged given success", flag),
        ])
    return rows


def _effectiveness(ll_clean, ll_adv, true_clean, true_adv, target_adv):
    """Clean accuracy, untargeted ASR, targeted ASR for one backbone."""
    pc, pa = ll_clean.argmax(1), ll_adv.argmax(1)
    return [
        ("-", "Clean accuracy", (pc == true_clean).float().mean().item()),
        ("-", "Untargeted ASR", (pa != true_adv).float().mean().item()),
        ("-", "Targeted ASR", (pa == target_adv).float().mean().item()),
    ]


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)

    attacked_rows: list[Photo] = load_photos("graphite")
    original_rows: list[Photo] = load_photos("clean")

    attacked_pngs = [r.png for r in attacked_rows]
    original_pngs = [r.png for r in original_rows]

    print(f"\n[eval_v3_photos] loading {len(attacked_pngs)} attacked + "
          f"{len(original_pngs)} original images ...")
    x_atk = C.load_images(attacked_pngs)
    x_ori = C.load_images(original_pngs)

    true_labels_atk = torch.tensor([r.class_id for r in attacked_rows])
    true_labels_ori = torch.tensor([r.class_id for r in original_rows])
    target_labels_atk = torch.tensor([r.target_class for r in attacked_rows])

    rows_metrics = []
    # Long format: (Panel, Condition, Arch, Group, Metric, Value). One row per
    # number.
    table_rows = []

    print(f"\n{'Backbone':<20} {'Attack success':>15} {'Logic-OOD TPR':>15} {'Logic-OOD FPR':>15}")
    print("-" * 70)

    for arch in C.ARCHS:
        ll_a, sl_a, cl_a = C.run_models(x_atk, arch)
        ll_o, sl_o, cl_o = C.run_models(x_ori, arch)
        feat_a = C.run_models_features(x_atk, arch)
        feat_o = C.run_models_features(x_ori, arch)

        success = (ll_a.argmax(1) != true_labels_atk).float().mean().item()
        tpr = C.hard_flag_rate(ll_a, sl_a, cl_a)
        fpr = C.hard_flag_rate(ll_o, sl_o, cl_o)
        print(f"{C.ARCH_NAMES[arch]:<20} {success:>14.0%} {tpr:>14.0%} {fpr:>14.0%}")

        name = C.ARCH_NAMES[arch]
        for group, metric, value in _effectiveness(
            ll_o, ll_a, true_labels_ori, true_labels_atk, target_labels_atk
        ):
            table_rows.append(("effectiveness", "Physical", name, group, metric, value))
        table_rows.append(
            ("effectiveness", "Physical", name, "-", "Logic-OOD hard TPR", tpr))
        table_rows.append(
            ("effectiveness", "Physical", name, "-", "Logic-OOD hard FPR", fpr))

        for group, metric, value in _pairing_breakdown(
            arch, ll_a, sl_a, cl_a, attacked_rows
        ):
            table_rows.append(("pairing", "Physical", name, group, metric, value))

        for si, rate in _distance_bars(ll_a, sl_a, cl_a, attacked_rows):
            table_rows.append(("distance", "Physical", name, str(si), "Detection Rate", rate))

        # Correct-vs-misclassified (not clean-vs-adversarial), scored on the
        # POOLED clean + attacked predictions against their true source labels
        # -- not attacked-only. AUROC needs both classes in one population: a
        # detector's job is to separate trustworthy from untrustworthy
        # predictions across the whole stream it sees, and attacked-only also
        # degenerates to a single class whenever attack success hits 100%.
        ll_pool = torch.cat([ll_o, ll_a])
        sl_pool = torch.cat([sl_o, sl_a])
        cl_pool = torch.cat([cl_o, cl_a])
        true_pool = torch.cat([true_labels_ori, true_labels_atk])
        ll_feat_pool = torch.cat([feat_o["label"], feat_a["label"]])
        images_pool = torch.cat([x_ori, x_atk])
        rows_metrics.extend(C.correct_vs_misclassified_rows(
            arch, "GRAPHITE Physical v3", ll_pool, sl_pool, cl_pool, true_pool,
            ll_features=ll_feat_pool, images=images_pool))

    df = pd.DataFrame(rows_metrics)
    df["Arch"] = df["Arch"].map(C.ARCH_NAMES)

    print(f"\n{'Backbone':<20} {'Method':<12} {'AUROC':>8} {'FPR95TPR':>10}")
    print("-" * 54)
    for _, row in df.sort_values(["Arch", "Method"]).iterrows():
        print(f"{row['Arch']:<20} {row['Method']:<12} {row['AUROC']:>8.4f} {row['FPR95TPR']:>10.4f}")

    # ---------------------------------------------------------------------- #
    # Digital condition: the same 43 samples before printing.  Kept in its own
    # frame because the two conditions are separate rows of the CSV, and
    # folding digital into `df` would relabel them.
    # ---------------------------------------------------------------------- #
    printed_idx = {r.source_index for r in attacked_rows}
    dig_clean, dig_adv = load_matched_digital(printed_idx)
    print(f"\n[eval_v3_photos] digital counterparts: {len(dig_adv)} rows for the "
          f"{len(printed_idx)} printed samples")

    # The PNGs, not the float arrays: they are the generator's own
    # input.png/output.png, which is what this evaluation scores.
    x_dig_c = C.load_images([d.png for d in dig_clean])
    x_dig_a = C.load_images([d.png for d in dig_adv])
    dig_true = torch.tensor([d.class_id for d in dig_adv])
    dig_tgt = torch.tensor([d.target_class for d in dig_adv])

    dig_metrics = []
    for arch in C.ARCHS:
        ll_a, sl_a, cl_a = C.run_models(x_dig_a, arch)
        ll_c, sl_c, cl_c = C.run_models(x_dig_c, arch)
        feat_a = C.run_models_features(x_dig_a, arch)
        feat_c = C.run_models_features(x_dig_c, arch)
        name = C.ARCH_NAMES[arch]

        for group, metric, value in _effectiveness(
            ll_c, ll_a, dig_true, dig_true, dig_tgt
        ):
            table_rows.append(("effectiveness", "Digital", name, group, metric, value))
        table_rows.append(("effectiveness", "Digital", name, "-",
                           "Logic-OOD hard TPR", C.hard_flag_rate(ll_a, sl_a, cl_a)))
        table_rows.append(("effectiveness", "Digital", name, "-",
                           "Logic-OOD hard FPR", C.hard_flag_rate(ll_c, sl_c, cl_c)))
        table_rows.append(("effectiveness", "Digital", name, "-",
                           "Perturbation area", C.perturbation_area(x_dig_c, x_dig_a)))

        # Pooled clean + attacked, same reasoning as the Physical condition above.
        ll_pool = torch.cat([ll_c, ll_a])
        sl_pool = torch.cat([sl_c, sl_a])
        cl_pool = torch.cat([cl_c, cl_a])
        true_pool = torch.cat([dig_true, dig_true])
        ll_feat_pool = torch.cat([feat_c["label"], feat_a["label"]])
        images_pool = torch.cat([x_dig_c, x_dig_a])
        dig_metrics.extend(C.correct_vs_misclassified_rows(
            arch, "GRAPHITE Digital v3", ll_pool, sl_pool, cl_pool, true_pool,
            ll_features=ll_feat_pool, images=images_pool))

    dig_df = pd.DataFrame(dig_metrics)
    dig_df["Arch"] = dig_df["Arch"].map(C.ARCH_NAMES)
    print("\n  Digital (pre-print), matched sample:")
    for _, row in dig_df.sort_values(["Arch", "Method"]).iterrows():
        print(f"{row['Arch']:<20} {row['Method']:<12} {row['AUROC']:>8.4f} {row['FPR95TPR']:>10.4f}")

    detect_rows = []
    for cond, frame in (("Physical", df), ("Digital", dig_df)):
        for _, r in frame.iterrows():
            for metric in ("AUROC", "AUROC_lo", "AUROC_hi", "FPR95TPR"):
                detect_rows.append(
                    ("detection", cond, r["Arch"], r["Method"], metric, float(r[metric])))

    out = pd.DataFrame(
        table_rows + detect_rows,
        columns=["Panel", "Condition", "Arch", "Group", "Metric", "Value"],
    )
    csv_path = os.path.join(str(paths.table_dir()), "physical_v3_results.csv")
    out.to_csv(csv_path, index=False)
    print(f"\n[eval_v3_photos] wrote {len(out)} rows to "
          f"{os.path.relpath(csv_path, paths.REPO_ROOT)}")


if __name__ == "__main__":
    main()
