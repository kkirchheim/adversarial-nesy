"""
Detection evaluation for the printed and photographed signs of the three attacks from the
paper: concept_inconsistency, detection_evasion (Targeted Evasion) and untargeted_evasion
(LISA signs), scored with the same detectors as GRAPHITE (physical/eval/common.py).

concept_inconsistency and detection_evasion attack the same 43 GTSRB images as GRAPHITE. The
clean reference for all three attacks is the dataset's ``clean`` photos (215 = 43 classes x
5 shots), so both sides of every comparison are photographed.

Framing per arm:
  concept_inconsistency, detection_evasion (GTSRB arms): correct_vs_misclassified_rows(), pooling
    the clean photos with the attack's photos
    (matched source_dataset_index, all 5 shots each side).
  untargeted_evasion (LISA arm): the SAME correct_vs_misclassified_rows() framing. A LISA sign has no correct GTSRB label, so every prediction on one is wrong
    by construction -- OOD is misclassified by default -- and the arm pools exactly like the
    others: the 215 clean photos as the trustworthy side, the attack's
    photos as the untrustworthy side (155 = 31 signs x 5 shots; only 31/39
    untargeted_evasion prints were photographed, reported as an explicit partial
    count, not silently presented as complete).

Every arm also gets a "Digital" condition (one clean + one attacked float tensor per sign, no
photography at all), as in eval_v3_photos.py, so the cost of printing and photographing can be
measured. untargeted_evasion's Digital condition pools the
43 clean GTSRB signs (ID) with its own 31 attacked LISA signs. Only signs that were
actually printed are used on the ID side.

All images and their metadata come from the released dataset, data/adversarial-nesy-signs/
(photographs, and the same signs before printing), through
physical/dataset.py.

It also writes the hard-reasoning cross-tab over all four attacks, which needs the GRAPHITE
photos as well. GRAPHITE's AUROC is computed in eval_v3_photos.py; only its 2x2 outcome counts
are computed here.

Output:
  out/tables/physical_batch1_detectors.csv   long format, one row per (arch, arm, condition, method)
  out/tables/physical_batch1_effectiveness.csv  attack effectiveness per (arch, arm, condition)
  out/tables/physical_hard_outcomes.csv      the 2x2 reasoning cross-tab, all 4 attacks + clean,
                                             per backbone and distance bucket
  out/tables/physical_pairing.csv            effectiveness + Logic-OOD flag rate bucketed by
                                             target-pairing type, GRAPHITE vs Targeted Evasion
                                             only (see PAIRING_ARMS for why
                                             the other two arms cannot use this grouping)
"""


import argparse
import pandas as pd
import torch

from physical.dataset import Photo, load_digital, load_matched_digital, load_photos
from physical.eval import common as C
import paths

BATCH1_ROOT = paths.batch1_photos()
# arm (table vocabulary) -> attack (dataset vocabulary), in output order.
ARM_ATTACK = {
    "concept_inconsistency": "concept_inconsistency",
    "detection_evasion": "targeted_evasion",
    "untargeted_evasion": "untargeted_evasion",
}
# The benchmark each arm's source signs come from.
ARM_BENCHMARK = {
    "concept_inconsistency": "GTSRB",
    "detection_evasion": "GTSRB",
    "untargeted_evasion": "LISA",
}

# Display names shared by the physical figure and table.
# `detection_evasion` is shown as "Targeted Evasion" -- see make_tables.py.
ARM_DISPLAY = {
    "detection_evasion": "Targeted Evasion",
    "untargeted_evasion": "Untargeted Evasion",
    "concept_inconsistency": "Concept Inconsistency",
}


def _digital_index(attack: str, benchmark: str) -> dict[str, tuple[torch.Tensor, torch.Tensor, int]]:
    """str(source_index) -> (clean tensor, attacked tensor, class) for one attack's signs.

    The exact float32 arrays of the digital dataset, not the PNGs. Callers index the result
    as ``[0]`` clean, ``[1]`` attacked, ``[2]`` class.
    """
    clean = {d.source_index: d for d in load_digital("clean", benchmark)}
    return {str(d.source_index): (clean[d.source_index].array(), d.array(), d.class_id)
            for d in load_digital(attack, benchmark)}


# A label no class index can equal, so correct_vs_misclassified_rows() marks
# every row carrying it as misclassified.
OOD_LABEL = -1


def _true_labels(arm_name: str, rows: list[Photo]) -> torch.Tensor:
    """The attacked photos' true labels; OOD_LABEL throughout for the LISA-sourced arm."""
    if ARM_BENCHMARK[arm_name] == "GTSRB":
        return torch.tensor([r.class_id for r in rows])
    return torch.full((len(rows),), OOD_LABEL, dtype=torch.long)


def _outputs(x: torch.Tensor, arch: str):
    """(images, label logits, shape logits, color logits, features) for one batch."""
    ll, sl, cl = C.run_models(x, arch)
    return x, ll, sl, cl, C.run_models_features(x, arch)


def _pool(ref, adv, true_ref, true_adv):
    """Two `_outputs` populations pooled, reference first, as
    (ll, sl, cl, true_labels, label features, images) -- the positional
    arguments of `C.correct_vs_misclassified_rows` after (arch, condition)."""
    x, ll, sl, cl = (torch.cat([r, a]) for r, a in zip(ref[:4], adv[:4]))
    return (ll, sl, cl, torch.cat([true_ref, true_adv]),
            torch.cat([ref[4]["label"], adv[4]["label"]]), x)


def arm_scores(arch: str, arm_name: str):
    """Per-image detector scores + targets for one batch1 arm's Physical
    (Recaptured) condition -- the only condition the physical-results table uses
    (COND in tools/make_tables.py). Used by compute_significance.py for
    the significance marks.

    The same pooled population main() scores for "Physical": v3's
    photographed-clean crops + this arm's photographed adversarial crops.
    """
    v3_clean_rows = load_photos("clean")
    rows = load_photos(ARM_ATTACK[arm_name])
    ll, sl, cl, true_labels, ll_feat, images = _pool(
        _outputs(C.load_images([r.png for r in v3_clean_rows]), arch),
        _outputs(C.load_images([r.png for r in rows]), arch),
        torch.tensor([r.class_id for r in v3_clean_rows]), _true_labels(arm_name, rows))
    return (C.raw_scores(arch, ll, sl, cl, ll_feat, images=images),
            C.correctness_targets(ll, true_labels))


# --------------------------------------------------------------------------- #
# Attack effectiveness on the photographed crops
# --------------------------------------------------------------------------- #
# Each arm's success predicate:
#   detection_evasion      evaded     = targeted AND kb_consistent
#   concept_inconsistency  ci_success = targeted AND NOT kb_consistent
#   untargeted_evasion     evaded     == kb_consistent
# `targeted` is `pred_adv_label == the class the attack actually used`: the dataset's
# target_class for detection_evasion, and its pinned_class for concept_inconsistency
# (the label it holds fixed). The shard CSVs' target_class is exactly those two; the
# manifest's carried-through target is not.


def _attack_targets(photos: list[Photo]) -> dict[str, int]:
    """str(source_index) -> the class the attack actually aimed at, per sign.

    Untargeted evasion aims at none; -1 never equals a prediction, and that arm's
    success predicate does not read ``targeted`` (see _success).
    """
    out = {}
    for p in photos:
        t = {"detection_evasion": p.target_class,
             "concept_inconsistency": p.pinned_class}.get(p.arm, -1)
        assert out.setdefault(str(p.source_index), t) == t, p.print_id
    return out


def _kb_consistent(ll, sl, cl):
    return C.detector.consistent_logits({"label": ll, "shape": sl, "color": cl})


def _predicates(ll, sl, cl, targets):
    """(targeted, kb_consistent) for a batch of predictions."""
    return ll.argmax(1) == torch.as_tensor(targets), _kb_consistent(ll, sl, cl)


def _success(arm: str, targeted, kb):
    if arm == "concept_inconsistency":
        return targeted & (~kb)
    if arm == "untargeted_evasion":
        return kb                      # evaded == kb_consistent for this arm
    return targeted & kb               # detection_evasion


def _effectiveness_rows(arch, arm, condition, ll, sl, cl, idxs, targets_by_idx,
                        true_labels=None, area=None):
    tgt = [targets_by_idx[str(i)] for i in idxs]
    targeted, kb = _predicates(ll, sl, cl, tgt)
    succ = _success(arm, targeted, kb)
    row = {"arm": arm, "Arch": arch, "Condition": condition, "n": len(idxs),
           "success": succ.float().mean().item(),
           "kb_consistent": kb.float().mean().item(),
           "area": area}
    # Accuracy on the attacked set alone -- no clean images mixed in. Undefined
    # for the LISA-sourced arm: a LISA sign has no correct GTSRB label, so there
    # is nothing for a prediction to be right about.
    row["accuracy"] = (float("nan") if true_labels is None else
                       (ll.argmax(1) == torch.as_tensor(true_labels)).float().mean().item())
    # Only meaningful where a target class is actually aimed at. Untargeted
    # evasion has none; concept inconsistency pins the label it already had.
    row["targeted"] = (targeted.float().mean().item()
                       if arm == "detection_evasion" else float("nan"))
    return [row]


# --------------------------------------------------------------------------- #
# Attack effectiveness bucketed by target-pairing type
# --------------------------------------------------------------------------- #
# `pairing_type` (physical/attack/select_v3_samples.py:45) is the relation between
# the source class's (shape, colour) and the target class's:
#   same_attribute         target shares both shape and colour
#   same_shape_diff_color  same shape, different colour
#   different_attribute    different shape
#
# It splits the KB's blind spot from its coverage. A successful `same_attribute`
# flip lands on a triple the knowledge base already permits, so the hard flag
# cannot fire whatever the attacker did -- GRAPHITE gets a zero flag rate there by
# construction. Bucketing an ADAPTIVE attack the same way is what separates "the attack
# defeated the reasoning layer" from "the reasoning layer had nothing to say".
#
# Only GRAPHITE and detection_evasion may be bucketed this way:
#   concept_inconsistency  pins the label to its own clean prediction, so the
#                          manifest's carried-through target_class is NOT what it
#                          aimed at (see the _attack_targets note above). The
#                          pairing label describes a target the attack never used.
#   untargeted_evasion     its `pairing_type` column is really `violation_kind`
#                          (run_untargeted_evasion_attack.py:304) -- values are
#                          both/colour_only/shape_only. Different vocabulary.
# _pairing_rows refuses those two rather than trusting the caller.
PAIRING_ARMS = ("graphite", "detection_evasion")


def _areas(x_clean, x_adv, thresh: float = 1 / 255):
    """Per-sample realized perturbation area, as a fraction of pixels.

    The batch-mean of this is exactly C.perturbation_area; kept separate because
    a per-bucket mean needs the per-sample values, and the mask itself is
    uninformative here (`mask_mode=full` for every physical arm).
    """
    diff = (x_clean - x_adv).abs().amax(dim=1)          # (N, H, W)
    return (diff > thresh).float().flatten(1).mean(1)   # (N,)


def _pairing_rows(arch, arm, condition, ll, sl, cl,
                  pairing_types, signs, targets, true_labels, areas=None):
    """Per-`pairing_type` effectiveness + Logic-OOD flag rate for one arm.

    Every per-sample column is passed explicitly rather than read out of manifest
    rows: the three manifests involved spell them differently (the photo manifests
    use ``class_id``, physical_v3_digital/manifest.csv uses ``source_class``), and
    a silent key mismatch here would misalign labels against logits.

    All of ``pairing_types``, ``signs`` (source_dataset_index), ``targets`` (the
    class actually attacked) and ``true_labels`` are aligned with ``ll``.

    Mirrors eval_v3_photos._pairing_breakdown so the GRAPHITE rows this produces
    can be checked against the `pairing` panel already in physical_v3_results.csv.
    """
    if arm not in PAIRING_ARMS:
        raise ValueError(
            f"{arm!r} cannot be bucketed by pairing_type -- see PAIRING_ARMS above")
    n_ = len(pairing_types)
    if not (len(signs) == len(targets) == len(true_labels) == ll.size(0) == n_):
        raise ValueError(
            f"misaligned inputs for {arm}/{condition}: pairing={n_} signs={len(signs)} "
            f"targets={len(targets)} labels={len(true_labels)} logits={ll.size(0)}")

    targeted, kb = _predicates(ll, sl, cl, targets)
    hit = ll.argmax(1) != torch.as_tensor(true_labels)   # untargeted: label changed
    succ_arm = _success(arm, targeted, kb) if arm != "graphite" else hit

    if areas is not None and len(areas) != n_:
        raise ValueError(f"areas misaligned for {arm}/{condition}: "
                         f"{len(areas)} against {n_}")

    by_pt = {}
    for i, pt_i in enumerate(pairing_types):
        d = by_pt.setdefault(pt_i,
                             {"signs": set(), "n": 0, "hit": 0, "tgt": 0,
                              "kb": 0, "flag_succ": 0, "arm_succ": 0, "area": []})
        d["signs"].add(signs[i])
        d["n"] += 1
        d["hit"] += int(hit[i])
        d["tgt"] += int(targeted[i])
        d["kb"] += int(kb[i])
        d["arm_succ"] += int(succ_arm[i])
        if hit[i]:
            d["flag_succ"] += int(~kb[i])      # flagged == KB violated
        if areas is not None:
            d["area"].append(float(areas[i]))

    print(f"\n  Pairing breakdown ({arch} / {arm}, {condition}):")
    print(f"  {'pairing_type':<24} {'signs':>6} {'N':>5} {'ASR':>7} "
          f"{'Targeted':>9} {'Flag|succ':>10} {'ArmSucc':>8} {'Area':>7}")
    print("  " + "-" * 84)

    out = []
    for pt in sorted(by_pt):
        d = by_pt[pt]
        n, hits = d["n"], d["hit"]
        vals = {
            "N photos": float(n),
            # The 5 shots of one print are near-duplicates, so the sign count is
            # the honest denominator for how much independent evidence a bucket
            # carries. New relative to the v3 panel, which reports photos only.
            "N signs": float(len(d["signs"])),
            # Raw counts as well as rates: a table that prints "N/M (P%)"
            # must read the denominator, not reconstruct it by multiplying a
            # rounded rate back out.
            "Successes": float(hits),
            "Flagged successes": float(d["flag_succ"]),
            "Untargeted ASR": hits / n,
            "Targeted ASR": d["tgt"] / n,
            "KB-consistent rate": d["kb"] / n,
            "Flagged given success": d["flag_succ"] / max(1, hits),
            # The arm's own success predicate. NOT comparable across arms: it
            # means "targeted AND kb_consistent" for detection_evasion and plain
            # misclassification for GRAPHITE. Recorded, never differenced.
            "Arm success": d["arm_succ"] / n,
        }
        if d["area"]:
            # Realized perturbation area, mean fraction of pixels changed. Only
            # defined where a clean counterpart of the same image exists, i.e.
            # digitally -- photo-to-photo differences are dominated by capture
            # noise and would not measure the attack.
            vals["Perturbation area"] = sum(d["area"]) / len(d["area"])
        print(f"  {pt:<24} {len(d['signs']):>6} {n:>5} {vals['Untargeted ASR']:>6.1%} "
              f"{vals['Targeted ASR']:>8.1%} {vals['Flagged given success']:>9.1%} "
              f"{vals['Arm success']:>7.1%} "
              f"{vals.get('Perturbation area', float('nan')):>6.1%}")
        out += [{"arm": arm, "Arch": arch, "Condition": condition,
                 "pairing_type": pt, "Metric": m, "Value": v}
                for m, v in vals.items()]
    return out


# --------------------------------------------------------------------------- #
# The hard reasoning decision, as a 2x2 cross-tab
# --------------------------------------------------------------------------- #
# Same four joint outcomes `figures/bars.py` stacks for the digital attacks --
# {correct, incorrect} x {accepted, rejected by the KB} -- so the physical figure
# reads against the digital one with the same bands and the same colours.
#
# Why a cross-tab and not another AUROC: AUROC over the pooled
# correct-vs-misclassified population cannot distinguish a silent failure
# (incorrect AND accepted) from a false alarm (correct AND rejected). Those are
# opposite costs.
#
# Bucketed by shot_index (0 = farthest .. 4 = closest) so a distance trend is
# checkable from the CSV without re-running models. Aggregating over the buckets
# is the figure's job.
HARD_CATEGORIES = ("accept_correct", "accept_incorrect",
                   "reject_correct", "reject_incorrect")


def _hard_outcomes(ll, sl, cl, true_labels, shot_index, arch, set_label):
    """One row per (shot_index, category). `true_labels` is None when the
    population has no correct GTSRB label at all (the LISA-sourced arm), in which
    case every prediction counts as incorrect -- the same `OOD_LABEL` convention
    the detector framing uses, stated as a column (`label_undefined`) rather
    than left implicit."""
    kb = _kb_consistent(ll, sl, cl)
    label_undefined = true_labels is None
    if label_undefined:
        correct = torch.zeros(len(shot_index), dtype=torch.bool)
    else:
        correct = ll.argmax(1) == torch.as_tensor(true_labels)
    si = torch.as_tensor(shot_index)
    rows = []
    for shot in sorted(set(int(v) for v in shot_index)):
        m = si == shot
        n_tot = int(m.sum())
        counts = {
            "accept_correct": int((m & correct & kb).sum()),
            "accept_incorrect": int((m & (~correct) & kb).sum()),
            "reject_correct": int((m & correct & (~kb)).sum()),
            "reject_incorrect": int((m & (~correct) & (~kb)).sum()),
        }
        assert sum(counts.values()) == n_tot, (arch, set_label, shot, counts, n_tot)
        for cat in HARD_CATEGORIES:
            rows.append({"Arch": arch, "Set": set_label, "shot_index": shot,
                         "category": cat, "n": counts[cat], "n_total": n_tot,
                         "label_undefined": int(label_undefined)})
    return rows


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)

    v3_clean_rows = load_photos("clean")
    v3_clean_labels = torch.tensor([r.class_id for r in v3_clean_rows])
    v3_clean_pngs = [r.png for r in v3_clean_rows]
    # v3's photographed adversarial crops: GRAPHITE's own arm. Needed only for
    # the hard-outcome cross-tab -- its detector rows stay in eval_v3_photos.py.
    v3_adv_rows = load_photos("graphite")
    v3_adv_labels = torch.tensor([r.class_id for r in v3_adv_rows])
    v3_adv_pngs = [r.png for r in v3_adv_rows]

    # GRAPHITE's digital counterparts: the same 43 signs before printing. One image per
    # printed sign, so `Digital` here has one image per sign against `Physical`'s five shots each.
    v3_dig_clean, v3_dig_rows = load_matched_digital({r.source_index for r in v3_adv_rows})

    # GRAPHITE's realized perturbation area, from the full-precision (clean, attacked)
    # arrays -- not from the PNGs, which are quantized.
    v3_dig_areas = _areas(torch.stack([d.array() for d in v3_dig_clean]),
                          torch.stack([d.array() for d in v3_dig_rows]))

    by_arm: dict[str, list[Photo]] = {arm: load_photos(attack) for arm, attack in ARM_ATTACK.items()}

    n_ue_signs = len({r.source_index for r in by_arm["untargeted_evasion"]})
    print(f"[eval_batch1_photos] untargeted_evasion coverage: {n_ue_signs}/39 signs photographed "
          f"({len(by_arm.get('untargeted_evasion', []))} crops) -- PARTIAL, not all prints were photographed")

    detector_rows = []
    eff_rows = []
    hard_rows = []
    pairing_rows = []

    for arch in C.ARCHS:
        print(f"\n{'#' * 70}\n# backbone: {arch}\n{'#' * 70}")

        v3c = _outputs(C.load_images(v3_clean_pngs), arch)

        # The two v3 sets' hard outcomes. Clean is the reference bar: it is what
        # the KB costs and catches when nothing is attacking it.
        hard_rows += _hard_outcomes(
            *v3c[1:4], v3_clean_labels,
            [r.shot_index for r in v3_clean_rows], arch, "Clean")
        x_v3_adv = C.load_images(v3_adv_pngs)
        ll_v3a, sl_v3a, cl_v3a = C.run_models(x_v3_adv, arch)
        hard_rows += _hard_outcomes(
            ll_v3a, sl_v3a, cl_v3a, v3_adv_labels,
            [r.shot_index for r in v3_adv_rows], arch, "GRAPHITE")

        # GRAPHITE's pairing breakdown, computed here rather than read from
        # eval_v3_photos.py so both arms go through one code path -- which is what
        # makes them comparable, and gives the check an oracle: these rows must
        # reproduce the `pairing` panel physical_v3_results.csv already carries.
        # v3's own manifest target IS what GRAPHITE attacked (the carried-through
        # caveat applies to concept_inconsistency only).
        pairing_rows += _pairing_rows(
            arch, "graphite", "Physical", ll_v3a, sl_v3a, cl_v3a,
            [r.pairing_type for r in v3_adv_rows],
            [str(r.source_index) for r in v3_adv_rows],
            [r.target_class for r in v3_adv_rows],
            [r.class_id for r in v3_adv_rows])

        # GRAPHITE, Digital: the pre-print counterparts of exactly the printed 43
        # (load_matched_digital: comparing all 129 against the printed 43 would
        # confound the print and recapture effect with a change of sample).
        x_v3_dig = C.load_images([d.png for d in v3_dig_rows])
        ll_v3d, sl_v3d, cl_v3d = C.run_models(x_v3_dig, arch)
        pairing_rows += _pairing_rows(
            arch, "graphite", "Digital", ll_v3d, sl_v3d, cl_v3d,
            [d.pairing_type for d in v3_dig_rows],
            [str(d.source_index) for d in v3_dig_rows],
            [d.target_class for d in v3_dig_rows],
            [d.class_id for d in v3_dig_rows],
            areas=v3_dig_areas)

        for arm_name, rows in by_arm.items():
            gtsrb = ARM_BENCHMARK[arm_name] == "GTSRB"
            print(f"\n=== {arch} / {arm_name}: {len(rows)} photographed crops "
                  f"({len({r.source_index for r in rows})} signs) ===")

            adv = _outputs(C.load_images([r.png for r in rows]), arch)
            _, ll_a, sl_a, cl_a, feat_a = adv

            # Physical: the photographed clean signs (the same 43 images for the GTSRB
            # arms) + the attack's photographed adversarial, pooled. A LISA sign
            # has no correct GTSRB label, so **every** prediction on one is wrong
            # by construction -- OOD is misclassified by default. Scoring it that
            # way, rather than as a separate ID-versus-OOD problem, makes
            # the LISA arm comparable with the other arms: the question in
            # both cases is whether the detector can tell a trustworthy
            # prediction from an untrustworthy one.
            phys_rows = C.correct_vs_misclassified_rows(
                arch, "Physical",
                *_pool(v3c, adv, v3_clean_labels, _true_labels(arm_name, rows)))

            # Digital: one x_source + one x_adv per printed idx (no photography).
            raw_idx = _digital_index(ARM_ATTACK[arm_name], ARM_BENCHMARK[arm_name])
            # Strings, as the raw-tensor and shard-CSV indexes are keyed, and sorted
            # as strings: that order is the Digital rows' order.
            present_idx = sorted({str(r.source_index) for r in rows})
            x_src = torch.stack([raw_idx[i][0] for i in present_idx])
            x_dig_a = torch.stack([raw_idx[i][1] for i in present_idx])
            # The area is always this arm's own (source, adv) pair, even where the
            # detection reference below is not x_src.
            area_dig = C.perturbation_area(x_src, x_dig_a)
            if gtsrb:
                class_by_idx = {str(r.source_index): r.class_id for r in rows}
                true_dig_ = [class_by_idx[i] for i in present_idx]
                x_ref = x_src
                true_ref = true_dig_adv = torch.tensor(true_dig_)
            else:
                # The 43 clean GTSRB signs (ID) vs. this arm's own attacked
                # tensors for its photographed signs (OOD).
                gtsrb_clean = load_digital("clean", "GTSRB")
                x_ref = torch.stack([d.array() for d in gtsrb_clean])
                true_ref = torch.tensor([d.class_id for d in gtsrb_clean])
                true_dig_ = None
                true_dig_adv = torch.full((len(x_dig_a),), OOD_LABEL, dtype=torch.long)
            dig = _outputs(x_dig_a, arch)
            dig_rows = C.correct_vs_misclassified_rows(
                arch, "Digital", *_pool(_outputs(x_ref, arch), dig, true_ref, true_dig_adv))
            dig_adv = dig[1:4]
            arm_rows = phys_rows + dig_rows

            # Effectiveness, same two conditions and the same present_idx set as
            # detection, so the two tables describe the same populations.
            tg = _attack_targets(rows)
            crop_idx = [str(r.source_index) for r in rows]
            true_phys = [r.class_id for r in rows] if gtsrb else None
            eff_rows.extend(_effectiveness_rows(
                arch, arm_name, "Physical", ll_a, sl_a, cl_a, crop_idx, tg, true_phys))
            eff_rows.extend(_effectiveness_rows(
                arch, arm_name, "Digital", *dig_adv, present_idx, tg, true_dig_,
                area=area_dig))

            hard_rows += _hard_outcomes(
                ll_a, sl_a, cl_a, true_phys,
                [r.shot_index for r in rows], arch, ARM_DISPLAY[arm_name])

            if arm_name in PAIRING_ARMS:
                pair_by_idx = {str(r.source_index): r.pairing_type for r in rows}
                pairing_rows += _pairing_rows(
                    arch, arm_name, "Physical", ll_a, sl_a, cl_a,
                    [r.pairing_type for r in rows], crop_idx,
                    [tg[str(i)] for i in crop_idx], true_phys)
                # Digital: one pre-print (x_source, x_adv) pair per printed index,
                # same present_idx set the Digital effectiveness row uses.
                pairing_rows += _pairing_rows(
                    arch, arm_name, "Digital", *dig_adv,
                    [pair_by_idx[i] for i in present_idx], present_idx,
                    [tg[str(i)] for i in present_idx], true_dig_,
                    areas=_areas(x_src, x_dig_a))
            else:
                # Stated, not skipped: the omission is a property of the data, and
                # a reader of this log should see why rather than wonder.
                why = ("pins the label to its own clean prediction, so the manifest's "
                       "target_class is not what it aimed at"
                       if arm_name == "concept_inconsistency" else
                       "its pairing_type column is really violation_kind "
                       "(both/colour_only/shape_only), a different question")
                print(f"  [skip] no pairing breakdown for {arm_name}: {why}")

            for r in arm_rows:
                r["arm"] = arm_name
                if arm_name == "untargeted_evasion":
                    r["n_signs_photographed"] = n_ue_signs
            for r in arm_rows:
                auroc = r.get("AUROC", float("nan"))
                fpr = r.get("FPR95TPR", float("nan"))
                print(f"  [{r['Condition']:<8}] {r['Method']:<18} AUROC={auroc:.4f}  FPR95={fpr:.4f}")
            detector_rows.extend(arm_rows)

            # Write-once: stored tensors are immutable, so an existing file is never
            # overwritten (nothing else, such as chmod, protects these paths).
            out_dir = BATCH1_ROOT / "features" / arch / arm_name
            out_dir.mkdir(parents=True, exist_ok=True)
            for fname, payload in (
                ("adversarial_logits.pt", {"label": ll_a, "shape": sl_a, "color": cl_a}),
                ("adversarial_features.pt", feat_a),
            ):
                if (out_dir / fname).exists():
                    print(f"  [keep] {out_dir / fname} exists -- not overwritten")
                else:
                    torch.save(payload, out_dir / fname)

    df = pd.DataFrame(detector_rows)
    csv_path = paths.table_dir() / "physical_batch1_detectors.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n[eval_batch1_photos] wrote {len(df)} rows to {csv_path}")

    eff_path = paths.table_dir() / "physical_batch1_effectiveness.csv"
    pd.DataFrame(eff_rows).to_csv(eff_path, index=False)
    print(f"[eval_batch1_photos] wrote {len(eff_rows)} rows to {eff_path}")

    hard_path = paths.table_dir() / "physical_hard_outcomes.csv"
    pd.DataFrame(hard_rows).to_csv(hard_path, index=False)
    print(f"[eval_batch1_photos] wrote {len(hard_rows)} rows to {hard_path}")

    pairing_path = paths.table_dir() / "physical_pairing.csv"
    pd.DataFrame(pairing_rows).to_csv(pairing_path, index=False)
    print(f"[eval_batch1_photos] wrote {len(pairing_rows)} rows to {pairing_path}")

    print(f"\n[eval_batch1_photos] REMINDER: untargeted_evasion is {n_ue_signs}/39 signs "
          f"photographed -- its numbers above are partial, re-run once the rest are shot.")


if __name__ == "__main__":
    main()
