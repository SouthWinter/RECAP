import json
from pathlib import Path
from tempfile import TemporaryDirectory

from recap.aggregate import aggregate_scores
from recap.caption_parse import parse_spatial_caption
from recap.dataset_audit import audit_target_overlap, canonical_image_key
from recap.gsrbench import prepare_gsrbench
from recap.images import encode_image_data_url, probe_to_visual
import recap.whatsup as whatsup_module
from PIL import Image
from recap.probes import build_probes
from recap.prompt_robustness import (
    image_answer_conditioned_risk,
    spearman_correlation,
    summarize_prompt_robustness,
)
from recap.recap_ablation import recap_ablation_fields
from recap.recap_analysis import attach_sampling_units
from recap.relations import build_relation_question


def test_build_probes_adds_bbox_views_for_left_right_sample():
    sample = {
        "id": "one",
        "image": "dummy.png",
        "subject": "A",
        "object": "B",
        "relation": "left_of",
        "answer": "yes",
        "subject_bbox": [0.0, 0.0, 0.4, 1.0],
        "object_bbox": [0.6, 0.0, 1.0, 1.0],
        "bbox_source": "oracle",
    }
    probes = build_probes(sample)
    assert len(probes) == 10
    assert {probe["probe"] for probe in probes} == {
        "orig",
        "flip_mapped",
        "flip_unmapped",
        "contra",
        "text_only",
        "inverse_role",
        "role_reversal",
        "subject_masked",
        "object_masked",
        "crop",
    }
    assert [probe for probe in probes if probe["probe"] == "flip_mapped"][0]["relation"] == "right_of"


def test_aggregate_scores_ranks_equivariance_violation_as_error_risk():
    rows = []

    def add(sample_id, correct, flip_yes_loss, flip_no_loss, text_yes_loss):
        target = "yes" if correct else "no"
        contra_target = "no" if target == "yes" else "yes"
        base = {
            "sample_id": sample_id,
            "relation": "left_of",
            "base_relation": "left_of",
            "target_answer": target,
            "has_bbox": True,
            "base_has_bbox": True,
            "bbox_source": "oracle",
            "probe_count": 8,
        }
        rows.extend(
            [
                {**base, "probe": "orig", "rice_view": "original", "question": "", "yes_loss": 0.1, "no_loss": 4.0 if correct else 4.0},
                {**base, "probe": "flip_mapped", "rice_view": "flip_mapped", "question": "", "yes_loss": flip_yes_loss, "no_loss": flip_no_loss},
                {**base, "probe": "flip_unmapped", "rice_view": "flip_unmapped", "question": "", "yes_loss": flip_no_loss, "no_loss": flip_yes_loss},
                {**base, "probe": "contra", "rice_view": "original", "question": "", "target_answer": contra_target, "yes_loss": 4.0 if correct else 0.2, "no_loss": 0.1},
                {**base, "probe": "text_only", "rice_view": "text_only", "question": "", "yes_loss": text_yes_loss, "no_loss": 3.0},
                {**base, "probe": "subject_masked", "rice_view": "subject_masked", "question": "", "yes_loss": text_yes_loss, "no_loss": 3.0},
                {**base, "probe": "object_masked", "rice_view": "object_masked", "question": "", "yes_loss": text_yes_loss, "no_loss": 3.0},
                {**base, "probe": "crop", "rice_view": "crop", "question": "", "yes_loss": 0.1, "no_loss": 4.0},
            ]
        )

    add("ok", True, flip_yes_loss=0.2, flip_no_loss=3.8, text_yes_loss=4.0)
    add("bad", False, flip_yes_loss=4.0, flip_no_loss=0.2, text_yes_loss=0.2)

    result = aggregate_scores(rows)
    samples = {sample["sample_id"]: sample for sample in result["samples"]}
    assert samples["bad"]["v_eq"] > samples["ok"]["v_eq"]
    assert samples["bad"]["rice_risk"] > samples["ok"]["rice_risk"]
    assert result["metrics"]["rice_error_auroc"] == 1.0


def test_bcea_flip_risk_audits_the_relation_asserted_by_frozen_answer():
    rows = []

    def add(sample_id: str, target: str, orig: float, contra: float, flip_mapped: float, flip_unmapped: float):
        targets = {
            "orig": target,
            "contra": "no" if target == "yes" else "yes",
            "flip_mapped": target,
            "flip_unmapped": "no" if target == "yes" else "yes",
        }
        for probe, margin in {
            "orig": orig,
            "contra": contra,
            "flip_mapped": flip_mapped,
            "flip_unmapped": flip_unmapped,
        }.items():
            rows.append(
                {
                    "sample_id": sample_id,
                    "probe": probe,
                    "rice_view": "original" if probe in {"orig", "contra"} else probe,
                    "relation": "left_of",
                    "base_relation": "left_of",
                    "target_answer": targets[probe],
                    "probe_count": 4,
                    "yes_loss": max(0.0, -margin),
                    "no_loss": max(0.0, margin),
                }
            )

    add("supported-yes", "yes", orig=3.0, contra=-2.0, flip_mapped=2.5, flip_unmapped=-1.0)
    add("unsupported-yes", "no", orig=2.0, contra=-1.0, flip_mapped=1.5, flip_unmapped=3.0)
    add("supported-no", "yes", orig=-2.0, contra=3.0, flip_mapped=-1.0, flip_unmapped=2.0)
    add("unsupported-no", "yes", orig=-2.0, contra=2.0, flip_mapped=3.0, flip_unmapped=1.5)

    samples = {sample["sample_id"]: sample for sample in aggregate_scores(rows)["samples"]}
    assert samples["supported-yes"]["bcea_flip_margin"] == 4.0
    assert samples["unsupported-yes"]["bcea_flip_margin"] == -1.0
    assert samples["supported-no"]["bcea_flip_margin"] == 4.0
    assert samples["unsupported-no"]["bcea_flip_margin"] == -1.0


def test_source_question_template_preserves_original_question():
    sample = {
        "source_question": "From the camera view, where is the mug relative to the plate?",
        "source_options": ["left of", "right of", "in front of", "behind"],
    }
    left_question = build_relation_question(sample, "left_of")
    right_question = build_relation_question(sample, "right_of")
    assert "where is the mug relative to the plate" in left_question
    assert 'Is the correct answer "left of"?' in left_question
    assert 'Is the correct answer "right of"?' in right_question


def test_prepare_gsrbench_uses_only_external_two_object_splits():
    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        (root / "coco_qa_two_obj.json").write_text(
            json.dumps([["1", "a cup is left of a plate", "a cup is right of a plate"]]),
            encoding="utf-8",
        )
        (root / "vg_qa_two_obj.json").write_text(
            json.dumps([["2", "a cat is above a laptop", "a cat is below a laptop"]]),
            encoding="utf-8",
        )

        samples = prepare_gsrbench(
            dataset="external_two_object",
            root_dir=str(root),
            metadata_only=True,
            relation_families={"left_right", "vertical"},
        )

    assert len(samples) == 4
    assert {sample["source_split_name"] for sample in samples} == {
        "COCO-Spatial-Two",
        "GQA-Spatial-Two",
    }
    assert all(sample["dataset"] == "GSR-Bench" for sample in samples)
    assert all(sample["evaluation_scope"] == "external_two_object" for sample in samples)
    assert all(sample["uses_grounding_annotations"] is False for sample in samples)
    assert all(sample["overlaps_main_whatsup_controlled"] is False for sample in samples)


def test_gsrbench_gqa_depth_wording_is_normalized():
    front = parse_spatial_caption("A dog to the front of a chair")
    behind = parse_spatial_caption("A dog to the behind of a chair")
    top = parse_spatial_caption("A dog to the top of a chair")
    bottom = parse_spatial_caption("A dog to the bottom of a chair")
    assert front is not None and front.relation == "in_front_of"
    assert behind is not None and behind.relation == "behind"
    assert top is not None and top.relation == "above"
    assert bottom is not None and bottom.relation == "below"


def test_gsrbench_reuses_existing_coco_without_downloading_archive():
    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        coco_val = root / "coco" / "val2017"
        coco_val.mkdir(parents=True)
        (coco_val / "000000000001.jpg").write_bytes(b"placeholder")
        downloads: list[str] = []

        def fake_gdown(file_id: str, output: Path) -> None:
            downloads.append(output.name)
            output.write_text(
                json.dumps([["1", "a cup is left of a plate", "a cup is right of a plate"]]),
                encoding="utf-8",
            )

        original_gdown = whatsup_module._gdown
        whatsup_module._gdown = fake_gdown
        try:
            samples = prepare_gsrbench(
                dataset="coco_spatial_two",
                root_dir=str(root / "metadata"),
                coco_root=str(root / "coco"),
                download=True,
                relation_families={"left_right"},
            )
        finally:
            whatsup_module._gdown = original_gdown

    assert len(samples) == 2
    assert downloads == ["coco_qa_two_obj.json"]
    assert all("val2017" in sample["image"] for sample in samples)


def test_qwen_image_data_url_encoding():
    encoded = encode_image_data_url(Image.new("RGB", (2, 2), color="red"))
    assert encoded.startswith("data:image/jpeg;base64,")
    assert len(encoded) > len("data:image/jpeg;base64,")


def test_prompt_self_consistency_uses_five_image_prompts():
    sample = {
        "id": "sc-one",
        "image": "dummy.png",
        "subject": "cup",
        "object": "plate",
        "relation": "left_of",
        "answer": "yes",
    }
    probes = build_probes(sample, probe_mode="prompt_sc")
    assert len(probes) == 5
    assert {probe["probe"] for probe in probes} == {
        "orig",
        "prompt_sc_1",
        "prompt_sc_2",
        "prompt_sc_3",
        "prompt_sc_4",
    }
    assert all(probe["rice_view"] == "original" for probe in probes)
    assert len({probe["question"] for probe in probes}) == 5


def test_direct_probe_mode_keeps_only_frozen_answer_query():
    sample = {
        "id": "direct-one",
        "image": "dummy.png",
        "subject": "cup",
        "object": "plate",
        "relation": "near",
        "answer": "yes",
    }
    probes = build_probes(sample, require_left_right=False, probe_mode="direct")
    assert len(probes) == 1
    assert probes[0]["probe"] == "orig"


def test_recap_vcd_builds_perturbed_claim_and_anti_probes():
    sample = {
        "id": "vcd-one",
        "image": "dummy.png",
        "subject": "cup",
        "object": "plate",
        "relation": "left_of",
        "answer": "yes",
    }
    probes = build_probes(sample, probe_mode="recap_vcd")
    vcd_probes = [probe for probe in probes if probe.get("recap_candidate_kind") == "vcd"]
    assert {probe["recap_candidate_role"] for probe in vcd_probes} == {"claim", "anti"}
    assert all(probe["rice_view"] == "vcd_perturbed" for probe in vcd_probes)
    assert all(probe["vcd_perturbation"] == "blur_downsample_gray" for probe in vcd_probes)


def test_vcd_perturbed_view_changes_visual_but_preserves_size():
    probe = {
        "sample_id": "visual-one",
        "probe": "vcd",
        "rice_view": "vcd_perturbed",
        "image": Image.new("RGB", (32, 32), color="red"),
    }
    visual = probe_to_visual(probe, strict=True)[0]
    assert visual.size == (32, 32)
    assert visual.getpixel((0, 0)) != (255, 0, 0)


def test_vcd_visual_contrast_risk_tracks_claim_vs_anti_perturbation():
    def row(sample_id: str, probe: str, margin: float, target: str, **extra):
        return {
            "sample_id": sample_id,
            "probe": probe,
            "rice_view": extra.pop("rice_view", "original"),
            "relation": extra.get("recap_candidate_relation", "left_of"),
            "base_relation": "left_of",
            "target_answer": target,
            "probe_count": 6,
            "yes_loss": max(0.0, -margin),
            "no_loss": max(0.0, margin),
            **extra,
        }

    def add_candidate(rows, sample_id: str, role: str, kind: str, relation: str, margin: float):
        rows.append(
            row(
                sample_id,
                f"recap_{kind}__{role}__{relation}",
                margin,
                "yes",
                rice_view="vcd_perturbed" if kind == "vcd" else "original",
                recap_candidate_relation=relation,
                recap_candidate_kind=kind,
                recap_candidate_role=role,
                recap_canonical_relation="left_of",
                recap_support_beta=0.0,
            )
        )

    rows = []
    rows.append(row("ok", "orig", 4.0, "yes"))
    add_candidate(rows, "ok", "claim", "img", "left_of", 4.0)
    add_candidate(rows, "ok", "claim", "vcd", "left_of", 0.5)
    add_candidate(rows, "ok", "anti", "img", "right_of", -2.0)
    add_candidate(rows, "ok", "anti", "vcd", "right_of", -1.5)

    rows.append(row("bad", "orig", 4.0, "no"))
    add_candidate(rows, "bad", "claim", "img", "left_of", 2.0)
    add_candidate(rows, "bad", "claim", "vcd", "left_of", 2.5)
    add_candidate(rows, "bad", "anti", "img", "right_of", 2.5)
    add_candidate(rows, "bad", "anti", "vcd", "right_of", -1.0)

    result = aggregate_scores(rows)
    samples = {sample["sample_id"]: sample for sample in result["samples"]}
    assert samples["bad"]["vcd_visual_contrast_risk"] > samples["ok"]["vcd_visual_contrast_risk"]
    assert result["metrics"]["vcd_visual_contrast_error_auroc"] == 1.0


def test_prompt_self_consistency_risk_uses_weakest_paraphrase():
    rows = []
    for sample_id, margins in {
        "stable": (3.0, 2.5, 2.0, 1.5, 2.5),
        "unstable": (3.0, 2.5, -1.0, 2.0, 2.5),
    }.items():
        for probe, margin in zip(("orig", "prompt_sc_1", "prompt_sc_2", "prompt_sc_3", "prompt_sc_4"), margins):
            rows.append(
                {
                    "sample_id": sample_id,
                    "probe": probe,
                    "rice_view": "original",
                    "relation": "left_of",
                    "base_relation": "left_of",
                    "target_answer": "yes",
                    "probe_count": 5,
                    "yes_loss": 0.0,
                    "no_loss": margin,
                }
            )
    result = aggregate_scores(rows)
    samples = {sample["sample_id"]: sample for sample in result["samples"]}
    assert samples["unstable"]["prompt_sc_risk"] > samples["stable"]["prompt_sc_risk"]
    assert samples["unstable"]["prompt_sc_disagreement_risk"] == 1.0 / 4.0
    assert result["metrics"]["avg_inference_calls"] == 10.0


def test_fixed_question_templates_change_wording_not_probe_semantics():
    sample = {
        "id": "template-one",
        "image": "dummy.png",
        "subject": "cup",
        "object": "plate",
        "relation": "on",
        "answer": "yes",
    }
    canonical = build_probes(sample, probe_mode="recap", question_template="canonical")
    visible = build_probes(sample, probe_mode="recap", question_template="visible_only")
    assert len(canonical) == len(visible)
    assert [(row["probe"], row["relation"], row["rice_view"]) for row in canonical] == [
        (row["probe"], row["relation"], row["rice_view"]) for row in visible
    ]
    assert all(row["question_template"] == "visible_only" for row in visible)
    assert all(row["question"] != base["question"] for row, base in zip(visible, canonical))


def test_answer_conditioned_no_uses_optional_contradictory_witnesses():
    def fields(anti_img: float, predicted_answer: str) -> dict[str, float]:
        probes = {
            "recap_img__claim": {
                "recap_candidate_relation": "on",
                "recap_candidate_kind": "img",
                "recap_candidate_role": "claim",
                "margin": -2.0,
            },
            "recap_text__claim": {
                "recap_candidate_relation": "on",
                "recap_candidate_kind": "text",
                "recap_candidate_role": "claim",
                "margin": 0.0,
            },
            "recap_img__anti": {
                "recap_candidate_relation": "below",
                "recap_candidate_kind": "img",
                "recap_candidate_role": "anti",
                "margin": anti_img,
            },
            "recap_text__anti": {
                "recap_candidate_relation": "below",
                "recap_candidate_kind": "text",
                "recap_candidate_role": "anti",
                "margin": 0.0,
            },
        }
        return recap_ablation_fields(probes, predicted_answer=predicted_answer)

    no_weak_anti = fields(-1.0, "no")
    no_strong_anti = fields(10.0, "no")
    assert no_weak_anti["recap_answer_conditioned_ablation_risk"] == -2.0
    assert no_strong_anti["recap_answer_conditioned_ablation_risk"] == -10.0
    assert no_weak_anti["recap_no_claim_only_ablation_risk"] == -2.0
    assert no_strong_anti["recap_no_claim_only_ablation_risk"] == -2.0
    assert no_weak_anti["recap_pair_delta_ablation_margin"] != no_strong_anti["recap_pair_delta_ablation_margin"]

    yes_fields = fields(1.0, "yes")
    assert yes_fields["recap_answer_conditioned_ablation_risk"] == -yes_fields["recap_evidence_ablation_margin"]


def test_image_only_answer_conditioned_risk_uses_raw_visual_witnesses():
    def candidate(role: str, relation: str, img: float, text: float, beta: float = 0.0):
        return {
            "margin": img,
            "recap_candidate_relation": relation,
            "recap_candidate_kind": "img",
            "recap_candidate_role": role,
            "recap_canonical_relation": "on",
            "recap_support_beta": beta,
        }

    probes = {
        "recap_img__claim__on": candidate("claim", "on", 3.0, 0.0),
        "recap_text__claim__on": {
            **candidate("claim", "on", 1.0, 0.0),
            "margin": 1.0,
            "recap_candidate_kind": "text",
        },
        "recap_img__anti__below": candidate("anti", "below", 1.0, 0.0),
        "recap_text__anti__below": {
            **candidate("anti", "below", 0.5, 0.0),
            "margin": 0.5,
            "recap_candidate_kind": "text",
        },
        "recap_img__support__above": candidate("support", "above", -2.0, 0.0, beta=0.5),
        "recap_text__support__above": {
            **candidate("support", "above", -1.0, 0.0, beta=0.5),
            "margin": -1.0,
            "recap_candidate_kind": "text",
        },
    }

    yes_fields = recap_ablation_fields(probes, predicted_answer="yes")
    no_fields = recap_ablation_fields(probes, predicted_answer="no")

    # Image-only YES margin: 3 - 1 - 0.5 * 2 = 1.
    assert yes_fields["recap_answer_conditioned_img_ablation_risk"] == -1.0
    # Image-only NO witnesses: max(-3, 1, 0.5 * 2) = 1.
    assert no_fields["recap_answer_conditioned_img_ablation_risk"] == -1.0


def test_spearman_correlation_uses_risk_rankings():
    assert abs(spearman_correlation([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]) - 1.0) < 1e-12
    assert abs(spearman_correlation([1.0, 2.0, 3.0], [30.0, 20.0, 10.0]) + 1.0) < 1e-12


def test_prompt_robustness_summary_reports_mean_std_and_rank_correlation():
    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        runs = {}
        for template, offset in (("canonical", 0.0), ("image", 0.1)):
            run_dir = root / template
            run_dir.mkdir()
            metrics = {
                "confidence_selective_accuracy_80cov": 0.8 + offset,
                "confidence_hallucination_fpr_80cov": 0.2 - offset,
                "confidence_error_auroc": 0.7 + offset,
                "confidence_hallucination_auroc": 0.6 + offset,
            }
            (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
            rows = [
                {"sample_id": "a", "confidence_risk": 0.1 + offset},
                {"sample_id": "b", "confidence_risk": 0.9 + offset},
            ]
            (run_dir / "sample_scores.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            runs[template] = run_dir

        report = summarize_prompt_robustness(runs, risks=["confidence"])

    summary = report["risks"]["confidence"]
    assert abs(summary["metrics"]["selective_accuracy_80cov"]["mean"] - 0.85) < 1e-12
    assert abs(summary["metrics"]["selective_accuracy_80cov"]["std"] - 0.05) < 1e-12
    assert abs(summary["ranking_spearman"]["mean_pairwise"] - 1.0) < 1e-12


def test_sampling_units_keep_controlled_relation_options_together():
    samples = [{"sample_id": "group-1-0"}, {"sample_id": "group-1-1"}, {"sample_id": "single"}]
    records = [
        {"sample_id": "group-1-0", "choice_group_id": "group-1", "image_id": "image-a"},
        {"sample_id": "group-1-1", "choice_group_id": "group-1", "image_id": "image-a"},
        {"sample_id": "single", "image_id": "image-b"},
    ]

    attach_sampling_units(samples, records)

    assert samples[0]["sampling_unit_id"] == "group-1"
    assert samples[1]["sampling_unit_id"] == "group-1"
    assert samples[2]["sampling_unit_id"] == "image-b"


def test_constraint_aware_builds_fixed_answer_only_probes():
    sample = {
        "id": "constraint-one",
        "image": "dummy.png",
        "subject": "cup",
        "object": "plate",
        "relation": "left_of",
        "answer": "yes",
    }
    probes = build_probes(sample, probe_mode="constraint_aware")
    assert {probe["probe"] for probe in probes} == {
        "orig",
        "constraint_bidirectional",
        "constraint_combined",
    }
    constrained = [probe for probe in probes if probe["probe"].startswith("constraint_")]
    assert {probe["constraint_variant"] for probe in constrained} == {"bidirectional", "combined"}
    assert all("output only yes or no" in probe["question"] for probe in constrained)
    assert all(probe["target_answer"] == "yes" for probe in constrained)


def test_constraint_aware_risk_tracks_answer_change():
    rows = []
    for sample_id, target, constrained_margin in (
        ("stable", "yes", 3.0),
        ("changed", "no", -2.0),
    ):
        rows.extend(
            [
                {
                    "sample_id": sample_id,
                    "probe": "orig",
                    "rice_view": "original",
                    "relation": "left_of",
                    "base_relation": "left_of",
                    "target_answer": target,
                    "probe_count": 2,
                    "yes_loss": 0.0,
                    "no_loss": 4.0,
                },
                {
                    "sample_id": sample_id,
                    "probe": "constraint_combined",
                    "rice_view": "original",
                    "relation": "left_of",
                    "base_relation": "left_of",
                    "target_answer": target,
                    "probe_count": 2,
                    "yes_loss": max(0.0, -constrained_margin),
                    "no_loss": max(0.0, constrained_margin),
                    "constraint_variant": "combined",
                },
            ]
        )
    result = aggregate_scores(rows)
    samples = {sample["sample_id"]: sample for sample in result["samples"]}
    assert samples["changed"]["constraint_combined_changed"] is True
    assert samples["stable"]["constraint_combined_changed"] is False
    assert samples["changed"]["constraint_combined_risk"] > samples["stable"]["constraint_combined_risk"]
    assert result["metrics"]["constraint_combined_error_auroc"] == 1.0


def test_cached_image_margins_recover_answer_conditioned_risk():
    sample = {
        "direct_pred": "no",
        "recap_canonical_relation": "on",
        "recap_candidate_margins": {
            "claim:on": {"role": "claim", "relation": "on", "img": 1.0},
            "anti:below": {"role": "anti", "relation": "below", "img": 0.25},
            "support:above": {"role": "support", "relation": "above", "img": -2.0},
        },
    }

    # max(missing claim=-1, anti=0.25, support penalty=1) gives margin 1.
    assert image_answer_conditioned_risk(sample) == -1.0


def test_dataset_overlap_normalizes_coco_ids_and_paths():
    primary = [
        {
            "source_dataset": "cambridgeltl/vsr_random",
            "image_id": "000000123456.jpg",
            "image_url": "http://images.cocodataset.org/train2017/000000123456.jpg",
        }
    ]
    target = [
        {
            "id": "shared",
            "source_dataset": "coco_spatial_two",
            "image_id": "123456",
        },
        {
            "id": "new",
            "source_dataset": "coco_spatial_two",
            "image_id": "654321",
        },
    ]

    assert canonical_image_key(primary[0]) == "coco:123456"
    audit = audit_target_overlap(primary, target)
    assert audit["overlap_unique_images"] == 1
    assert audit["excluded_target_sample_ids"] == ["shared"]
    assert [row["id"] for row in audit["kept_rows"]] == ["new"]
