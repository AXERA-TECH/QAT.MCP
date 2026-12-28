import pytest

from qat_mcp.adapters.dataset_coverage import CoverageError, split_evidence, verify_coverage


@pytest.fixture
def splits():
    return split_evidence(
        {
            "train": ["train:1", "train:2"],
            "validation": ["val:1", "val:2"],
            "validation_protocol": "full-v1",
        }
    )


@pytest.mark.parametrize("ids", [["val:1"], ["val:1", "val:1"], ["val:1", "train:2"]])
def test_validation_coverage_rejects_missing_duplicate_and_wrong_split(splits, ids):
    with pytest.raises(CoverageError):
        verify_coverage(
            "validation",
            {"sample_ids": ids},
            {"protocol": "full-v1", "metrics": {"samples": 2}},
            splits,
        )


def test_validation_coverage_matches_sample_set_independent_of_order(splits):
    coverage = {"sample_ids": ["val:2", "val:1"]}
    verify_coverage(
        "validation", coverage, {"protocol": "full-v1", "metrics": {"samples": 2}}, splits
    )
    with pytest.raises(CoverageError, match="protocol"):
        verify_coverage(
            "validation", coverage, {"protocol": "different", "metrics": {"samples": 2}}, splits
        )


def test_training_coverage_requires_every_epoch_and_candidate(splits):
    result = {
        "protocol": "full-v1",
        "epochs": 2,
        "best_selection": {"candidates": [{"checkpoint": "a.pt"}, {"checkpoint": "b.pt"}]},
    }
    coverage = {
        "training": [{"epoch": n, "sample_ids": ["train:1", "train:2"]} for n in (1, 2)],
        "selection": [
            {"checkpoint": key, "sample_ids": ["val:1", "val:2"]} for key in ("a.pt", "b.pt")
        ],
    }
    verify_coverage("training", coverage, result, splits)
    with pytest.raises(CoverageError, match="consecutive epochs"):
        verify_coverage(
            "training", coverage | {"training": coverage["training"][:1]}, result, splits
        )
    with pytest.raises(CoverageError, match="checkpoint candidates"):
        verify_coverage(
            "training", coverage | {"selection": coverage["selection"][:1]}, result, splits
        )


def test_dataset_manifest_rejects_overlapping_splits():
    with pytest.raises(CoverageError, match="overlap"):
        split_evidence({"train": ["a"], "validation": ["a"], "validation_protocol": "full-v1"})
