"""Phase 1 — dataset preparation (fully automatic).

Merges all 5 Roboflow class ids into class 0 = football, rewrites every
txt annotation in-place, generates the single-class data.yaml and
validates the result.

Usage:
    python prepare_dataset.py
"""
import json

from utils import get_logger, load_config
from utils.dataset_tools import (generate_data_yaml,
                                 merge_labels_to_single_class,
                                 validate_dataset)

log = get_logger("prepare")


def main():
    cfg = load_config()
    root = cfg["dataset"]["root"]

    log.info("Merging all classes -> 0 (%s)", cfg["dataset"]["class_name"])
    stats = merge_labels_to_single_class(root)
    log.info("Merge stats: %s", json.dumps(stats))

    generate_data_yaml(root, cfg["dataset"]["data_yaml"],
                       cfg["dataset"]["class_name"])

    if validate_dataset(root):
        log.info("Dataset validation PASSED ✔")
    else:
        log.warning("Dataset validation reported issues — review log above.")


if __name__ == "__main__":
    main()
