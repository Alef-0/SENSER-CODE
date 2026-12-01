# `label_review` Summary

Inference-only review of all 4,405 SCUT-HEAD images. `11n-head.pt` proposes unlabelled heads, and `yolo11n.pt`, `yolo26n.pt` and `yolo26x.pt` look for matching people. Nothing was retrained, and the dataset was not changed.

## What the Visual Audit Found

**The automatic candidates are not reliable enough to use as labels or ignore regions.** Claude checked 64 random crops per tier by eye. This was one reviewer, not independent human ground truth.

| Tier | Candidates | Clearly heads (95% CI) | Unsure | Clearly not heads |
| :--- | ---: | ---: | ---: | ---: |
| `likely` | 921 | 28 of 64: 44% (32–56%) | 17 | 19 |
| `possible` | 5,047 | 4 of 64: 6% (2–15%) | 12 | 48 |

Common mistakes were chairs, hands, ponytails, logos, clothing patterns, photos and people on screens. Of the 24 top-ranked images (12 train, 12 test), 6 were clearly missing labels, 6 were unclear and 12 were not missing labels. `flag_incomplete` is therefore only a list of images to check.

Looking at the fixed model's biggest overcounts worked better: **all 7 of the largest are clearly missing labels**. In all, 10 images are confirmed (8 train, 2 test). The models also miss many unlabelled heads, so the total number of missing labels is unknown. `labels_without_model_support` mostly shows the limits of these models and is not a count of wrong labels.

The annotation files contain no out-of-bounds or duplicate boxes. They have 6 zero-size boxes, which the loaders skip, and 62 files with incorrect image sizes.

## Files

- `review_labels.py`: Runs the models, matches people to heads one-to-one, ranks candidates and draws review images (`detect_all`, `assign_people`, `review_scene`).
- `manual_audit.csv`: Visual verdict for each of the 128 sampled candidates.
- `image_audit.csv`: Visual verdicts for whole images. `heldout_eval.py` uses only the `incomplete` ones, for its second test score.
- `label_candidates.csv`, `image_summary.csv`, `summary.json`: Unchecked automatic output.
- `audit_likely.csv`, `audit_possible.csv`: The random samples used for the audit.
- `cache/`, `images/`: Saved detections and review images (ignored by git).
