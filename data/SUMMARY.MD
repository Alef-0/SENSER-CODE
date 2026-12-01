# `data` Summary

Raw head-detection and empty-scene datasets used to build tiled YOLO training/validation sets. Final training uses `yolo_320_rebal/` (classrooms, indoor scenes, CrowdHuman, and MIT Indoor 67 empty scenes; bus and COCO negative sets excluded).

## Folders

- `datasets/scut_head/`: SCUT-HEAD — Part A (2,000 classroom images) and Part B (2,405 everyday/lecture images) with Pascal VOC XML head annotations.
- `datasets/crowdhuman/`: Megvii CrowdHuman — 15,000 train and 4,370 val images with head boxes (`hbox`) and `mask` ignore annotations (capped to 6,000 train scenes in `yolo_320_rebal/`).
- `datasets/mit_indoor67/`: MIT Indoor 67 (15,620 images across 67 categories); target indoor scenes filtered by `yolo26x.pt` for empty negative scenes (`Images/person_free_yolo26x_c0.15.json`).
- `datasets/bus_heads/`: Legacy Roboflow bus head datasets (`bus_people_head_good`, `people_heads_inside_bus`), retained on disk for reference but excluded (`bus=0`) from the final rebalanced training set.
- `datasets/coco_val2017/`: Legacy COCO 2017 validation set negatives, retained on disk for reference but excluded (`neg_coco=0`) from the final rebalanced training set.
- `yolo_320_rebal/`: Final rebalanced `320x320` guided-ROI tiled dataset (`PartA x3`, `PartB x2`, `ch x1` capped at 6k, `neg_mit x3`, `bus=0`, `neg_coco=0`; 51,474 train manifest entries, 12.7% empty), git-ignored.
- `yolo_256_rebal/`: Matching rebalanced `256x256` tiled build (`bus=0`, `neg_coco=0`), git-ignored.
- `yolo_320/` & `yolo_256/`: Earlier initial-comparison tiled builds including bus and COCO negative splits, git-ignored.
