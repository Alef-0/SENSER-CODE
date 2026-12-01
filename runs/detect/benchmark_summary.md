# Seated-head detectors (tune subset, detector only)

| run | model | count_score | conf | f1 | balanced_f1 | PartA_mae | PartB_mae | bus_mae | neg_fp_per_img | passes | esp_frame_s | esp_psram_mb | params_m |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| yolo11n_head_head_320_e30 | yolo11n_head | 0.100 | 0.450 | 0.919 | 0.930 | 2.254 | 1.764 | 0.061 | 0.063 | 3.141 | 19.763 | 7.109 | 2.582 |
| yolo11n_p3p4_head_320_e30 | yolo11n_p3p4 | 0.100 | 0.400 | 0.914 | 0.917 | 1.983 | 1.698 | 0.135 | 0.047 | 3.197 | 15.323 | 5.335 | 0.722 |
| yolo11n_head_head_256_e30 | yolo11n_head | 0.089 | 0.425 | 0.908 | 0.922 | 2.593 | 1.724 | 0.074 | 0.047 | 3.171 | 12.548 | 6.687 | 2.582 |
| yolo11n_p3p4_head_256_e30 | yolo11n_p3p4 | 0.115 | 0.450 | 0.905 | 0.911 | 3.377 | 2.013 | 0.123 | 0.042 | 3.219 | 9.709 | 4.913 | 0.722 |
| yolo11n_p3p4_head_320_rebal_e80 | yolo11n_p3p4 | 0.064 | 0.350 | 0.921 | 0.921 | 1.814 | 1.444 |  | 0.000 | 4.066 | 19.384 | 5.335 | 0.722 |
