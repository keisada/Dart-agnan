from dataclasses import dataclass


@dataclass(frozen=True)
class VisionConfig:
    board_size: int = 1000
    double_radius_ratio: float = 0.425
    model_size: int = 512
    board_mask_ratio: float = 0.49
    min_coverage: float = 0.70
    stationary_motion_px: float = 1.5
    stationary_residual: float = 2.5
    max_calibration_motion_px: float = 55.0
    min_alignment_gain: float = 0.5
    max_static_error: float = 22.0
    difference_threshold: int = 24
    min_component_area: int = 8
    max_changed_fraction: float = 0.15
    old_edge_radius: int = 3
    old_tip_radius: int = 6
    peak_change_radius: int = 10
    min_peak: float = 0.15
    strong_peak: float = 0.30
    min_shape_width: float = 5.0
    flight_width_ratio: float = 1.9
    flight_zone_fraction: float = 0.25
    flight_zone_half_width: float = 24.0
    candidate_merge_px: float = 9.0
    min_confidence: float = 0.44
    winning_margin: float = 0.10
    max_batch_frames: int = 3
    min_confirmed_frames: int = 2
    consensus_radius_px: float = 18.0
    video_motion_fraction: float = 0.006
    video_new_change: float = 0.0015
    video_luma_delta: int = 16
    duplicate_radius_px: float = 22.0
    sift_long_edge: int = 1000
    sift_features: int = 6000
    sift_ratio: float = 0.70
    sift_min_matches: int = 20
    sift_min_inlier_ratio: float = 0.35
    sift_reprojection_px: float = 4.0


VISION = VisionConfig()
