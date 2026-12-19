"""Explicit, editable ANALYTICAL assumptions, not NEU's official grading policy."""
from dataclasses import dataclass, asdict

@dataclass(frozen=True)
class Settings:
    # Minimum count for statistical inference; below threshold is provisional.
    min_section_size: int = 12
    min_peer_sections: int = 2
    min_prior_fraction: float = 0.35
    min_predicted_rows: int = 8
    # Research thresholds: evaluate on synthetically labelled anomalies.
    anomaly_flag_threshold: float = 0.49
    direction_min_shift: float = 0.65
    direction_min_z: float = 1.30
    review_q_threshold: float = 0.20
    max_adjustment: float = 1.50
    max_pred_interval: float = 4.00
    min_tci_courses: int = 4
    prior_strength_beta: float = 16.0
    # History status (information only since Phase R): entry year = offset + cohort number.
    cohort_entry_offset: int = 1958
    # Section decomposition (Phase 2).
    explain_min_gap: float = 0.25             # |gap| below this -> main_cause NONE
    explain_ability_ratio: float = 2.0        # |ability_part| >= ratio*|class_part| -> ABILITY
    component_min_train: int = 200           # rows needed to train a component (CC/KTTX/Thi) model
    # Weight sources whose scheme may split class_part by component; all are BTC schemes
    # (declared, or BTC schemes confirmed by the grades). MISSING never splits.
    decomposition_weight_sources: tuple = ("DECLARED", "COURSE_TERM_FILLED", "SINGLE_SCORE", "VERIFIED_MATCH")
    # Weight schemes (Phase 1b): taken only from the BTC column, never freely estimated.
    # "verified": fill a blank class from schemes BTC already used, if the grades confirm it;
    # "declared_only": skip the single-score and same-year verification steps.
    weight_inference: str = "verified"
    weight_match_tolerance: float = 0.15      # |HP - sum(w*comp)| above this = row off formula
    weight_max_mismatch_rate: float = 0.05    # accept a scheme if <= 5% rows are off formula
    single_score_tolerance: float = 0.05      # |HP - only component| for single-score classes
    single_score_min_match: float = 0.95
    # Shift by part (Phase 3b): class_part and the grading part (Thi+KTTX+CC) must reach this
    # size and share the sign of the EB shift; only the grading share is shifted.
    shift_min_part: float = 0.25
    # Data cleaning (Phase 3b): rows off the formula get corrected_score = formula, only in
    # classes with a full BTC scheme (not SINGLE_SCORE, never project classes).
    correction_weight_sources: tuple = ("DECLARED", "COURSE_TERM_FILLED", "VERIFIED_MATCH")
    # Guardrails (Phase 4): passing starts at 4.5 per BTC; an adjustment never crosses it.
    pass_threshold: float = 4.5
    # Inclusive lower bounds, in descending order; DEMONSTRATION ONLY.
    # The source data says passing starts at 4.5 but does not prescribe GPA 4 conversion.
    grade_scale: tuple = ((8.5, 4.0), (8.0, 3.5), (7.0, 3.0),
                          (6.5, 2.5), (5.5, 2.0), (5.0, 1.5),
                          (4.5, 1.0), (0.0, 0.0))

    def json(self):
        return asdict(self)

SETTINGS = Settings()
