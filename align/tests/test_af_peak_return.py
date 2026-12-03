#!/usr/bin/env python3
"""PEAK_RETURN phase1:承諾真峰後不再 29↔35 震盪。"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from align.af.controller import (
    AutofocusController, AutofocusState,
    PEAK_RETURN_MAX_PHASE1_STEPS,
)


class _Stub:
  pass


def test_peak_return_commits_and_finishes():
    af = AutofocusController(motor_ctrl=None)
    af._coarse_dir = 1
    af._peak_return_target = 35
    af._pr_nominal_pos = 35
    af._pr_best_score = 1565.8
    af._pr_best_pos = 29
    af._climb_peak = 1488.7
    af._pr_phase = 1
    af._pr_phase1_steps = 0
    af._pr_committed = False
    af._coarse_pos = 32
    af.state = AutofocusState.PEAK_RETURN
    af._sync_z_move_units = lambda *a, **k: None

  # 模擬 phase1 一步:應承諾 pos29 並朝其移動,不回到 35
    af._do_peak_return(1400.0)
    assert af._pr_committed is True
    assert af._peak_return_target == 29
    moves = 0
    while af._pr_phase == 1 and moves < PEAK_RETURN_MAX_PHASE1_STEPS + 2:
        af._coarse_pos = 29 if moves > 0 else af._coarse_pos
        af._do_peak_return(1560.0)
        moves += 1
    assert af._pr_phase == 2, f"expected phase2, got phase {af._pr_phase} after {moves} steps"
    assert moves <= PEAK_RETURN_MAX_PHASE1_STEPS


if __name__ == "__main__":
    test_peak_return_commits_and_finishes()
    print("test_af_peak_return: OK")
