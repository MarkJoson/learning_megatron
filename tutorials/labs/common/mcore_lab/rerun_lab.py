"""Inject one transient NaN and prove RerunStateMachine replays the iteration."""

from __future__ import annotations

import argparse
import json

import torch

from megatron.core.rerun_state_machine import (
    RerunMode,
    RerunState,
    get_rerun_state_machine,
    initialize_rerun_state_machine,
)

from .runtime import Topology, initialize, shutdown


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.parse_args()
    initialize(Topology(), seed=1234)
    custom_state = {"value": 0}
    initialize_rerun_state_machine(
        mode=RerunMode.VALIDATE_RESULTS,
        state_save_func=lambda: dict(custom_state),
        state_restore_func=lambda state: custom_state.update(state),
    )
    machine = get_rerun_state_machine()
    attempts = []
    recovery_decision = None
    try:
        for iteration in range(2):
            while machine.should_run_forward_backward(None):
                is_initial_bad_attempt = iteration == 1 and machine.state == RerunState.INITIAL_RUN
                result = torch.tensor(float("nan") if is_initial_bad_attempt else 1.0, device="cuda")
                attempts.append({"iteration": iteration, "state": machine.state.name, "nan": bool(torch.isnan(result))})
                machine.validate_result(
                    result=result,
                    rejection_func=lambda value: bool(torch.isnan(value)),
                    message="tutorial transient NaN",
                    fatal=False,
                )
            checkpoint, should_exit, exit_code = machine.should_checkpoint_and_exit()
            if iteration == 0:
                if checkpoint or should_exit or exit_code:
                    raise AssertionError((checkpoint, should_exit, exit_code))
            else:
                recovery_decision = {
                    "checkpoint": checkpoint,
                    "should_exit": should_exit,
                    "exit_code": exit_code,
                }
                if recovery_decision != {
                    "checkpoint": True,
                    "should_exit": True,
                    "exit_code": 17,
                }:
                    raise AssertionError(recovery_decision)
        bad_iteration_attempts = [entry for entry in attempts if entry["iteration"] == 1]
        if [entry["state"] for entry in bad_iteration_attempts] != [
            "INITIAL_RUN",
            "RERUNNING_IN_PLACE",
        ]:
            raise AssertionError(bad_iteration_attempts)
        print(
            json.dumps(
                {
                    "status": "pass",
                    "attempts": attempts,
                    "recovery_decision": recovery_decision,
                },
                indent=2,
            )
        )
    finally:
        shutdown()


if __name__ == "__main__":
    main()
