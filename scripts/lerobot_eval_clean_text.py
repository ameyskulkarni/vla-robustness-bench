"""Run `lerobot-eval` with clean instructions on LIBERO-Plus. Called by scripts/eval.sh.

Takes exactly the same flags as `lerobot-eval`, plus optional flags of ours:

    --blackout=agentview      the policy sees a black third-person image
    --blackout=wrist          the policy sees a black wrist image
    --occlusion=<condition>   a square hides part of one camera image (--occlusion=target_medium)

See vla_robust/eval/instructions.py, blackout.py and occlusion.py for why. The original LIBERO's
instructions are already clean, so the script also works in the `vla` env.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from vla_robust.eval.instructions import install_clean_instructions
from vla_robust.eval.occlusion import (
    CONDITION_VARIABLE,
    LOG_VARIABLE,
    install_occlusion,
    install_occlusion_from_environment,
    pop_occlusion_flag,
)

# Deliberately outside the __main__ guard. LeRobot runs each simulator in its own process, and that
# process imports this file again (under another name). The patches must be applied there too.
install_clean_instructions()
if __name__ != "__main__":
    # In a simulator process: the occlusion arrives through an environment variable set below.
    install_occlusion_from_environment()

if __name__ == "__main__":
    from vla_robust.eval.blackout import install_blackout, pop_blackout_flag

    # The policy runs in this process, so the blackout is needed only here.
    camera, sys.argv[1:] = pop_blackout_flag(sys.argv[1:])
    if camera is not None:
        install_blackout(camera)
        print(f"BLACKOUT ON: the policy sees a black {camera} image", flush=True)

    occlusion, sys.argv[1:] = pop_occlusion_flag(sys.argv[1:])
    if occlusion is not None:
        # Set before LeRobot starts the simulator processes, which inherit the environment.
        out = [arg.partition("=")[2] for arg in sys.argv if arg.startswith("--output_dir=")]
        os.environ[CONDITION_VARIABLE] = occlusion
        log = None
        if out:
            Path(out[0]).mkdir(parents=True, exist_ok=True)
            log = Path(out[0]) / "occlusions.jsonl"
            os.environ[LOG_VARIABLE] = str(log)
        # Also here, for when LeRobot runs the simulator in this process (use_async_envs=false).
        # Each episode is logged once: only the process that resets an environment writes a line.
        install_occlusion(occlusion, log)
        print(f"OCCLUSION ON: {occlusion}", flush=True)

    from lerobot.scripts.lerobot_eval import main

    main()
