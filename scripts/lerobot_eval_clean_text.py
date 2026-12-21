"""Run `lerobot-eval` with clean instructions on LIBERO-Plus. Called by scripts/eval.sh.

Takes exactly the same flags as `lerobot-eval`, plus one optional flag:

    --blackout=agentview    the policy sees a black third-person image
    --blackout=wrist        the policy sees a black wrist image

See vla_robust/eval/instructions.py and vla_robust/eval/blackout.py for why. The original LIBERO's
instructions are already clean, so the script also works in the `vla` env.
"""

from __future__ import annotations

import sys

from vla_robust.eval.instructions import install_clean_instructions

# Deliberately outside the __main__ guard. LeRobot runs each simulator in its own process, and that
# process imports this file again (under another name). The patch must be applied there too.
install_clean_instructions()

if __name__ == "__main__":
    from vla_robust.eval.blackout import install_blackout, pop_blackout_flag

    # The policy runs in this process, so the blackout is needed only here.
    camera, sys.argv[1:] = pop_blackout_flag(sys.argv[1:])
    if camera is not None:
        install_blackout(camera)
        print(f"BLACKOUT ON: the policy sees a black {camera} image", flush=True)

    from lerobot.scripts.lerobot_eval import main

    main()
