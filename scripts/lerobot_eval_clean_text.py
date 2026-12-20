"""Run `lerobot-eval` with clean instructions on LIBERO-Plus. Called by scripts/eval.sh.

Takes exactly the same flags as `lerobot-eval`. See vla_robust/eval/instructions.py for why.
"""

from __future__ import annotations

from vla_robust.eval.instructions import install_clean_instructions

# Deliberately outside the __main__ guard. LeRobot runs each simulator in its own process, and that
# process imports this file again (under another name). The patch must be applied there too.
install_clean_instructions()

if __name__ == "__main__":
    from lerobot.scripts.lerobot_eval import main

    main()
