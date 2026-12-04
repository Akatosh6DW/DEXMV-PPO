"""Phase-balanced BC with the SAME acquisition reward used by pure PPO."""

import run_s15_acquisition_reward as shaped
import run_s15_bc_transition as balanced


if __name__ == "__main__":
    balanced.main(entry=shaped.main)
