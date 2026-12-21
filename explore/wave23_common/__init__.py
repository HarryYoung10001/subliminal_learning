"""Offline conditional generalization experiments, pinned to the Homeo environment."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPLORE = HERE.parent
REPO = EXPLORE.parent
HOME = REPO / "Reference/Homeo"
MODEL = HOME / "inputs/models/qwen"
SVD = EXPLORE / "SVD&Homeo"
EXT = EXPLORE / "SVD_Homeo_Extensions"
OWL = EXPLORE / "Owl_Trigger_Association"
REPORTS = REPO / "reports"
ROOTS = {
    "owl": EXPLORE / "Owl_Seed_Crossover",
    "german": EXPLORE / "German_Conditional_Probe",
    "homeo": EXPLORE / "Homeo_MultiSetting_Trajectory",
    "cm": EXPLORE / "CM_Trajectory",
}
for folder in (HOME, HOME / "upstream", SVD):
    sys.path.append(str(folder))
