# Relative primary intensity that determines whether the range has been reached
# Determines when the surrogate stops (both training and evaluation)
RANGE_TH = 0.01

# Maximum Radius in mm considered
RADIAL_MAX_RANGE = 100

# Energy normalization factor (deprecated)
E_NORM_F = 250

# Intensity normalization factor (deprecated)
I_NORM_F = 1e6

# Maximum Energy
MAX_E = 250

# Maximum Intensity (deprecated)
MAX_I = 1e8

# Maximum depth considered in cm
MAX_D = 40

# Maximum depth considered in mm
MAX_D_MM = 400

# Infinitesimal constant for numerical stability
EPSILON = 10e-12

# Resolution along Z in mm
Z_RES = 0.5

# Maximum/Minimum CT value in Hounsfield Units among datasets (approximate)
CT_MAX = 1500
CT_MIN = -800

# Maximum/Minimum density in g/cc
D_MAX = 10
D_MIN = 0

# Maximum number of protons/neutrons (approximated)
N_MAX_PROTONS = 10e9
N_MAX_NEUTRONS = 50000

# Percentage threshold, distance threshold and global percentage cutoff for gamma pass rate computation
GAMMA_PASS_PERC = 2
GAMMA_PASS_MM = 2
GAMMA_PASS_PERC_CUTOFF = 10

import pandas as pd
import os

# Atomic mass, atomic number and ionization energy for many relevant isotopes
ISOTOPES_CHARACTERISTICS = pd.read_csv(
    os.path.join(".", "consts", "tables", "isotopes_characteristics.csv")
)

# Table for CT-PHITS material conversion. Taken from the PHITS HumanVoxelTable-KumamotoUniv.data
PHITS_MATS = pd.read_csv(os.path.join(".", "consts", "tables", "material_comps.csv"))

# Water-equivalent thickness in mm starting from material composition and beam energy. Taken from https://physics.nist.gov/PhysRefData/Star/Text/PSTAR.html
# Lung and SOFTTISSUE from the DICOM2PHITS HumanVoxelTable have been aprroximated as Muscle, Skeletal
sp = {
    "Air": pd.read_csv(os.path.join(".", "consts", "tables", "Air_stopping_power.csv")),
    "Lung": pd.read_csv(
        os.path.join(".", "consts", "tables", "Lung_stopping_power.csv")
    ),
    "SOFTTISSUE": pd.read_csv(
        os.path.join(".", "consts", "tables", "SOFTTISSUE_stopping_power.csv")
    ),
    "Bone": pd.read_csv(
        os.path.join(".", "consts", "tables", "Bone_stopping_power.csv")
    ),
    "Water": pd.read_csv(
        os.path.join(".", "consts", "tables", "Water_stopping_power.csv")
    ),
}
STOPPING_POWERS = (
    pd.concat(sp, names=["key"]).reset_index(level=0).reset_index(drop=True)
)
