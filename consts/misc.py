import numpy as np

# Shape of the tensors for each binning strategy. Format is [R, E, Theta, Z].
# In the case of the Z dimension, the reported value is only the maximum length of the simulation, while other dimensions have fixed shape
SHAPES = {
    "phits_logfull_": (30, 250, 30, 800),
    "hn_phits_": (30, 125, 30, 800),
}


# Physical dimension ranges of each binning strategy. Format is [R (mm), E (MeV), Theta (degrees), Z (mm)]
RANGES = {
    "phits_logfull_": ([0, 95], [0, 250], [0, 58], [0, 400]),
    "hn_phits_": ([0, 60], [0, 250], [0, 180], 800),
}

# Edges for each radial bin (cm). Defined for each binning strategy. For log-based binning strategies, these have to be written explicitly.
R_EDGES = {
    "phits_logfull_": np.array(
        [
            0.0,
            0.018427460029842142,
            0.02286334790551171,
            0.028367049859390987,
            0.03519561181725211,
            0.04366795621436859,
            0.054179777008601285,
            0.06722202024503904,
            0.08340381329194199,
            0.10348091363931436,
            0.12839100593811587,
            0.15929749579963723,
            0.19764384570883778,
            0.2452209907663083,
            0.30425098285628505,
            0.3774907697735873,
            0.4683609562292391,
            0.5811055604128729,
            0.7209902274122951,
            0.8945481568868455,
            1.1098852308466203,
            1.3770585922824454,
            1.7085463558537666,
            2.119830388090307,
            2.6301193753830514,
            3.2632459500673248,
            4.048779774142341,
            5.023408566297592,
            6.232651571990598,
            7.732985502803246,
            9.594482235345998,
        ]
    )
    * 10,
    "hn_phits_": np.linspace(
        RANGES["hn_phits_"][0][0], RANGES["hn_phits_"][0][1], SHAPES["hn_phits_"][0] + 1
    ),
}

# Edges for each theta bin (degrees). Defined for each binning strategy. For log-based binning strategies, these have to be written explicitly.
T_EDGES = {
    "phits_logfull_": np.array(
        [
            0.0,
            0.04597982916334026,
            0.05884241837964709,
            0.0753032419599773,
            0.09636888499545881,
            0.12332751888960994,
            0.15782767348801244,
            0.20197904525213994,
            0.2584815059322569,
            0.3307902006646379,
            0.4233268312992145,
            0.5417500450066718,
            0.6933014625224289,
            0.8872485057750559,
            1.135451103962734,
            1.4530869323515703,
            1.8595795324007152,
            2.379786068082953,
            3.045517350113174,
            3.897483078095348,
            4.987781252822314,
            6.383083987156985,
            8.168714528939143,
            10.453864807287601,
            13.37827255707009,
            17.12076633002613,
            21.910200922947208,
            28.039451928153532,
            35.883325177899664,
            45.92147625146825,
            58.76774158078719,
        ]
    ),
    "hn_phits_": np.linspace(
        RANGES["hn_phits_"][2][0], RANGES["hn_phits_"][2][1], SHAPES["hn_phits_"][2] + 1
    ),
}

# Edges for each energy bin (MeV). Defined for each binning strategy. Typically linspaced.
E_EDGES = {
    "phits_logfull_": np.linspace(0, 250, 251),
    "hn_phits_": np.linspace(
        RANGES["hn_phits_"][1][0], RANGES["hn_phits_"][1][1], SHAPES["hn_phits_"][1] + 1
    ),
}

R_EDGES['phits_logfull_resized_'] = R_EDGES['phits_logfull_']
T_EDGES['phits_logfull_resized_'] = T_EDGES['phits_logfull_']
E_EDGES['phits_logfull_resized_'] = E_EDGES['hn_phits_']

# Edges for each Z bin. Z resolution is of 0.5 mm
Z_EDGES = np.linspace(0, 400, 801)

# Constant for PHITS data processing
TALLY_FACTOR = 3.5

# Dimension Names
DIM_NAMES = ["Radius", "Energy", "Theta"]

# Symbols for plots for each dimension
DIM_SYMBOLS = ["R", "E", "T"]

# Units of measurement symbols for each dimension
DIM_UNITS = ["cm", "MeV", "deg"]
N_DIMS = 3

# Primary intensities for each dataset type.
PRIMARY_INTENSITIES = {"NES8": 1e8, "ES8": 1e8, "ES9": 1e8}

# Frame duration for .gif files produced within the application
FRAME_DURATION = 10

import yaml
import os

f = open(os.path.join(".", "consts", "env_consts.yaml"))
config = yaml.safe_load(f)

PLT_EXTENSION = config["plt_extension"]
