# Fast proton transport and neutron production in proton therapy using Fourier neural operators

A repository containing the code for the paper "Fast proton transport and neutron production in proton therapy using Fourier neural operators" [1].

# Usage

## Prerequisites

Python 3.12 is required to run the code in this repository. You can install all required packages by running

<pre>pip install -r requirements.txt</pre>

This codebase utilizes the same datasets presented in the related paper, which can be found in [1]. It is therefore necessary to store the desired datasets in a suitable folder and unzip them.

## Training

All functionalities of the codebase can be accessed through `main.py`, including training scripts.

Folder ./config/training_configs contains configuration files defining hyperparameter searches for all models presented in the paper. To reproduce such experiments, it is sufficient to specify the chosen experiment through the `--sweep_config` argument. For example, to retrain the baseline model in the paper, it is sufficient to run:
<pre>
# Train proton Operator (This might require a few days!)
python main.py --exp_name M_ES8_Gp --sweep_config ./config/training_configs/M_ES8_Gp.yaml

# Train neutron Operator
python main.py --exp_name M_ES8_Gn --sweep_config ./config/training_configs/M_ES8_Gn.yaml

# Train proton intensity Functional
python main.py --exp_name M_ES8_Fp --sweep_config ./config/training_configs/M_ES8_Fp.yaml

# Train proton intensity Functional
python main.py --exp_name M_ES8_Fn --sweep_config ./config/training_configs/M_ES8_Fn.yaml
</pre>

Each run will create a folder ./logs/<exp_name> containing logs as well as each model's files inside the `./logs/<exp_name>/model_folder`

## Evaluation

To evaluate a surrogate, you need to move all `./logs/<exp_name>/model_folder` produced during training into a single surrogate folder, and rename each of them as `proton_pdf`, `neutron_pdf`, `proton_int` and `neutron_int` based on the model's task. Then, you can run: 

<pre>

# Evaluate MES8
python main.py --exp_name M_ES8_eval --sweep_config ./config/surrogate_configs/MES8_ES8.yaml

</pre>

where `./config/surrogate_configs/MES8_ES8.yaml` can be found within this repository, and is a configuration file where the surrogate folder is located, and which datasets should be used for evaluation. Please refer to the `./config/default_config.yaml` file for other parameters that can be set to control the execution of the evaluation.

In a similar way, time performances can be assessed by instead utilizing `./config/surrogate_configs/MES8_ES8_inference.yaml` as the argument, which will run the proposed surrogate for a total of 800 iterations while disabling evaluation and measure the elapsed time.

# Statement on generative AI

Generative AI tools such as ChatGPT have been used to support the development of this codebase. AI generated code has been constrained to files `utils/beam_plots.py`, `./utils/general_utils.py` and `./utils/tensor_ops.py`. AI generated code has been verified in functionality and edited as necessary.

# References

[1] "Fast proton transport and neutron production in proton therapy using Fourier neural operators" (to be filled)

[2] F. Blangiardi, H. N. Ratliff, Proton and Neutron reduced phase space for surrogate modeling of Proton Therapy from PHITS simulations, Rodare, 2025, doi: 10.14278/rodare.4022 