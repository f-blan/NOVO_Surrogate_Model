from models.BaseModels import BaseModel
from argparse import Namespace
from consts.exceptions import FunctionNotImplementedException, InvalidArgumentException
from data_classes.BaseSimDataset import BaseSimDataset
import torch
from typing import Tuple, Dict, List
from consts.proton_therapy import MAX_E, MAX_I, MAX_D, MAX_D_MM
from consts.misc import T_EDGES, E_EDGES
import logging
from sklearn.metrics import mean_absolute_error
import pickle
import os
import wandb
from utils.tensor_ops import mean_std_positions, int_dilate, int_compress
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer
import pandas as pd
import numpy as np
import xgboost as xg
from utils.medical_utils import get_water_equivalent_thickness
from sklearn.base import TransformerMixin
from utils.general_utils import ColumnExtractor

class BaseStatPredictor(BaseModel):
    """
    Main class performing regression of generic quantities, such as statistical moments and intenstiy.
    Subclasses BaseModel and works with most of the PDF-related evaluation code by returning dummy values.
    
    """
    def __init__(self, args: Namespace):
        super().__init__(args)
        self.filename = None
        self.task_name = None
        self.norm_term = None
        self.norm_term_output = None
        self.pred_style = args.meanint_style
        self.params = None
        self.use_input_int = args.use_input_int
        self.primary_intensity = args.primary_intensity
        self.step_size = args.step_size
        self.multi_mode = "default"
        self.dilate_mode = args.dilate_mode
        self.quantiler = QuantileTransformer()
        self.use_proton_feats = args.use_proton_feats
        self.model_name = args.model
        self.preproc_str = args.preproc_str

        match args.meanint_model:
            case "xgb":
                self.params = [()]
                self.make_estimator = lambda p, args: xg.XGBRegressor(
                    learning_rate=args.lr,
                    n_estimators=args.n_trees,
                    max_depth=args.max_depth,
                    eval_metric="mae",
                    tree_method="gpu_hist" if args.device == "cuda" else "hist",
                    max_leaves=0,
                    n_jobs=-1
                )

        self.make_model = lambda p, args: Pipeline(
            [
                self._make_feat_selection(args),
                ("regressor", self.make_estimator(p, args)),
            ]
        )

    def _make_feat_selection(self, args: Namespace) -> Tuple[str, TransformerMixin]:
        """
        Builds a feature selection component to be added in the model pipeline.

        Args:
            args (Namespace): object containing the run's arguments.

        Returns:
            TransformerMixin: the feature selection component to be added to the model pipeline.
        """
        if args.meanint_k_best != "custom":
            return (
                "feature_selection",
                SelectKBest(score_func=f_regression, k=args.meanint_k_best),
            )
        else:
            support = list(args.custom_support)
            if self.use_input_int:
                support.append(1)
            if self.multi_mode == "keep_ct":
                for i in range(self.step_size):
                    support.append(1)
            return ("feature_selection", ColumnExtractor(np.array(support) == 1))

    def model_predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.predict(x)

    def _eval(
        self, ds: BaseSimDataset, args: Namespace
    ) -> Tuple[float, float, float, float]:
        """
        Called by do_evaluation.
        Given a trained model, evaluate it on the validation/test set.
        Also propagation with recursive prediction is performed in the case of the proton task.

        Args:
            ds (BaseSimDataset): evaluation dataset.
            args (Namespace): object containing the run's arguments.

        Returns:
            Tuple[float, float, float, float]: the error on the normalized labels, absolute error, error with propagation and r2 score.
        """
        x, y = self.extract_features(ds)
        xn, yn = self.normalize(x, y)
        y_npred = self.model_predict(xn)
        x__, y_pred = self.denormalize(xn, torch.tensor(y_npred))
        if self.meanint_style == "relative":
            prev_gt = torch.cat([torch.tensor([1.0]), y[:-1]])
            y = y * prev_gt
            y_pred = y * prev_gt
        norm_error, abs_error = self.calc_mae(yn, y_npred), self.calc_mae(y, y_pred)
        r2 = self.calc_r2_score(y, y_pred)

        prop_error = self.prop_evaluate(args, ds, abs_error)["out_int_mae"]
        return norm_error, abs_error, prop_error, r2

    def prop_evaluate(
        self, args: Namespace, ds: BaseSimDataset, abs_error: float
    ) -> float:
        args.prop_period = 1
        return super().prop_evaluate(1, args, ds, abs_error, int_only=True)

    def fit_model(self, train_x: torch.Tensor, train_y: torch.Tensor):
        self.model.fit(train_x, train_y)

    def calc_mae(self, gt: np.ndarray, pred: np.ndarray) -> float:
        return mean_absolute_error(gt, pred)

    def calc_r2_score(self, gt: np.ndarray, pred: np.ndarray) -> float:
        return mean_absolute_error(gt, pred)

    def do_training(
        self,
        train_ds: BaseSimDataset,
        val_ds: BaseSimDataset,
        args: Namespace,
        optimize: bool = False,
    ):
        """
        Overridden from BaseModel.
        Extract features from the training/validation dataset, normalizes them and fits potential transformations to the labels.
        Then model is isntantiated with hyperparameters based on what is present in the arguments.
        Finally, some validation is performed. 

        Args:
            train_ds (BaseSimDataset): training dataset.
            val_ds (BaseSimDataset): validation dataset.
            args (Namespace): object containing the run's arguments.
            optimize (bool, optional): whether to train directly given argument parameters, or to perform CV+HP optimization (deprecated).

        Returns:
            _type_: _description_
        """
        tr_x, tr_y = self.extract_features(train_ds)
        self.quantiler.fit(tr_y.reshape(-1, 1))
        tr_x, tr_y = self.normalize(tr_x, tr_y)

        self.model = self.make_model(self.params[args.par_index], args)
        logging.info(f"Training stats predictor")
        self.fit_model(tr_x, tr_y)
    

        logging.info(f"Training MAE: {self.calc_mae(tr_y, self.model_predict(tr_x))}")

        logging.info(
            f"Evaluating stats predictor for {self.task_name} on Validation dataset"
        )
        mae_normed, mae_unnormed, prop_error, r2 = self._eval(val_ds, args)
        logging.info(
            f"MAE on norm: {mae_normed}. MAE on unnorm: {mae_unnormed}. Prop error: {prop_error}"
        )
        if args.use_wandb:
            wandb.log(
                {
                    "int_mae_normed": mae_normed,
                    "int_mae_unnormed": mae_unnormed,
                    "int_mae_prop": prop_error,
                    "r2_score": r2,
                }
            )
        return prop_error

    def predict(self, input: torch.Tensor, additional_inputs: Dict = None)-> torch.Tensor:
        """
        Overridden from BaseModel.
        Extract features from the PDF input and perform prediction through the model.
        Takes care of label normalization.

        Args:
            input (torch.Tensor): input PDFs.
            additional_inputs (Dict, optional): dictionary containing additional inputs required for the prediction.

        Returns:
            torch.Tensor: tensor with shape [N, 1] representing the output label.
        """
        return (
            torch.tensor(
                self.model.predict(
                    self.extract_features_for_predict(input, additional_inputs)
                )
            )
            * self.norm_term_output
        )

    def do_evaluation(self, ds: BaseSimDataset, depths: torch.Tensor, args: Namespace):
        """
        Overridden from BaseModel.
        Evaluates the model on the validation/test dataset. Also performs evaluation with recursive forwards.

        Args:
            ds (BaseSimDataset): evaluation dataset.
            depths (torch.Tensor): unique depths for all layers in the simulations.
            args (Namespace): object containing the run's arguments.

        Returns:
            Tuple[float, torch.Tensor, dict]: the main loss on the dataset, its value per-depth, and an additional dictionary containing a value for each loss in self.eval_losses.
        """
        logging.info(f"Evaluating stats predictor for {self.task_name} on Test dataset")
        mae_normed, mae_unnormed, prop_error, r2 = self._eval(ds, args)
        logging.info(f"MAE on norm: {mae_normed}. MAE on unnorm: {mae_unnormed}")

        if args.use_wandb:
            wandb.log(
                {
                    "int_test_mae_normed": mae_normed,
                    "int_test_mae_unnormed": mae_unnormed,
                    "int_test_mae_prop": prop_error,
                    "int_test_r2": r2,
                }
            )
            wandb.summary[f"{self.task_name}_u_mae"] = mae_unnormed
            wandb.summary[f"{self.task_name}_n_mae"] = mae_normed

        return prop_error, np.zeros_like(depths), {"prob_loss_per_pdf": 0.5}

    def predict_from_df(
        self,
        args: Namespace,
        df: pd.DataFrame,
        feat_cols: List[str],
        time_col: str,
        primary_intensity: int = None,
    ) -> np.ndarray:
        pass

    def denormalize(self, x: torch.Tensor, y) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.meanint_style == "absolute":
            return x * self.norm_term[None, :], y * self.norm_term_output.item()
        else:
            return x * self.norm_term[None, :], int_compress(
                self.dilate_mode, y, self.quantiler
            )

    def normalize(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Normalize features and labels.

        Args:
            x (torch.Tensor): input features in tabular form.
            y (torch.Tensor): labels.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: tuple containing the normalized features and labels.
        """
        return x / self.norm_term[None, :], y / self.norm_term_output

    def denormalize_p(self, y: torch.Tensor) -> torch.Tensor:
        """
        Denormalize labels after they have been predicted.

        Args:
            y (torch.Tensor): predicted labels.

        Returns:
            torch.Tensor: predicted labels denormalized to have physical meaning.
        """
        return y * self.norm_term_output

    def normalize_p(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalize features for predicitions.

        Args:
            x (torch.Tensor): unnormalized features.

        Returns:
            torch.Tensor: features normalized and ready to be forwarded to the models.
        """
        return x / self.norm_term[None, :]

    def extract_features(self, ds: BaseSimDataset) -> Tuple[torch.Tensor, torch.Tensor]:
        raise FunctionNotImplementedException(
            f"You should override this through subclasses!"
        )

    def extract_features_for_predict(
        self, input: torch.Tensor, additional_inputs: Dict = None
    ) -> torch.Tensor:
        raise FunctionNotImplementedException(
            f"You should override this through subclasses!"
        )

    def _save_model_to_fs(self, args: Namespace, metadata: Dict, out_folder: str):
        """
        Overridden from BaseModel.
        Adds model-specific metadata to the metadata dictionary and saves it in the appropriate folder together with model as a pickle file.

        Args:
            args (Namespace): object containing the run's arguments.
            metadata (Dict): dictionary containing more model-independent metadata.
            out_folder (str): output folder where to store the model.
        """

        with open(os.path.join(out_folder, self.filename), "wb") as f:
            pickle.dump(self.model, f)

        md = self._get_metadata(args)
        for k in md:
            metadata[k] = md[k]

        with open(os.path.join(out_folder, "metadata.pkl"), "wb") as f:
            pickle.dump(metadata, f)

    def load(self, args: Namespace):
        """
        Overridden from BaseModel.
        Loads model-specific metadata and the model itself from the provided folder in the arguments.

        Args:
            args (Namespace): object containing the run's arguments.
        """
        with open(os.path.join(args.model_folder, self.filename), "rb") as f:
            self.model = pickle.load(f)

        with open(os.path.join(args.model_folder, "metadata.pkl"), "rb") as f:
            metadata = pickle.load(f)
            self.norm_term_output = metadata["norm_term_output"]
            self.meanint_style = metadata["meanint_style"]
            self.use_input_int = metadata["use_input_int"]
            self.step_size = metadata["step_size"]
            self.dilate_mode = metadata["dilate_mode"]
            self.quantiler = metadata["quantiler"]
            self.multi_mode = metadata["multi_mode"]
            self.use_proton_feats = metadata["use_proton_feats"]
            self.preproc_str = metadata["preproc_str"]

    def _get_metadata(self, args: Namespace) -> Dict:
        """
        Overridden from BaseModel.
        Specifies the model-specific metadata.

        Args:
            args (Namespace): object containing the run's arguments.
        
        Returns:
            Dict: model-specific metadata in a dictionary.
        """
        ret = {
            "meanint_style": args.meanint_style,
            "norm_term_output": self.norm_term_output,
            "use_input_int": self.use_input_int,
            "step_size": self.step_size,
            "dilate_mode": self.dilate_mode,
            "quantiler": self.quantiler,
            "multi_mode": self.multi_mode,
            "use_proton_feats": self.use_proton_feats,
        }
        return ret

class HetIntensityRegressor(BaseStatPredictor):
    """
    More updated class performing Intensity prediction starting from statistical moments of the input PDFs plus some other features (ex. ct number).

    """
    def __init__(self, args):
        super().__init__(args)
        self.norm_term = torch.Tensor([MAX_D, MAX_E, MAX_E, MAX_I])
        if self.pred_style == "simple":
            self.norm_term = self.norm_term[:3]
        self.norm_term_output = MAX_I
        self.filename = "int_regressor.pkl"
        self.task_name = "Intensity"

        self.norm_term_output = 1
        self.bin_strat = args.bin_strat
        self.secondary_bin_strat = args.secondary_bin_strat 
        if args.model[-1] == 'n' and self.use_proton_feats: 
            self.secondary_bin_strat = self.bin_strat
        
        norm_terms = [
            1,
            E_EDGES[self.secondary_bin_strat][-1],
            MAX_D_MM,
            E_EDGES[self.secondary_bin_strat][-1],
            T_EDGES[self.secondary_bin_strat][-1],
            E_EDGES[self.secondary_bin_strat][-1],
            T_EDGES[self.secondary_bin_strat][-1],
            E_EDGES[self.secondary_bin_strat][-1],
            T_EDGES[self.secondary_bin_strat][-1],
            E_EDGES[self.secondary_bin_strat][-1],
            T_EDGES[self.secondary_bin_strat][-1],
        ]
        if self.use_input_int:
            norm_terms.append(self.primary_intensity)

        self.norm_term = torch.tensor(norm_terms)
        self.meanint_style = args.meanint_style

    def extract_features(self, ds: BaseSimDataset) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Method to extract features from a dataset object.
        Statistical moments from both the input and output maps are extracted and concatenated into a feature vector for each PDF.
        In the case of the neutron production task, the option to keep both inputs and outputs to be releated to the proton task is made availabel.
        In addition, other features such as the CT number, the starting energy of the simulation and the current depth are also added to the features.

        Args:
            ds (BaseSimDataset): dataset from which the features are extracted.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: features and labels in an unnormalized form.
        """
        sim_order = ds.starting_e.unique_consecutive()
        input_maps, output_maps = (
            ds.get_proton_maps(sim_order=sim_order)
            if self.use_proton_feats and self.model_name[-1] == "n"
            else (ds.input_maps, ds.output_maps)
        )
        input_mean, input_stds = mean_std_positions(
            input_maps, self.secondary_bin_strat
        )
        output_mean, output_stds = mean_std_positions(
            output_maps, self.secondary_bin_strat
        )

        if self.use_proton_feats and self.model_name[-1] == "n":
            sim_order = ds.starting_e.unique_consecutive()
            ds_feats = ds.get_per_sim_removed_data(remove_n=1, sim_order = sim_order)
        else:
            ds_feats = {
                "ct_nums": ds.ct_nums,
                "starting_e": ds.starting_e,
                "depths": ds.depths,
                "output_intensities": ds.output_intensities,
                "input_intensities": ds.input_intensities,
            }

        y = (
            ds_feats["output_intensities"]
            if self.meanint_style == "absolute"
            else ds_feats["output_intensities"] / ds_feats["input_intensities"]
        )

        feats = [
            ds_feats["ct_nums"].unsqueeze(1),
            ds_feats["starting_e"].unsqueeze(1),
            ds_feats["depths"].unsqueeze(1) * 10,
            input_mean.squeeze()[:, 1:],
            input_stds.squeeze()[:, 1:],
            output_mean.squeeze()[:, 1:],
            output_stds.squeeze()[:, 1:],
        ]
        if self.use_input_int:
            feats.append(ds.input_intensities.unsqueeze(1))

        return torch.concatenate(feats, dim=1), y

    def normalize(self, x: torch.Tensor, y: torch.Tensor)-> Tuple[torch.Tensor, torch.Tensor]:
        """
        Normalize both features and labels. When meanint style is absolute, a mathematical transformation is performed to increase the variance in the labels.

        Args:
            x (torch.Tensor): input features.
            y (torch.Tensor): ground truth labels.

        Returns:
            _type_: _description_
        """
        nx, ny = super().normalize(x, y)
        ny = (
            ny
            if self.meanint_style == "absolute"
            else int_dilate(self.dilate_mode, y, self.quantiler)
        )
        return nx, ny

    def predict(self, input: torch.Tensor, additional_inputs: Dict = None)->Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Extract features from the inputs and perform prediction.
        For compatibility with other parts of the code, this method also returns some PDF and statistical moments. 
        These are set to be the true

        Args:
            input (torch.Tensor): input PDFs.
            additional_inputs (Dict, optional): dictionary containing additional inputs required for the prediction.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Tuple containing the predicted PDF, the mean along the energy, and the intensity. The last two returns are mostly deprecated and can be returned as dummy values.
        """
        feats = self.extract_features_for_predict(input, additional_inputs)
        output_mean, output_stds = mean_std_positions(
            additional_inputs["output_pdf"], self.secondary_bin_strat
        )
        pred = torch.tensor(self.model_predict(feats))
        return (
            additional_inputs["output_pdf"],
            torch.stack((output_mean, output_stds), dim=3),
            self.denormalize_p(pred, additional_inputs),
        )

    def denormalize_p(self, y: torch.Tensor, additional_inputs: Dict):
        """
        Denormalize labels after they have been predicted.

        Args:
            y (torch.Tensor): predicted labels.

        Returns:
            torch.Tensor: predicted labels denormalized to have physical meaning.
        """
        if self.meanint_style == "absolute":
            return y * additional_inputs["primary_intensity"]
        else:
            abs_ratio = (
                int_compress(self.dilate_mode, y, self.quantiler)
                * additional_inputs["cur_intensity_ratio"]
            )
            return abs_ratio * additional_inputs["primary_intensity"]

    def extract_features_for_predict(
        self, input: torch.Tensor, additional_inputs: Dict = None
    )-> torch.Tensor:
        """
        Called when it is not necessary to extract labels, and it's tailored only around a few input PDFs.


        Args:
            input (torch.Tensor): input PDFs.
            additional_inputs (Dict, optional): dictionary containing additional inputs required for the extraction.

        Returns:
            torch.Tensor: normalized extracted features.
        """
        input_mean, input_stds = mean_std_positions(input, self.secondary_bin_strat)
        output_mean, output_stds = mean_std_positions(
            additional_inputs["output_pdf"], self.secondary_bin_strat
        )
        feats = (
            additional_inputs["ct_nums"],
            additional_inputs["starting_e"].unsqueeze(1),
            additional_inputs["depth"].unsqueeze(1) * 10,
            input_mean.squeeze(1)[:, 1:],
            input_stds.squeeze(1)[:, 1:],
            output_mean.squeeze(1)[:, 1:],
            output_stds.squeeze(1)[:, 1:],
        )

        return self.normalize_p(torch.concatenate(feats, dim=1))

    def extract_from_df(self, df: pd.DataFrame)-> torch.Tensor:
        """
        Given a dataframe containing all features for all layers, extract them and return them.

        Args:
            df (pd.DataFrame): dataframe containing all relevant features for the model.

        Returns:
            torch.Tensor: extracted features (unnormalized).
        """
        feats = (
            torch.tensor(df["ct_num"].values),
            torch.tensor(df["sim_energy"].values),
            torch.tensor(df["d_depths"].values),
            torch.tensor(df["d_e_mean_input"].values),
            torch.tensor(df["d_t_mean_input"].values),
            torch.tensor(df["d_e_std_input"].values),
            torch.tensor(df["d_t_std_input"].values),
            torch.tensor(df["d_e_mean_pred"].values),
            torch.tensor(df["d_t_mean_pred"].values),
            torch.tensor(df["d_e_std_pred"].values),
            torch.tensor(df["d_t_std_pred"].values),
        )
        return torch.stack(feats, dim=1)

    def predict_from_df(
        self,
        args: Namespace,
        df: pd.DataFrame,
        feat_cols: List[str],
        time_col: str,
        primary_intensity: int = None,
    ) -> np.ndarray:
        """
        Directly predict the label starting from a dataframe containing all input features.
        Takes care of normalizing labels, and also to transform them in the case of "absolute" meanint style.
        The prediction should contain errors coming from recursive forwards in the case of the proton transport task.

        Args:
            args (Namespace): object containing the run's arguments.
            df (pd.DataFrame): dataframe containing the features.
            feat_cols (List[str]): specify what are the feature columns (unused, handled on a per-model basis through specific methods).
            time_col (str): specify which column represent the equivalent of time in a time-series formulation of the task (unused).
            primary_intensity (int, optional): primary intensity of the considered simulation.

        Returns:
            np.ndarray: array containing the predicted labels.
        """
        if primary_intensity is None:
            primary_intensity = self.norm_term_output.item()

        feats = self.extract_from_df(df)
        feats = self.normalize_p(feats)
        pred = torch.tensor(self.model_predict(feats))

        if self.meanint_style == "absolute":
            return (
                pred * primary_intensity
                if args.model[-1] != "n"
                else pred
                * self.norm_term_output.item()
                * (primary_intensity / self.primary_intensity)
            )
        elif self.meanint_style == "relative":
            pred = int_compress(self.dilate_mode, pred, self.quantiler)
            return (
                np.cumprod(pred) * primary_intensity
                if args.model[-1] != "n"
                else np.cumprod(pred) * self.norm_term_output.item()
            )

    def do_training(
        self,
        train_ds: BaseSimDataset,
        val_ds: BaseSimDataset,
        args: Namespace,
        optimize=False,
    ):
        self.norm_term_output = train_ds.output_intensities.max()
        return super().do_training(train_ds, val_ds, args, optimize)


class MultiStepHetRegressor(HetIntensityRegressor):
    """
    Subclasses HetIntensityRegressor.
    Performs the same task, but the model is trained to be capable of "skipping" layers, mapping the input PDF to the intensity after a fixed amount of layers.
    Several implementations of this paradigm are avaialable.

    """
    def __init__(self, args: Namespace):
        super().__init__(args)
        self.step_size = args.step_size
        self.multi_mode = args.multi_mode

        if args.meanint_style != "relative" and args.model[-1] != "n":
            raise InvalidArgumentException(
                f"You are trying to use a MultiStepHetRegressor without relative labels, which does not make sense. Either change meanint_style to relative, or change model"
            )
        elif args.model[-1] == "n":
            logging.info(
                f"WET model allowed for neutron operation: multi-stepping is only used for augmentation"
            )

        norm_terms = list(self.norm_term)
        if self.multi_mode == "keep_ct":
            for i in range(self.step_size):
                norm_terms.append(1)

        self.norm_term = torch.tensor(norm_terms)

        match args.multi_mode:
            case "avg_ct":
                pass

    def _add_avg_ct(
        self, orig_feats: torch.Tensor, shifted_feats: torch.Tensor, shift: int
    ) -> torch.Tensor:
        shifted_feats[:, 0] = orig_feats[:, 0].unfold(0, shift + 1, 1).mean(dim=1)
        return shifted_feats

    def _add_keep_ct(
        self, orig_feats: torch.Tensor, shifted_feats: torch.Tensor, shift
    ) -> torch.Tensor:
        unfolded = orig_feats[:, 0].unfold(0, shift + 1, 1)

        return torch.concatenate((shifted_feats, unfolded[:, 1:]), dim=1)

    def _add_wet(
        self,
        shifted_feats: torch.Tensor,
        mat_ids: torch.Tensor,
        mat_densities: torch.Tensor,
        mean_energies: torch.Tensor,
        shift: int,
    ) -> torch.Tensor:
        wets = get_water_equivalent_thickness(
            mat_ids, mat_densities, mean_energies, 0.5
        )
        shifted_feats[:, 0] = wets.unfold(0, shift + 1, 1).sum(dim=1)
        return shifted_feats

    def _extract_and_shift(
        self,
        step_0_feats: torch.Tensor,
        step_0_inps: torch.Tensor = None,
        step_0_outs: torch.Tensor = None,
        mat_ids: torch.Tensor = None,
        mat_densities: torch.Tensor = None,
        mean_energies: torch.Tensor = None,
    )->Tuple[torch.Tensor, torch.Tensor]:
        """
        Given some features/labels as in the HetIntensityRegressor extraction and a step s, this function extracts a new dataset
        where input statistical moments are kept the same, while output ones are kept from s steps in the future. Likewise, normalizations
        of the output labels with respect to the inputs (i.e. "relative" meanint style) also follow this idea. For combining the CT number,
        there are three possible implementations:
            "avg_ct": the CT numbers of all skipped layers are averaged, replacing the usual ct number into the feature vector.
            "keep_ct": the CT numbers of all skipped layers are concatenated into the feature vector.
            "wet": the CT numbers are turned into water equivalent thickness, summed over all skipped layers, and then put into the feature vector in place of the ct number.

        Args:
            step_0_feats (torch.Tensor): features for a model if it had a step equal to 0 (i.e. the features of the regular HetIntensityRegressor).
            step_0_inps (torch.Tensor, optional): input intensities.
            step_0_outs (torch.Tensor, optional): output intensities. If provided together with the input intensities, the labels are also computed and returned.
            mat_ids (torch.Tensor, optional): material ids corresponding to their atomic composition. Required for WET computations.
            mat_densities (torch.Tensor, optional): material density.
            mean_energies (torch.Tensor, optional): mean energies of the input PDFS. Required for WET computations.

        Returns:
           Tuple[torch.Tensor, torch.Tensor]: tuple with new shifted features and labels. Labels are empty if intensities are not provided.
        """
        to_be_shifted = torch.tensor([0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]) == 1
        stepped_xs = []
        stepped_ys = []
        for sim_e in step_0_feats[:, 1].unique():
            step_0_feats_cur = step_0_feats[step_0_feats[:, 1] == sim_e]
            # step_0_labels_cur = step_0_labels[step_0_feats[:, 1] == sim_e]
            cur_shift = min(len(step_0_feats_cur), self.step_size)

            n_rows, n_cols = step_0_feats_cur.shape
            feats = step_0_feats_cur.new_empty((n_rows - cur_shift, n_cols))
            feats[:, ~to_be_shifted] = step_0_feats_cur[
                : n_rows - cur_shift, ~to_be_shifted
            ]
            # masked columns: copy rows s : s + (n_rows - s)
            feats[:, to_be_shifted] = step_0_feats_cur[cur_shift:, to_be_shifted]

            match self.multi_mode:
                case "avg_ct":
                    feats = self._add_avg_ct(step_0_feats_cur, feats, cur_shift)
                case "keep_ct":
                    feats = self._add_keep_ct(step_0_feats_cur, feats, cur_shift)
                case "wet":
                    feats = self._add_wet(
                        feats,
                        mat_ids[step_0_feats[:, 1] == sim_e],
                        mat_densities[step_0_feats[:, 1] == sim_e],
                        mean_energies[step_0_feats[:, 1] == sim_e],
                        cur_shift,
                    )

            stepped_xs.append(feats)
            if step_0_inps is not None and step_0_outs is not None:
                cur_input_ints = step_0_inps[step_0_feats[:, 1] == sim_e]
                cur_output_ints = step_0_outs[step_0_feats[:, 1] == sim_e]
                if self.model_name[-1] != "n":
                    if self.step_size > 0:
                        stepped_ys.append(
                            cur_output_ints[cur_shift:] / cur_input_ints[:-cur_shift]
                        )
                    else:
                        stepped_ys.append(cur_output_ints / cur_input_ints)
                else:
                    summed_outs = cur_output_ints.unfold(0, cur_shift + 1, 1).sum(dim=1)
                    if self.meanint_style == "relative":
                        summed_outs = summed_outs / cur_input_ints[:-cur_shift]
                    stepped_ys.append(summed_outs)
        stepped_xs = torch.concatenate(stepped_xs, dim=0)
        if step_0_inps is not None and step_0_outs is not None:
            stepped_ys = torch.concatenate(stepped_ys, dim=0)

        return stepped_xs, stepped_ys

    def extract_features(self, ds: BaseSimDataset) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extract features during training/evaluation. Calls _extract_and_shift. The dataset is available so also shifted labels can be computed.

        Args:
            ds (BaseSimDataset): dataset to be shifted.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: the shifted features and labels.
        """
        step_0_feats, step_0_labels = super().extract_features(ds)
        other_feats = ds.get_per_sim_removed_data(
            remove_n=1 if self.model_name[-1] == "n" and self.use_proton_feats else 0, sim_order=step_0_feats[:, 1].unique_consecutive(),
        )
        return self._extract_and_shift(
            step_0_feats,
            other_feats["input_intensities"],
            other_feats["output_intensities"],
            mat_ids=other_feats["mat_ids"],
            mat_densities=other_feats["mat_densities"],
            mean_energies=other_feats["input_moments"][:, 0, 1, 0],
        )

    def extract_from_df(self, df: pd.DataFrame)-> torch.Tensor:
        """
        Given a dataframe at inference time containing the PDF statistical moments and additional inputs, extract the features so that they can be used by the model.
        Statistical moments and other inputs are available at each depth. The model performs predictions while seeing every input, but with shifted outputs.
        This class does not combine several models trained on different steps, although that is the final idea behind it.

        Args:
            df (pd.DataFrame): dataframe containing the 

        Returns:
            torch.Tensor: shifted features.
        """
        feats = super().extract_from_df(df)
        feats, _ = self._extract_and_shift(
            feats,
            mat_ids=df["mat_id"],
            mat_densities=df["density"],
            mean_energies=df["d_e_mean_input"],
        )
        return feats

    def predict(self, input: torch.Tensor, additional_inputs=None):
        """
        Overridden from BaseModel.
        Extract features from the PDF input and perform prediction through the model.
        Takes care of label normalization. Performed during surrogate testing but only in a dummy fashion to extract the statistical moments.

        Args:
            input (torch.Tensor): input PDFs.
            additional_inputs (Dict, optional): dictionary containing additional inputs required for the prediction.

        Returns:
            torch.Tensor: tensor with shape [N, 1] representing the output label.
        """
        out_pdf = additional_inputs["output_pdf"]
        output_mean, output_stds = mean_std_positions(out_pdf, self.secondary_bin_strat)
        return (
            additional_inputs["output_pdf"],
            torch.stack((output_mean, output_stds), dim=3),
            torch.ones((len(input), 1)),
        )
    
class WETMSRegressor(MultiStepHetRegressor):
    """
    WET-based multi-scale regressor. The model is trained implicitly on different step sizes. Spatial variables like the CT number are aggregated through
    sums of water equivalent thicknesses, so that the model can learn the relative decrease of intensity with varying wet rather than the relative decrease
    with fixed absolute depths. This leads to extraction of more data for training from the available datasets as well as more stable inference with "skips",
    which decrease the rate of accumulation of compounding errors.

    """
    def __init__(self, args: Namespace):
        super().__init__(args)
        self.max_step_size = self.step_size
        self.agg_mode = 'skip'
        self.wet_step = self.max_step_size

    def _extract_and_shift(
        self,
        step_0_feats: torch.Tensor,
        step_0_inps: torch.Tensor = None,
        step_0_outs: torch.Tensor = None,
        mat_ids: torch.Tensor = None,
        mat_densities: torch.Tensor = None,
        mean_energies: torch.Tensor = None,
        for_training: bool = True,
    ):
        """
        Overridden from MultiStepHetRegressor.
        For every shift from 0 to the maximum shift (i.e. self.max_step_size), data is extracted from the dataset and added to the trianing/evaluation features.
        The overridden method is called (see it for more details).

        Args:
            step_0_feats (torch.Tensor): features for a model if it had a step equal to 0 (i.e. the features of the regular HetIntensityRegressor).
            step_0_inps (torch.Tensor, optional): input intensities.
            step_0_outs (torch.Tensor, optional): output intensities. If provided together with the input intensities, the labels are also computed and returned.
            mat_ids (torch.Tensor, optional): material ids corresponding to their atomic composition. Required for WET computations.
            mat_densities (torch.Tensor, optional): material density.
            mean_energies (torch.Tensor, optional): mean energies of the input PDFS. Required for WET computations.

        Returns:
           Tuple[torch.Tensor, torch.Tensor]: tuple with new shifted features and labels. Labels are empty if intensities are not provided.
        """
        stepped_xs = []
        stepped_ys = []

        for i in range(self.max_step_size + 1):
            self.step_size = i
            cur_x, cur_y = super()._extract_and_shift(
                step_0_feats,
                step_0_inps,
                step_0_outs,
                mat_ids,
                mat_densities,
                mean_energies,
            )
            stepped_xs.append(cur_x)
            if step_0_inps is not None and step_0_outs is not None:
                stepped_ys.append(cur_y)

        stepped_xs = torch.concatenate(stepped_xs, dim=0)
        if step_0_inps is not None and step_0_outs is not None:
            stepped_ys = torch.concatenate(stepped_ys, dim=0)

        return stepped_xs, stepped_ys

    def predict_from_df(
        self,
        args: Namespace,
        df: pd.DataFrame,
        feat_cols: List[str],
        time_col: str,
        primary_intensity: int = None,
    ) -> np.ndarray:
        """
        Overridden from MultiStepHetRegressor.
        Performs prediction at inference time when a dataframe with all future features for a single simulation is provided.
        The predictions are handled sequentially from a depth of 0 up to self.max_step_size always using the same input statistical moments but varying
        output ones. Then, the prediction window is shifted for the next interval from self.max_step_size to 2*self.max_step_size. This procedure is repeated
        until all layers have been given an intensity prediction.
        This kind of regressor only implements the relative meanint style, as it is meant to exploit its efficient label representation without suffering a lot from
        compounding errors as in the more naive single step solution.
        
        Args:
            args (Namespace): object containing the run's arguments.
            df (pd.DataFrame): dataframe containing relevant features at all layers.
            feat_cols (List[str]): specify which columns represent features (unused).
            time_col (str): represent which column would represent time for the current simulation.
            primary_intensity (int, optional): simulated primary intensity.

        Returns:
            np.ndarray: dataframe column containing the absolute predicted intensity.
        """
        if primary_intensity is None:
            primary_intensity = self.norm_term_output.item()
        anchor_pos = 0
        anchor_val = 1.0
        self.step_size = 0
        wets = get_water_equivalent_thickness(
            torch.tensor(df["mat_id"]),
            torch.tensor(df["density"]),
            torch.tensor(df["d_e_mean_input"]),
        )

        ret = []
        for i in range(int(len(df) // self.max_step_size) + 1):
            upper_bound = min(len(df), anchor_pos + self.max_step_size)
            if upper_bound == anchor_pos:
                break
            cur_feats = HetIntensityRegressor.extract_from_df(
                self, df.iloc[anchor_pos:upper_bound]
            )
            cur_feats[:, 0] = np.cumsum(wets[anchor_pos:upper_bound])
            first_inps = cur_feats[0, 2:7].clone()
            cur_feats[:, 2:7] = first_inps

            cur_feats = self.normalize_p(cur_feats)
            pred = torch.tensor(self.model_predict(cur_feats))
            pred = int_compress(self.dilate_mode, pred, self.quantiler)
            pred = pred * anchor_val * primary_intensity
            anchor_val = pred[-1] / primary_intensity
            ret.append(pred)
            anchor_pos += self.max_step_size

        return torch.concatenate(ret, dim=0)

    def _get_metadata(self, args: Namespace) -> Dict:
        ret = super()._get_metadata(args)
        ret["step_size"] = self.max_step_size
        ret["max_step_size"] = self.max_step_size
        return ret


class WETMSSecondaryRegressor(WETMSRegressor):
    """
    Extension of the proton WETMSRegressor for neutron prediction.
    Multi-scale models are not required at inference. However this class is meant to exploit the multi-scale extraction of datapoint to inflate the dataset.

    """
    def __init__(self, args):
        super().__init__(args)
        self.agg_mode = 'sum'

    def extract_from_df(self, df: pd.DataFrame):
        wets = get_water_equivalent_thickness(
            torch.tensor(df["mat_id"]),
            torch.tensor(df["density"]),
            torch.tensor(df["d_e_mean_input"]),
        )
        feats = HetIntensityRegressor.extract_from_df(self, df)
        feats[:, 0] = wets
        if self.use_proton_feats:
            feats[:-1, 7:] = feats[1:, 3:7]
        return feats

    def predict_from_df(self, args, df, feat_cols, time_col, primary_intensity=None):
        return HetIntensityRegressor.predict_from_df(
            self, args, df, feat_cols, time_col, primary_intensity
        )

class WETMSSecondaryRegressor(WETMSRegressor):
    """
    Extension of the proton WETMSRegressor for neutron prediction.
    Multi-scale models are not required at inference. However this class is meant to exploit the multi-scale extraction of datapoint to inflate the dataset.

    """
    def __init__(self, args):
        super().__init__(args)
        self.agg_mode = 'sum'

    def extract_from_df(self, df: pd.DataFrame):
        wets = get_water_equivalent_thickness(
            torch.tensor(df["mat_id"]),
            torch.tensor(df["density"]),
            torch.tensor(df["d_e_mean_input"]),
        )
        feats = HetIntensityRegressor.extract_from_df(self, df)
        feats[:, 0] = wets
        if self.use_proton_feats:
            feats[:-1, 7:] = feats[1:, 3:7]
        return feats

    def predict_from_df(self, args, df, feat_cols, time_col, primary_intensity=None):
        return HetIntensityRegressor.predict_from_df(
            self, args, df, feat_cols, time_col, primary_intensity
        )
