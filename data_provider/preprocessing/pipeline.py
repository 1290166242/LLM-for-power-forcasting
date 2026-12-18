import os
import pickle

from data_provider.preprocessing.missing import MissingValueProcessor
from data_provider.preprocessing.outlier import OutlierProcessor
from data_provider.preprocessing.scalers import TargetAwareScaler


class PreprocessingPipeline:
    def __init__(self, feature_names, target_name, missing_method="none",
                 outlier_method="none", outlier_lower_quantile=0.001,
                 outlier_upper_quantile=0.999, outlier_iqr_factor=3.0,
                 outlier_zscore_limit=5.0, input_scaler="standard",
                 target_scaler="standard", target_capacity=None):
        self.feature_names = list(feature_names)
        self.target_name = target_name
        self.missing = MissingValueProcessor(missing_method)
        self.outlier = OutlierProcessor(
            method=outlier_method,
            lower_quantile=outlier_lower_quantile,
            upper_quantile=outlier_upper_quantile,
            iqr_factor=outlier_iqr_factor,
            zscore_limit=outlier_zscore_limit,
        )
        self.scaler = TargetAwareScaler(
            feature_names=self.feature_names,
            target_name=target_name,
            input_scaler=input_scaler,
            target_scaler=target_scaler,
            target_capacity=target_capacity,
        )
        self.fitted = False

    @property
    def target_index(self):
        return self.scaler.target_index

    def fit(self, train_frame, target_valid_mask=None):
        stage1 = self.missing.fit(train_frame).transform(train_frame)
        stage2 = self.outlier.fit(stage1).transform(stage1)
        self.scaler.fit(stage2, target_valid_mask=target_valid_mask)
        self.fitted = True
        return self

    def transform(self, frame):
        if not self.fitted:
            raise RuntimeError("PreprocessingPipeline must be fitted before transform().")
        stage1 = self.missing.transform(frame)
        stage2 = self.outlier.transform(stage1)
        return self.scaler.transform(stage2)

    def inverse_target(self, values):
        return self.scaler.inverse_target(values)

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as file:
            pickle.dump(self, file)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as file:
            obj = pickle.load(file)
        if not isinstance(obj, cls):
            raise TypeError(f"Artifact at {path} is not a PreprocessingPipeline.")
        return obj

    def describe(self):
        return {
            "missing": self.missing.describe(),
            "outlier": self.outlier.describe(),
            "scaling": self.scaler.describe(),
        }
