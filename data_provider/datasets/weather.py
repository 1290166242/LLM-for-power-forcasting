import os

import pandas as pd


class WeatherDatasetAdapter:
    """
    Temporary Step-2 adapter for the existing weather.csv regression test.

    It intentionally contains only raw-file interpretation. Windowing, splitting,
    missing values, outliers and scaling are handled by shared V2 components.
    """

    name = "weather"

    def __init__(self, args):
        self.args = args

    def load(self):
        path = os.path.join(self.args.root_path, self.args.data_path)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Weather dataset not found: {path}")

        frame = pd.read_csv(path)
        date_col = self.args.date_col
        target = self.args.target

        if date_col not in frame.columns:
            raise KeyError(
                f"date column '{date_col}' not found in {self.args.data_path}. "
                f"Available columns: {list(frame.columns)}"
            )
        if target not in frame.columns:
            raise KeyError(
                f"target column '{target}' not found in {self.args.data_path}. "
                f"Available columns: {list(frame.columns)}"
            )

        frame = frame.copy()
        frame[date_col] = pd.to_datetime(frame[date_col])

        if self.args.sort_by_time:
            frame = frame.sort_values(date_col, kind="stable").reset_index(drop=True)
        if self.args.drop_duplicate_timestamps:
            frame = frame.drop_duplicates(subset=[date_col], keep="first").reset_index(drop=True)

        input_features = self._resolve_input_features(frame)

        # During Step 2 the old channel-wise models are still used. Therefore the
        # target must be present in the historical input so their target channel can
        # be selected. Step 3 will remove this model-side restriction.
        if target not in input_features:
            if self.args.include_target_history:
                input_features.append(target)
            else:
                raise ValueError(
                    f"Step 2 requires target '{target}' inside input_features when using legacy channel-wise models. "
                    "Set --include_target_history true or include the target explicitly."
                )

        non_numeric = [
            name for name in input_features
            if not pd.api.types.is_numeric_dtype(frame[name])
        ]
        if non_numeric:
            raise TypeError(
                f"Weather Step-2 numeric feature pipeline received non-numeric columns: {non_numeric}"
            )

        return frame, input_features

    def _resolve_input_features(self, frame):
        value = str(self.args.input_features).strip()
        if value.lower() == "all":
            return [name for name in frame.columns if name != self.args.date_col]

        names = [item.strip() for item in value.split(",") if item.strip()]
        if not names:
            raise ValueError("--input_features cannot be empty.")
        missing = [name for name in names if name not in frame.columns]
        if missing:
            raise KeyError(f"input_features not found in weather.csv: {missing}")
        return names
