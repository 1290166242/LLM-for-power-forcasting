from torch.utils.data import DataLoader

from data_provider.data_module import ForecastDataModule
from data_provider.datasets.weather import WeatherDatasetAdapter
from data_provider.datasets.sdwpf import SDWPFDatasetAdapter
from data_provider.data_loader import (
    Dataset_ETT_hour,
    Dataset_ETT_minute,
    Dataset_Custom,
    Dataset_Pred,
    Dataset_Solar,
)


V2_DATASET_REGISTRY = {
    "weather": WeatherDatasetAdapter,
    "sdwpf": SDWPFDatasetAdapter,
}

LEGACY_DATASET_REGISTRY = {
    "ETTh1": Dataset_ETT_hour,
    "ETTh2": Dataset_ETT_hour,
    "ETTm1": Dataset_ETT_minute,
    "ETTm2": Dataset_ETT_minute,
    "custom": Dataset_Custom,
    "custom_legacy": Dataset_Custom,
    "Solar": Dataset_Solar,
}


def register_v2_dataset(name, adapter_cls):
    if name in V2_DATASET_REGISTRY or name in LEGACY_DATASET_REGISTRY:
        raise KeyError(f"Dataset name '{name}' is already registered.")
    V2_DATASET_REGISTRY[name] = adapter_cls


def build_data_module(args):
    if args.data in V2_DATASET_REGISTRY:
        return ForecastDataModule(args, V2_DATASET_REGISTRY[args.data])
    if args.data in LEGACY_DATASET_REGISTRY:
        return LegacyDataModule(args)
    available = sorted(list(V2_DATASET_REGISTRY) + list(LEGACY_DATASET_REGISTRY))
    raise KeyError(f"Unknown dataset '{args.data}'. Available: {available}")


class LegacyDataModule:
    """Compatibility wrapper so old datasets can still run during migration."""

    api_version = "legacy"

    def __init__(self, args):
        self.args = args

    def get_loader(self, flag):
        if flag == "pred":
            Data = Dataset_Pred
        else:
            Data = LEGACY_DATASET_REGISTRY[self.args.data]

        timeenc = 0 if self.args.embed != "timeF" else 1
        if flag == "train":
            shuffle = True
            drop_last = True
            batch_size = self.args.batch_size
        elif flag in {"val", "test"}:
            shuffle = False
            drop_last = False
            batch_size = self.args.batch_size
        elif flag == "pred":
            shuffle = False
            drop_last = False
            batch_size = 1
        else:
            raise ValueError(f"Unsupported flag: {flag}")

        dataset = Data(
            root_path=self.args.root_path,
            data_path=self.args.data_path,
            flag=flag,
            size=[self.args.seq_len, self.args.label_len, self.args.pred_len],
            features=self.args.features,
            target=self.args.target,
            timeenc=timeenc,
            freq=self.args.freq,
        )
        n_feature = self._infer_feature_count(dataset)
        info = {
            "api_version": self.api_version,
            "num_features": n_feature,
            "output_dim": None,
            "target_name": self.args.target,
            "target_index": -1 if self.args.features == "MS" else None,
        }
        print(f"{flag}: {len(dataset)} samples | api=legacy")
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=self.args.num_workers,
            drop_last=drop_last,
        )
        return dataset, loader, info

    @staticmethod
    def _infer_feature_count(dataset):
        if hasattr(dataset, "n_feature"):
            return int(dataset.n_feature)
        if hasattr(dataset, "data_x") and len(dataset.data_x.shape) >= 2:
            return int(dataset.data_x.shape[-1])
        return None

    def inverse_target(self, values):
        # Legacy metrics remain in their previous normalized space during migration.
        return values


# Compatibility function for any external code still importing data_provider().
def data_provider(args, flag):
    module = build_data_module(args)
    dataset, loader, info = module.get_loader(flag)
    return dataset, loader, info.get("num_features")
