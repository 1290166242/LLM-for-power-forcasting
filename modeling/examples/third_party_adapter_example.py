"""
Template only. Copy this adapter when a third-party/pretrained model has a
special forward signature that cannot use direct/encoder_decoder.
"""
from modeling.adapters import BaseForecastAdapter


class MyThirdPartyAdapter(BaseForecastAdapter):
    adapter_name = "my_third_party"

    def forward(self, batch):
        # raw = self.backbone(
        #     past_values=batch["x"],
        #     time_features=batch["x_mark"],
        # )
        # return self._normalize_prediction(raw, batch)
        raise NotImplementedError
