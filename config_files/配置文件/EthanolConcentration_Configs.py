from config_files._uea_base import ConfigBase


class Config(ConfigBase):
    def __init__(self):
        super().__init__(
            dataset_name="EthanolConcentration",
            num_nodes=3,
            raw_sequence_length=1751,
            time_denpen_len=14,
            window_size=125,
            num_classes=4,
            batch_size=16,
            num_epoch=60,
        )
