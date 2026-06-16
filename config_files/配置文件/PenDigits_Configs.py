from config_files._uea_base import ConfigBase


class Config(ConfigBase):
    def __init__(self):
        super().__init__(
            dataset_name="PenDigits",
            num_nodes=2,
            raw_sequence_length=8,
            time_denpen_len=4,
            window_size=2,
            num_classes=10,
            batch_size=128,
            num_epoch=30,
        )
