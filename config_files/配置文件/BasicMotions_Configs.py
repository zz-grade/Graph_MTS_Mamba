from config_files._uea_base import ConfigBase


class Config(ConfigBase):
    def __init__(self):
        super().__init__(
            dataset_name="BasicMotions",
            num_nodes=6,
            raw_sequence_length=100,
            time_denpen_len=10,
            window_size=10,
            num_classes=4,
            batch_size=16,
            num_epoch=60,
        )
