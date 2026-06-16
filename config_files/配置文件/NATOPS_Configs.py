from config_files._uea_base import ConfigBase


class Config(ConfigBase):
    def __init__(self):
        super().__init__(
            dataset_name="NATOPS",
            num_nodes=24,
            raw_sequence_length=51,
            time_denpen_len=10,
            window_size=5,
            num_classes=6,
            batch_size=8,
            num_epoch=60,
        )
