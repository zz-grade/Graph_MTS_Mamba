from config_files._uea_base import ConfigBase


class Config(ConfigBase):
    def __init__(self):
        super().__init__(
            dataset_name="ERing",
            num_nodes=4,
            raw_sequence_length=65,
            time_denpen_len=8,
            window_size=8,
            num_classes=6,
            batch_size=8,
            num_epoch=80,
        )
