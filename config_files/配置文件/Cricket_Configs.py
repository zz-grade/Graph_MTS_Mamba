from config_files._uea_base import ConfigBase


class Config(ConfigBase):
    def __init__(self):
        super().__init__(
            dataset_name="Cricket",
            num_nodes=6,
            raw_sequence_length=1197,
            time_denpen_len=13,
            window_size=92,
            num_classes=12,
            batch_size=32,
        )
