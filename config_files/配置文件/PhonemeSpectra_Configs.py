from config_files._uea_base import ConfigBase


class Config(ConfigBase):
    def __init__(self):
        super().__init__(
            dataset_name="PhonemeSpectra",
            num_nodes=11,
            raw_sequence_length=217,
            time_denpen_len=12,
            window_size=18,
            num_classes=39,
            batch_size=32,
        )
