from config_files._uea_base import ConfigBase


class Config(ConfigBase):
    def __init__(self):
        super().__init__(
            dataset_name="JapaneseVowels",
            num_nodes=12,
            raw_sequence_length=29,
            time_denpen_len=7,
            window_size=4,
            num_classes=9,
            batch_size=32,
            num_epoch=60,
        )
