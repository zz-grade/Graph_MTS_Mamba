from config_files._uea_base import ConfigBase


class Config(ConfigBase):
    def __init__(self):
        super().__init__(
            dataset_name="RacketSports",
            num_nodes=6,
            raw_sequence_length=30,
            time_denpen_len=6,
            window_size=5,
            num_classes=4,
            batch_size=16,
            num_epoch=60,
        )
