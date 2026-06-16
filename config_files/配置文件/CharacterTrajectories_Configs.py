from config_files._uea_base import ConfigBase


class Config(ConfigBase):
    def __init__(self):
        super().__init__(
            dataset_name="CharacterTrajectories",
            num_nodes=3,
            raw_sequence_length=182,
            time_denpen_len=14,
            window_size=13,
            num_classes=20,
            batch_size=64,
        )
