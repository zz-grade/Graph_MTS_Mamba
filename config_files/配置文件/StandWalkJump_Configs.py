from config_files._uea_base import ConfigBase


class Config(ConfigBase):
    def __init__(self):
        super().__init__(
            dataset_name="StandWalkJump",
            num_nodes=4,
            raw_sequence_length=2500,
            time_denpen_len=10,
            window_size=250,
            num_classes=3,
            batch_size=4,
            num_epoch=100,
        )
