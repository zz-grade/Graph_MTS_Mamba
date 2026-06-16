from config_files._uea_base import ConfigBase


class Config(ConfigBase):
    def __init__(self):
        super().__init__(
            dataset_name="HandMovementDirection",
            num_nodes=10,
            raw_sequence_length=400,
            time_denpen_len=10,
            window_size=40,
            num_classes=4,
            batch_size=16,
            num_epoch=60,
        )
