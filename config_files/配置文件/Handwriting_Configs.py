from config_files._uea_base import ConfigBase


class Config(ConfigBase):
    def __init__(self):
        super().__init__(
            dataset_name="Handwriting",
            num_nodes=3,
            raw_sequence_length=152,
            time_denpen_len=19,
            window_size=8,
            num_classes=26,
            batch_size=32,
            num_epoch=60,
        )
