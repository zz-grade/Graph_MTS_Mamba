from config_files._uea_base import ConfigBase


class Config(ConfigBase):
    def __init__(self):
        super().__init__(
            dataset_name="EigenWorms",
            num_nodes=6,
            raw_sequence_length=17984,
            time_denpen_len=16,
            window_size=1124,
            num_classes=5,
            batch_size=8,
            num_epoch=60,
        )
