from config_files._uea_base import ConfigBase


class Config(ConfigBase):
    def __init__(self):
        super().__init__(
            dataset_name="InsectWingbeat",
            num_nodes=200,
            raw_sequence_length=78,
            time_denpen_len=2,
            window_size=39,
            num_classes=10,
            batch_size=4,
            num_epoch=30,
        )
