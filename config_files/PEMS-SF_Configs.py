from config_files._uea_base import ConfigBase


class Config(ConfigBase):
    def __init__(self):
        super().__init__(
            dataset_name="PEMS-SF",
            num_nodes=963,
            raw_sequence_length=144,
            time_denpen_len=1,
            window_size=144,
            num_classes=7,
            batch_size=1,
            num_epoch=40,
            hidden_channels=32,
            dimension_token=32,
        )
