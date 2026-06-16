from config_files._uea_base import ConfigBase


class Config(ConfigBase):
    def __init__(self):
        super().__init__(
            dataset_name="Heartbeat",
            num_nodes=61,
            raw_sequence_length=405,
            time_denpen_len=4,
            window_size=101,
            num_classes=2,
            batch_size=8,
            num_epoch=60,
        )
