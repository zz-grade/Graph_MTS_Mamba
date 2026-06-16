from config_files._uea_base import ConfigBase


class Config(ConfigBase):
    def __init__(self):
        super().__init__(
            dataset_name="Epilepsy",
            num_nodes=3,
            raw_sequence_length=206,
            time_denpen_len=2,
            window_size=103,
            num_classes=4,
            batch_size=16,
            num_epoch=60,
        )
