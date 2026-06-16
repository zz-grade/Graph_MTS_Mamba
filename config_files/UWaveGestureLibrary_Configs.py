from config_files._uea_base import ConfigBase


class Config(ConfigBase):
    def __init__(self):
        super().__init__(
            dataset_name="UWaveGestureLibrary",
            num_nodes=3,
            raw_sequence_length=315,
            time_denpen_len=2,
            window_size=157,
            num_classes=8,
            batch_size=16,
            num_epoch=60,
        )
