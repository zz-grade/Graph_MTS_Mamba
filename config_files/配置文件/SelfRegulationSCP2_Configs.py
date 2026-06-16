from config_files._uea_base import ConfigBase


class Config(ConfigBase):
    def __init__(self):
        super().__init__(
            dataset_name="SelfRegulationSCP2",
            num_nodes=7,
            raw_sequence_length=1152,
            time_denpen_len=12,
            window_size=96,
            num_classes=2,
            batch_size=8,
            num_epoch=60,
        )
