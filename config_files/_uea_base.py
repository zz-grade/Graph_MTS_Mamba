class ConfigBase(object):
    """Shared defaults for fixed-length UEA multivariate datasets."""

    def __init__(
        self,
        dataset_name,
        num_nodes,
        raw_sequence_length,
        time_denpen_len,
        window_size,
        num_classes,
        batch_size,
        num_epoch=40,
        lr=5e-4,
        hidden_channels=64,
        dimension_token=64,
        dropout=0.1,
    ):
        sequence_length = raw_sequence_length - raw_sequence_length % 2
        assert time_denpen_len * window_size == sequence_length

        self.dataset_name = dataset_name
        self.raw_sequence_length = raw_sequence_length
        self.sequence_length = sequence_length

        self.input_channels = num_nodes
        self.num_nodes = num_nodes

        self.time_denpen_len = time_denpen_len
        self.window_size = window_size
        self.time_denpen_len_train = time_denpen_len
        self.window_size_train = window_size
        self.time_denpen_len_val = time_denpen_len
        self.window_size_val = window_size

        # With kernel_size=4, the current CNN preserves time_denpen_len.
        self.kernel_size = 4
        self.stride = 1
        self.convo_time_length = time_denpen_len

        self.hidden_channels = hidden_channels
        self.final_out_channels = 64
        self.dimension_token = dimension_token
        self.dimension_state = 64
        self.dimension_conv = 4
        self.expand = 2
        self.num_local_layers = 1
        self.num_global_layers = 1

        self.num_classes = num_classes
        self.dropout = dropout

        self.num_epoch = num_epoch
        self.beta1 = 0.9
        self.beta2 = 0.99
        self.lr = lr
        self.weight_decay = 3e-4

        self.drop_last = False
        self.batch_size = batch_size
        self.batch_size_test = batch_size

        self.wavelet_aug = True
        self.random_aug = True
        self.Context_Cont = ContextContConfig()
        self.augmentation = AugmentationConfig()

        self.use_mpnn = 1
        self.mpnn_layer = 1
        self.max_hop = 6
        self.ran_num = 3
        self.repeat_sample = 1
        self.sample_num = 1

        self.show_interval = 1
        self.decay_rate = 0.7
        self.mlp_hidden = dimension_token * 4

        total_nodes = num_nodes * time_denpen_len
        max_neighbors = max(1, total_nodes - 1)
        self.top_k = min(8, max_neighbors)
        self.edge_num = min(8, max_neighbors)
        self.similar_edge = min(3, max_neighbors)
        self.random_edge = min(8, max_neighbors)
        self.num_anchors = min(8, num_nodes)

        self.epsilon = 20
        self.log_beta = 3.0
        self.supcon_weight = 0.3
        self.supcon_temperature = 0.2
        self.compare_weight = 0.1
        self.similarity_threshold = 0.3
        self.similarity_threshold_temperature = 0.1
        self.graph_mode = "true"
        self.mpnn_message_scales = None


class AugmentationConfig(object):
    def __init__(self):
        self.jitter_scale_ratio = 0.3
        self.jitter_ratio = 0.8
        self.max_seg = 2
        self.wavelet_aug_coeffi_weak = 0.003
        self.wavelet_aug_coeffi_strong = 0.008


class ContextContConfig(object):
    def __init__(self):
        self.temperature = 0.2
        self.use_cosine_similarity = True
