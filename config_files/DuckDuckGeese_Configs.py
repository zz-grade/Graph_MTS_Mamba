class Config(object):
    def __init__(self):
        self.input_channels = 1345
        self.num_nodes = 1345

        # 1345 nodes is very large, so keep only 1 temporal slice to avoid OOM.
        self.time_denpen_len = 5
        self.window_size = 54
        self.time_denpen_len_train = 1
        self.window_size_train = 270
        self.time_denpen_len_val = 1
        self.window_size_val = 270

        self.convo_time_length = 5
        self.kernel_size = 4
        self.stride = 1

        self.hidden_channels = 64
        self.final_out_channels = 64
        self.dimension_token = 64
        self.dimension_state = 64
        self.dimension_conv = 4
        self.expand = 2
        self.num_local_layers = 1
        self.num_global_layers = 1

        self.num_classes = 5
        self.dropout = 0.2
        self.num_epoch = 30

        self.beta1 = 0.9
        self.beta2 = 0.99
        self.lr = 3e-4
        self.weight_decay = 3e-4

        self.drop_last = False
        self.batch_size = 1
        self.batch_size_test = 1

        self.wavelet_aug = True
        self.random_aug = True
        self.Context_Cont = Context_Cont_configs()
        self.augmentation = augmentations()

        self.use_mpnn = 1
        self.mpnn_layer = 5
        self.max_hop = 4
        self.ran_num = 3
        self.repeat_sample = 1
        self.sample_num = 1
        self.show_interval = 1
        self.decay_rate = 0.7

        self.mlp_hidden = 256
        self.top_k = 8
        self.edge_num = 8
        self.similar_edge = 3
        self.random_edge = 4
        self.num_anchors = 8
        self.epsilon = 100
        self.log_beta = 3.0
        self.supcon_weight = 0.1
        self.compare_weight = 0.1
        self.similarity_threshold = 0.3
        self.graph_mode = "true"
        self.mpnn_message_scales = None


class augmentations(object):
    def __init__(self):
        self.jitter_scale_ratio = 0.3
        self.jitter_ratio = 0.8
        self.max_seg = 2
        self.wavelet_aug_coeffi_weak = 0.003
        self.wavelet_aug_coeffi_strong = 0.008


class Context_Cont_configs(object):
    def __init__(self):
        self.temperature = 0.2
        self.use_cosine_similarity = True