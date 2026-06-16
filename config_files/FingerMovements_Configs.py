class Config(object):
    def __init__(self):
        # model configs
        self.input_channels = 28
        self.num_nodes = 28

        self.window_size = 5
        self.time_denpen_len = 10
        self.window_size_train = 5
        self.time_denpen_len_train = 10

        self.window_size_val = 5
        self.time_denpen_len_val = 10

        self.convo_time_length = 11
        # self.features_len = 18


        self.kernel_size = 3
        self.stride = 1

        self.hidden_channels = 128
        self.final_out_channels = 64
        #
        # self.hidden_channels = 96
        # self.final_out_channels = 64

        self.wavelet_aug = True
        self.random_aug = True



        self.num_classes = 2
        self.dropout = 0.1
        # self.features_len = 18

        # training configs
        self.num_epoch = 20

        # optimizer parameters
        self.beta1 = 0.9
        self.beta2 = 0.99
        self.lr = 1e-3
        self.weight_decay = 1e-3

        # data parameters
        self.drop_last = False
        self.batch_size = 64
        self.batch_size_test = 64

        self.Context_Cont = Context_Cont_configs()
        self.augmentation = augmentations()

        self.dimension_token = 128
        self.dimension_state = 64
        self.dimension_conv = 3
        self.expand = 4
        self.num_local_layers = 2
        self.num_global_layers = 2

        self.use_mpnn = 1

        self.max_hop = 6
        self.ran_num = 3
        self.repeat_sample = 1

        self.show_interval = 1
        self.mlp_hidden = 256

        self.decay_rate = 0.7

        self.mpnn_layer = 5
        self.top_k = 8
        self.epsilon = 50
        self.log_beta = 3.0
        self.supcon_weight = 0.1
        self.compare_weight = 0.0
        self.similarity_threshold = 0.3
        self.graph_mode = "none"
        self.edge_num = 8
        self.mpnn_message_scales = None
        self.similar_edge = 3
        self.random_edge = 8


class augmentations(object):
    def __init__(self):
        self.jitter_scale_ratio = 0.3
        self.jitter_ratio = 0.8
        self.max_seg = 2
        # self.wavelet_aug_coeffi = 0.3
        self.wavelet_aug_coeffi_weak = 0.003
        self.wavelet_aug_coeffi_strong = 0.008


class Context_Cont_configs(object):
    def __init__(self):
        self.temperature = 0.2
        self.use_cosine_similarity = True
