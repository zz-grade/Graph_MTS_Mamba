# Frozen 271 full interaction on forecasting and imputation

The design source is `design/271-classification-interaction8` at `bc5de9f34cca5538dc8679cb6d4c60bb87238c21`. The transfer uses its exact model, scan, graph observation, and CUDA reference check. The recurrent write uses tanh(e + r + e*r). The graph branch writes into the backbone input embedding.

The queue contains 60 runs at seed 2021. ETTh1, ETTh2, ETTm1, ETTm2, Weather and Electricity are paired across LRU, Mamba2, Mamba3, LinOSS-IM and LrcSSM. Forecasting uses a 96-step horizon with a 96-step input. Imputation uses 96-step windows with 25% missing entries. Each task freezes its matching best Pure backbone and head. Only the graph branch trains. Validation MSE selects the checkpoint. The ETTh2 graph is the design manifest. The other five reuse the TRAIN-derived transfer manifests.

One JSON file per verified dataset, task and backbone records validation and test MSE and MAE comparisons to the archived memory arm, Pure MSE, model hashes and mask counts. Additive and product comparisons are included where the earlier runs completed. Negative MSE changes indicate lower error. Results are single-seed.
