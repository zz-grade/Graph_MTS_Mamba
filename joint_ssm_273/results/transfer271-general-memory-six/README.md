# General 271 relation memory on forecasting and imputation

The experiment uses the shared [RelationMemory implementation](../../general_memory271) from commit `538f90b5634853b8f9ec18f5f4cb573bd5540ab1`. Each dataset, task and backbone uses its own archived Pure checkpoint, with the complete native backbone, embedding and task head frozen in evaluation mode. Only the attached relation-memory and input writeback parameters train. The implementation differentiates through valid positions and uses the actual observation mask on imputation.

There are 60 single-seed pairs (2021): ETTh1, ETTh2, ETTm1, ETTm2, Weather and Electricity × LRU, Mamba2, Mamba3, LinOSS-IM and LrcSSM × forecasting and imputation. Forecast uses 96 observed and 96 target steps. Imputation uses 96-step windows and a 25% held-out mask with fixed validation and test masks. The graph manifests and data splits are shared with the previous experiment. The five extension graphs use the previously recorded TRAIN-only construction.

AdamW, learning rate 0.001, weight decay 0.01, at most 30 epochs, patience 10 using validation MSE. Paired reports include validation and test MSE, MAE, weight fingerprints, and the same-checkpoint Pure, original memory and full-interaction baselines.
