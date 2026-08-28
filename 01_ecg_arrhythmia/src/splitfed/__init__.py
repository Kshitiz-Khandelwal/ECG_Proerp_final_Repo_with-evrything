# SplitFed package for ECG Hybrid Arrhythmia Classification
# Implements SplitFedV1 (SFLv1) learning strategy adapted from:
# "SplitFed: When Federated Learning Meets Split Learning" (arXiv:2004.12088)
#
# Architecture:
#   CLIENT: EfficientNet first-half (early MBConv blocks) + handcrafted HRV features
#   SERVER: EfficientNet second-half + neural classifier head (3 classes)
#   FEDERATION: FedAvg on both client and server model weights after each global round
