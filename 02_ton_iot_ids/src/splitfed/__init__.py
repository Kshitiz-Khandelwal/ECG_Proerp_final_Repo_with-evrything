# SplitFed package for TON-IoT Network Intrusion Detection
# Implements SplitFedV1 (SFLv1) for tabular IoT traffic feature vectors.
#
# Architecture:
#   CLIENT : TONIoT_ClientModel (MLP first half with skip connection, 33 features → 64-dim split)
#   SERVER : TONIoT_ServerModel (MLP second half → num_classes logits)
#   FEDERATION: FedAvg on both client and server model weights after each global round
