rlaunch --gpu=8 --memory=1600000 --cpu=128 \
--namespace=ailab-sys \
--charged-group=kj_gpu --private-machine=group \
--mount=gpfs://gpfs1/ailab-sys/shipengcheng:/mnt/shared-storage-user/ailab-sys/shipengcheng \
--mount=gpfs://gpfs1/zoutong/jiaopenglong:/mnt/shared-storage-user/zoutong/jiaopenglong \
--mount=gpfs://gpfs1/ailab-sys/jiaopenglong:/mnt/shared-storage-user/ailab-sys/jiaopenglong \
--image=registry.h.pjlab.org.cn/ailab/pytorch:2.1.0-cu11.8.0-py3.10-ubuntu22.04 \
-d -- bash -c "sleep inf"
