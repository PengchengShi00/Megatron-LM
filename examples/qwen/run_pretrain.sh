
# pkill -9 python || true
# pkill -9 sglang || true
# ray stop --force || true
# pkill -9 ray || true
# pkill -9 redis || true
# pkill -9 -f 'examples/qwen/run_pretrain.sh'

# sleep 2

# 环境配置
source /mnt/shared-storage-user/ailab-sys/shipengcheng/miniconda3/envs/llm-torch2.4-flash2.6.3/bin/activate 

# apt install tmux
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PATH=/usr/local/nvidia/bin:$PATH 
export LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/local/cuda-12.8/lib64:$LD_LIBRARY_PATH


cd /mnt/shared-storage-user/ailab-sys/shipengcheng/develop/Megatron-LM

TOKENIZER_MODEL=/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3-8B-Base/snapshots/49e3418fbbbca6ecbdf9608b4d22e5a407081db4
VOCAB_FILE=/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3-8B-Base/snapshots/49e3418fbbbca6ecbdf9608b4d22e5a407081db4/vocab.json
DATA_PATH="/mnt/shared-storage-user/ailab-sys/shipengcheng/Datasets/c4/group0/data_text_document"


TP=2
PP=1
MBS=1
GBS=2048
TRAIN_ITERS=5000

SEQ_LENGTH=4096
MAX_POSITION_EMBEDDINGS=40960

PROC_PER_NODE=8
NODE_COUNT=1


MASTER_PORT=6000
MASTER_ADDR=localhost
NODE_RANK=0
DISTRIBUTED_ARGS="
    --nproc_per_node $PROC_PER_NODE \
    --nnodes $NODE_COUNT \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT \
"

OPTIMIZE_ARGS="
    --use-flash-attn \
    --use-rotary-position-embeddings \
    --no-masked-softmax-fusion \
    --use-distributed-optimizer \
    --overlap-grad-reduce \
    --overlap-param-gather
"

TRAIN_ARGS="
    --micro-batch-size ${MBS} \
    --global-batch-size ${GBS} \
    --lr 1e-5 \
    --lr-decay-style cosine \
    --min-lr 1.e-6 \
    --weight-decay 1e-2 \
    --lr-warmup-fraction 0.02 \
    --attention-dropout 0.0 \
    --init-method-std 0.01 \
    --hidden-dropout 0.0 \
    --clip-grad 1.0 \
    --adam-beta1 0.9 \
    --adam-beta2 0.95 \
    --seed 42 \
    --bf16 \
    --train-iters ${TRAIN_ITERS} \
    --seq-length ${SEQ_LENGTH} \
    --norm-epsilon 1e-6 \
"

MODEL_PARALLEL_ARGS="
    --tensor-model-parallel-size ${TP} \
    --pipeline-model-parallel-size ${PP} \
"

GPT_ARGS="
    --use-mcore-models \
    --spec qwen3_spec layer_spec \
    --qk-layernorm \
    --tokenizer-model $TOKENIZER_MODEL \
    --max-position-embeddings ${MAX_POSITION_EMBEDDINGS} \
    --vocab-file $VOCAB_FILE \
    --num-layers 36 \
    --hidden-size 4096 \
    --ffn-hidden-size 12288 \
    --num-attention-heads 32 \
    --tokenizer-type HuggingFaceTokenizer \
    --make-vocab-size-divisible-by 1 \
    --padded-vocab-size 151936 \
    --rotary-base 1000000 \
    --untie-embeddings-and-output-weights \
    --disable-bias-linear \
    --position-embedding-type rope \
    --normalization RMSNorm \
    --swiglu \
    --attention-softmax-in-fp32 \
    --no-gradient-accumulation-fusion \
    --group-query-attention \
    --num-query-groups 8 \
    --cross-entropy-loss-fusion \
    --no-persist-layer-norm \
"

DATA_ARGS="
    --data-path $DATA_PATH \
    --split 100,0,0
"

OUTPUT_ARGS="
    --log-interval 1 \
    --eval-interval 500 \
    --eval-iters 50 \
    --no-load-optim \
    --no-load-rng \
"

torchrun $DISTRIBUTED_ARGS pretrain_gpt.py \
    $GPT_ARGS \
    $DATA_ARGS \
    $OUTPUT_ARGS \
    $OPTIMIZE_ARGS \
    $TRAIN_ARGS \
    $MODEL_PARALLEL_ARGS \
    --distributed-backend nccl
