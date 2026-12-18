out_dir = 'out-jarvis'
eval_interval = 250
eval_iters = 50
log_interval = 10

always_save_checkpoint = True

wandb_log = False
wandb_project = 'jarvis'
wandb_run_name = 'jarvis-50m-scratch'

dataset = 'jarvis'
gradient_accumulation_steps = 8
batch_size = 8
block_size = 512

# Custom Jarvis model (trained from scratch, not a GPT-2 fine-tune).
# ~51M parameters with vocab_size=50304.
init_from = 'scratch'
n_layer = 8
n_head = 8
n_embd = 512
dropout = 0.1
bias = False
vocab_size = 50304

learning_rate = 6e-4
max_iters = 4000
lr_decay_iters = 4000
min_lr = 6e-5
beta2 = 0.95
warmup_iters = 200
weight_decay = 0.1
grad_clip = 1.0

device = 'cuda'
dtype = 'bfloat16'
compile = False
