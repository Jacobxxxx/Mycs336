import wandb
import time
import torch
import json
import pickle
import time
import argparse
import os
from tqdm import tqdm
from .Tokenizer.bpe_tokenizer_optimized import Tokenizer
from .Tokenizer.train_bpe_optimzed import train_bpe
import os
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
from .Optimizer.Adamw import Adamw
from .DataLoader.dataloader import Dataloader
from .Transformer.TransformerLM import TransformerLM
from .Transformer.TransformerLM_PostNorm import TransformerLM_PostNorm
from .Optimizer.CrossEntropy import CrossEntropy
from .Optimizer.CosineSchedule import CosineSchedule

parser = argparse.ArgumentParser()
parser.add_argument("--device", type=str, default="cuda")
parser.add_argument("--epochs", type=int, default=40)
parser.add_argument("--train_steps", type=int, default=2000)
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument('--postnorm', dest='prenorm', action='store_false', help="Use Post-layer normalization instead of Pre-layer normalization")
parser.set_defaults(prenorm=True)
args = parser.parse_args()

device = torch.device(args.device if torch.cuda.is_available() else "cpu")

epochs = args.epochs
train_steps = args.train_steps
batch_size = args.batch_size
# 获取当前脚本所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 获取项目根目录 (假设你的结构是 project/cs336_basics/final_train.py)
project_root = os.path.dirname(current_dir) 

# ✅ Linux/Windows 通用写法
train_data_abs_path = os.path.join(project_root, "data", "TinyStoriesV2-GPT4-train.txt")
valid_data_abs_path = os.path.join(project_root, "data", "TinyStoriesV2-GPT4-valid.txt")
# 打印出来检查一下
print(f"修正后的训练集路径: {train_data_abs_path}")
# 检查一下路径对不对（调试用）
print(f"训练集绝对路径: {train_data_abs_path}")

timestamp = time.strftime("%Y%m%d_%H%M%S")
wandb.login()
run = wandb.init(project="cs336_final_train", 
                 config = {
                "norm_type": "Pre-norm" if args.prenorm else "Post-norm", # 新增这一行
                # Experiment
                "experiment_name": f"tinystories_17M_{timestamp}",
                "total_tokens_processed": 327_680_000,
                
                # Data
                "train_data_path": train_data_abs_path,
                "valid_data_path": valid_data_abs_path,
                "vocab_path": "vocab.json",
                "merges_path": "merges.txt",

                # Model
                "vocab_size": 10000,
                "context_length": 256,
                "d_model": 512,
                "d_ff": 1344,
                "n_layers": 4,
                "n_heads": 16,
                "rope_theta": 10000.0,

                # Training
                "batch_size": batch_size, # Adjust based on your GPU memory
                # "learning_rate": 3e-5,
                #学习率退火相关参数
                "initial_lr": 3e-5,
                "max_learning_rate": 3e-5,
                "min_learning_rate": 1e-5,
                "lr_warmup_steps": 2000,
                "cosine_cycle_iters": 10000,

                #优化器相关参数
                "weight_decay": 0.1,
                "adam_beta1": 0.9,
                "adam_beta2": 0.95,
                "eps": 1e-8,

                #梯度裁剪
                "grad_clip": 1.0,

                #训练相关参数
                "epochs": epochs,
                "train_steps": train_steps,
                
                # Logging & Checkpointing
                "log_interval": 20,
                "val_interval": 20,
                "checkpoint_interval": 60,
                "checkpoint_dir": "checkpoints",
            }
            )
config = run.config




#device = torch.device(device if torch.cuda.is_available() else "cpu")
#data_path = config["train_data_path"]
#vocab_size = config["vocab_size"]
#  训练BPE分词器
#special_tokens = ["<|endoftext|>"]
#vocab, merges = train_bpe(data_path, vocab_size, special_tokens)
# print("已经训练好BPE分词器")

# 从 vocab.pkl 加载词汇表
# with open("vocab.pkl", "rb") as f:
#     # pickle.load 会自动恢复字典，并且值是 bytes 类型
#     vocab = pickle.load(f)

# 从 merges.pkl 加载合并规则
# with open("merges.pkl", "rb") as f:
#     # pickle.load 会自动恢复列表，并且元组里的元素是 bytes 类型
#     merges = pickle.load(f)
# special_tokens = ["<|endoftext|>"]  

# tokenizer = Tokenizer(vocab, merges, special_tokens)
# 加载训练数据
# with open(data_path, "r",encoding="utf-8") as f:
#     original_data = f.read()
# encode_ids = tokenizer.encode(original_data)
# encode_ids = torch.tensor(encode_ids, dtype=torch.long)
# print("数据加载完成")
    #直接导入编码后的数据
    #with open("encoded_ids_train.pkl", "rb") as f:
        #rain_encode_ids = pickle.load(f)
    #with open("encoded_ids_valid.pkl", "rb") as f:
        #valid_encode_ids = pickle.load(f)

# ==========================================
# 数据处理核心部分 (智能缓存 + 流式读取 + 进度条)
# ==========================================

# 1. 准备路径和参数
train_data_path = config["train_data_path"]
valid_data_path = config["valid_data_path"]
vocab_size = config["vocab_size"]
special_tokens = ["<|endoftext|>"]

# 定义缓存文件名
cache_vocab = "vocab.pkl"
cache_merges = "merges.pkl"
cache_train_ids = "encoded_ids_train.pkl"
cache_valid_ids = "encoded_ids_valid.pkl"

# 检查所有缓存文件是否都存在
files_exist = (os.path.exists(cache_vocab) and 
               os.path.exists(cache_merges) and 
               os.path.exists(cache_train_ids) and 
               os.path.exists(cache_valid_ids))

if files_exist:
    print("==================================================")
    print("【快取模式】发现已处理好的数据，正在直接加载...")
    print("==================================================")
    
    # 直接加载字典和 ID
    with open(cache_vocab, "rb") as f: vocab = pickle.load(f)
    with open(cache_merges, "rb") as f: merges = pickle.load(f)
    with open(cache_train_ids, "rb") as f: train_encode_ids = pickle.load(f)
    with open(cache_valid_ids, "rb") as f: valid_encode_ids = pickle.load(f)
    
    # 实例化分词器
    tokenizer = Tokenizer(vocab, merges, special_tokens)

else:
    print("==================================================")
    print("【训练模式】未发现完整缓存，开始执行 BPE 训练与流式编码...")
    print(f"正在使用你的自定义 train_bpe 处理: {train_data_path}")
    print("==================================================")

    # 2.1 训练 BPE
    print(">>> 正在训练 BPE (可能需要几分钟)...")
    vocab, merges = train_bpe(train_data_path, vocab_size, special_tokens)
    
    # 2.2 实例化分词器
    tokenizer = Tokenizer(vocab, merges, special_tokens)

    # --- 辅助函数：快速获取文件行数，为了进度条能显示 100% ---
    def get_file_lines(filepath):
        print(f"正在预扫描行数: {filepath} ...")
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            return sum(1 for _ in f)

    # 2.3 编码并保存训练集 (使用 encode_iterable + tqdm)
    print(f"正在读取并流式编码训练集: {train_data_path}")
    
    # 先获取总行数（如果文件特别巨大，觉得预扫描太慢，可以把 total=... 去掉）
    train_total_lines = get_file_lines(train_data_path) 
    
    with open(train_data_path, "r", encoding="utf-8") as f:
        # 核心修改：用 tqdm 包裹文件对象 f
        # desc: 进度条左边的文字
        # unit: 单位
        # total: 总行数
        train_encode_ids = list(tokenizer.encode_iterable(
            tqdm(f, desc="编码训练集", unit="lines", total=train_total_lines)
        ))
    
    print("正在保存 .pkl 缓存...")
    with open(cache_train_ids, "wb") as f:
        pickle.dump(train_encode_ids, f)
    print(f"训练集已保存至 {cache_train_ids} (Token数: {len(train_encode_ids)})")

    # 2.4 编码并保存验证集 (使用 encode_iterable + tqdm)
    print(f"正在读取并流式编码验证集: {valid_data_path}")
    
    valid_total_lines = get_file_lines(valid_data_path)

    with open(valid_data_path, "r", encoding="utf-8") as f:
        valid_encode_ids = list(tokenizer.encode_iterable(
            tqdm(f, desc="编码验证集", unit="lines", total=valid_total_lines)
        ))
    
    with open(cache_valid_ids, "wb") as f:
        pickle.dump(valid_encode_ids, f)
    print(f"验证集已保存至 {cache_valid_ids} (Token数: {len(valid_encode_ids)})")

# ... (前面的代码不变) ...

print("数据准备完成！")

# ==========================================
# 【新增诊断代码】检测真实词表大小
# ==========================================
# 1. 计算 vocab 字典的长度
real_vocab_len = len(vocab)

# 2. 扫描一遍训练数据，找出最大的 ID (这可能会花几秒钟，但为了不报错是值得的)
print("正在检查训练数据中的最大 ID，以防越界...")
max_train_id = max(train_encode_ids)
print(f"配置文件 vocab_size: {config['vocab_size']}")
print(f"Vocab 字典真实大小: {real_vocab_len}")
print(f"训练数据中最大 ID: {max_train_id}")

# 3. 决定最终的模型 vocab_size
# 必须比最大的 ID 大至少 1。比如最大 ID 是 9999，大小要是 10000。
# 如果最大 ID 是 10000，大小就得是 10001。
final_vocab_size = max(config["vocab_size"], real_vocab_len, max_train_id + 1)

if final_vocab_size > config["vocab_size"]:
    print(f"⚠️ 警告: 检测到潜在的越界风险！已自动将模型 vocab_size 从 {config['vocab_size']} 调整为 {final_vocab_size}")
else:
    print(f"✅ 数据检查通过，使用 vocab_size: {final_vocab_size}")

# ==========================================
# DataLoader 与 模型加载
# ==========================================

train_data_loader = Dataloader(train_encode_ids, config["batch_size"], config["context_length"], shuffle=True)
valid_data_loader = Dataloader(valid_encode_ids, config["batch_size"], config["context_length"], shuffle=True)

# 加载模型 (注意：这里把 vocab_size 改成了 final_vocab_size)
if args.prenorm:
    print(f"Initializing TransformerLM (Pre-Norm) with vocab_size={final_vocab_size}...")
    model = TransformerLM(
        config["d_model"], config["n_heads"], config["d_ff"], 
        config["context_length"], config["rope_theta"], config["n_layers"], 
        final_vocab_size,  # <--- 修改这里，使用动态计算的大小
        device
    ).to(device)
else:
    print(f"Initializing TransformerLM_PostNorm (Post-Norm) with vocab_size={final_vocab_size}...")
    model = TransformerLM_PostNorm(
        config["d_model"], config["n_heads"], config["d_ff"], 
        config["context_length"], config["rope_theta"], config["n_layers"], 
        final_vocab_size,  # <--- 修改这里
        device
    ).to(device)


# 加载优化器
lr_scheduler = CosineSchedule(config["max_learning_rate"], config["min_learning_rate"], config["lr_warmup_steps"], config["cosine_cycle_iters"]) # 学习率退火   
optimizer = Adamw(model.parameters(), config["initial_lr"], (config["adam_beta1"], config["adam_beta2"]), config["eps"], config["weight_decay"])
# 加载损失函数
loss_fn = CrossEntropy()
print("模型加载完成")
# 4. 训练循环
model.train()
global_step = 0  # 初始化全局步数
for epoch in range(config["epochs"]):
    # for step in range(len(train_data_loader)):
    # 学习率更新移到 step 循环内部
    # print("epoch",epoch)
    for step in range(args.train_steps):
        # 更新学习率
        new_lr = lr_scheduler(global_step)
        for param_group in optimizer.param_groups:
            param_group['lr'] = new_lr
        # print("epoch",epoch,"lr",new_lr)
        x,y = train_data_loader.get_train_batch_data()
# 强制转换为 long (int64)
        x = x.to(device, dtype=torch.long)
        y = y.to(device, dtype=torch.long)
# 检查输入 x 是否包含超出词表范围的 ID
        if (x >= config["vocab_size"]).any() or (x < 0).any():
            print("\n" + "!"*30)
            print(f"💀 抓到了！GPU Batch 中发现非法数据！")
            print(f"词表限制: 0 ~ {config['vocab_size']-1}")
            print(f"当前数据范围: {x.min().item()} ~ {x.max().item()}")
        
            # 找出具体的非法值
            bad_mask = (x >= config["vocab_size"]) | (x < 0)
            print(f"非法数值样本: {x[bad_mask]}")
            print("!"*30 + "\n")
            exit() # 强制退出，不让 CUDA 崩
    # ==========================


        logits = model(x)  # shape: (batch, seq, vocab_size)
        loss = loss_fn.forward(logits, y)
        # loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
        optimizer.zero_grad()
        loss.backward() 
        optimizer.step()
        global_step += 1 # 增加全局步数

        if step % 100 == 0:
            print(f"Epoch {epoch} Step {step} LR {new_lr:.6f} Loss: {loss.item()}")
    # print("训练完了")
    wandb.log({"epoch": epoch, "loss": loss.item()})
    # print("经过了wandblog")
    if (epoch+1) % config["val_interval"] == 0:
        model.eval()
        with torch.no_grad():
            for x, y in valid_data_loader.get_valid_batch_data_iter():
                x = x.to(device)
                y = y.to(device)
                logits = model(x)
                #   loss = loss_fn.forward(logits, y)
                # loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
                loss = loss_fn.forward(logits, y)
                wandb.log({"epoch": epoch, "loss": loss.item()})
    # print("经过验证集")
    if (epoch+1) % config["checkpoint_interval"] == 0:
        # torch.save(model.state_dict(), f"checkpoints/model_epoch_{epoch}.pth")
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            # 可以加上'loss': loss.item()等
        }, f"checkpoints/model_epoch_{epoch}_{timestamp}.pth")
        print(f"Checkpoint saved at epoch {epoch}")

torch.save(model.state_dict(), f"checkpoints/model_final_{timestamp}.pth")
print("Final checkpoint saved")

