#环境配置与导入
import torch
import torch.nn as nn
import numpy as np
import wave
import math
import os
import warnings
import random
import time
import json
from collections import defaultdict
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
warnings.filterwarnings('ignore')
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")#优先GPU
torch.set_default_tensor_type(torch.cuda.FloatTensor if torch.cuda.is_available() else torch.FloatTensor)
# ====================== 核心组件定义 ======================
#音频特征提取器
#目标采样率16000kzh,梅尔滤波器40个（维度），最大音频长度800，统一方便训练
class AudioFeatureExtractor:
    def __init__(self, sample_rate=16000, n_mels=40, max_audio_len=800):
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.max_audio_len = max_audio_len
        self.frame_size = 512 #短时傅里叶帧大小
        self.hop_size = 160
        self.preemphasis = 0.97 # 预加重参数
        self.mel_filter_banks = self._create_mel_filter_banks().to(DEVICE) # 梅尔滤波器，线性谱转为梅尔频谱
    # 构建梅尔滤波器（线性频率->梅尔频率，三角滤波器，返回张量格式滤波器组）
    def _create_mel_filter_banks(self):
        min_freq = 0.0 # 最小频率
        max_freq = self.sample_rate // 2
        mel_min = 2595 * math.log10(1 + min_freq / 700) # 线性频率转梅尔频率
        mel_max = 2595 * math.log10(1 + max_freq / 700)
        mel_points = np.linspace(mel_min, mel_max, self.n_mels + 2) # 梅尔采样点反向转换为线性频率点，梅尔频率范围
        freq_points = 700 * (10 ** (mel_points / 2595) - 1)
        filter_banks = [] # 存储梅尔滤波器权重
        for i in range(self.n_mels): # 构建三角滤波器
            start_freq = freq_points[i]
            center_freq = freq_points[i + 1]
            end_freq = freq_points[i + 2]
            start_bin = int(round(start_freq * self.frame_size / self.sample_rate)) # 转换为FFT bin索引
            center_bin = int(round(center_freq * self.frame_size / self.sample_rate))
            end_bin = int(round(end_freq * self.frame_size / self.sample_rate))
            filter_bank = np.zeros(self.frame_size // 2 + 1)
            if center_bin > start_bin:
                filter_bank[start_bin:center_bin] = np.linspace(0, 1, center_bin - start_bin)
            if end_bin > center_bin:
                filter_bank[center_bin:end_bin] = np.linspace(1, 0, end_bin - center_bin)
            filter_banks.append(filter_bank)
        return torch.FloatTensor(np.array(filter_banks))
    # 音频重采样
    # 原始采样率->目标采样率
    def _resample_audio(self, signal, original_rate):
        if original_rate == self.sample_rate:
            return signal
        target_length = int(len(signal) * self.sample_rate / original_rate) # 目标长度
        indices = np.linspace(0, len(signal) - 1, target_length, endpoint=True) # 索引值
        indices_floor = np.floor(indices).astype(int) # 向下取整，索引
        indices_ceil = np.clip(np.ceil(indices).astype(int), 0, len(signal) - 1) # 向上取整，索引
        weights = indices - indices_floor
        resampled = (1 - weights) * signal[indices_floor] + weights * signal[indices_ceil]
        return resampled.astype(np.int16) # 转为16位整型
    # 去除静音
    def _remove_silence(self, signal, threshold=0.01):
        energy = np.abs(signal) / 32768.0 # 计算信号的能量
        non_silence_idx = np.where(energy > threshold)[0] # 获取非静音的索引
        if len(non_silence_idx) == 0:
            return signal
        return signal[non_silence_idx[0]:non_silence_idx[-1]]
    # 短时傅里叶变换
    # 时域音频信号->频域频谱
    def _stft(self, signal):
        if len(signal) < self.frame_size: # 帧长度小于帧大小，零填充，确保构成一帧
            signal = np.pad(signal, (0, self.frame_size - len(signal)), mode='constant') # 填充信号，使其长度为frame_size
        n_frames = 1 + (len(signal) - self.frame_size) // self.hop_size
        window = np.hanning(self.frame_size) # 汉宁窗，减少频谱泄露
        stft_result = np.zeros((self.frame_size // 2 + 1, n_frames), dtype=np.complex64)
        for i in range(n_frames): # 对每一帧进行短时傅里叶变换
            start = i * self.hop_size
            end = start + self.frame_size
            frame = signal[start:end]
            if len(frame) < self.frame_size:
                frame = np.pad(frame, (0, self.frame_size - len(frame)), mode='constant')
            frame = frame * window #减少频谱泄露
            fft = np.fft.fft(frame)
            stft_result[:, i] = fft[:self.frame_size // 2 + 1]
        return stft_result
    #音频转特征
    # 音频文件->梅尔频谱特征
    def audio2feature(self, audio_path):
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"音频文件未找到: {audio_path}")
        with wave.open(audio_path, 'r') as wav_file:
            n_channels = wav_file.getnchannels() # 声道数
            sample_width = wav_file.getsampwidth() # 采样宽度
            original_rate = wav_file.getframerate() # 采样率
            n_frames = wav_file.getnframes() # 帧数
            audio_data = wav_file.readframes(n_frames)
        # 判断是否16位
        if sample_width != 2:
            raise ValueError(f"仅支持16位WAV文件，当前位深度: {sample_width}")
        # 二进制->numpy
        signal = np.frombuffer(audio_data, dtype=np.int16)
        # 如多声道则转为单
        if n_channels > 1:
            try:
                signal = signal.reshape(-1, n_channels).mean(axis=1).astype(np.int16)
            except ValueError:
                signal = signal[:n_channels * (len(signal) // n_channels)].reshape(-1, n_channels).mean(axis=1).astype(
                    np.int16)

        signal = self._resample_audio(signal, original_rate) # 音频重采样，统一采样率
        signal = self._remove_silence(signal) # 去除静音
        signal = np.append(signal[0], signal[1:] - self.preemphasis * signal[:-1]) # 预加重，提升高频信号
        stft = self._stft(signal) # 短时傅里叶变换，转为频域频谱
        magnitude = np.abs(stft) # 获取振幅

        magnitude_tensor = torch.FloatTensor(magnitude).to(DEVICE)
        mel_spectrum = torch.matmul(self.mel_filter_banks, magnitude_tensor) # 矩阵乘法，线转梅
        mel_spectrum = torch.clamp(mel_spectrum, 1e-10, None)
        mel_spectrum = 20 * torch.log10(mel_spectrum) # 梅转分贝，符合人耳听觉

        mean = torch.mean(mel_spectrum)
        std = torch.std(mel_spectrum)
        mel_spectrum = (mel_spectrum - mean) / (std + 1e-8) # 标准化，加速训练
        mel_spectrum = mel_spectrum.T # 转置形状从(n_mels, n_frames)转为(n_frames, n_mels)，适配模型输入

        mel_len = mel_spectrum.shape[0]
        if mel_len > self.max_audio_len:
            mel_spectrum = mel_spectrum[:self.max_audio_len]
        else:
            pad_len = self.max_audio_len - mel_len
            mel_spectrum = torch.cat([mel_spectrum, torch.zeros(pad_len, self.n_mels).to(DEVICE)], dim=0)

        return mel_spectrum

#文本处理
#文本域ID序列双向转换
class TextProcessor:
    def __init__(self, max_text_len=80):
        self.max_text_len = max_text_len
        # 特殊标记：<pad>（填充标记，ID=0）、<sos>（句子开始，ID=1）、<eos>（句子结束，ID=2）
        self.word2id = {
            "<pad>": 0, "<sos>": 1, "<<<eos>": 2,
            "你": 3, "好": 4, "世": 5, "界": 6, "今": 7, "天": 8, "气": 9, "不": 10, "错": 11,
            "打": 12, "开": 13, "灯": 14, "光": 15, "周": 16, "末": 17, "我": 18, "算": 19, "和": 20,
            "朋": 21, "友": 22, "一": 23, "起": 24, "去": 25, "看": 26, "电": 27, "影": 28, "早": 29, "上": 30,
            "出": 31, "门": 32, "的": 33, "时": 34, "候": 35, "记": 36, "得": 37, "带": 38, "伞": 39, "预": 40,
            "报": 41, "说": 42, "下": 43, "午": 44, "会": 45, "有": 46, "雨": 47, "温": 48, "度": 49, "也": 50,
            "降": 51, "个": 52, "三": 53, "五": 54, "吃": 55, "了": 56, "吗": 57,
            "北": 58, "京": 59, "上": 60, "海": 61, "地": 62, "铁": 63, "工": 64, "作": 65, "超": 66, "市": 67,
            "买": 68, "食": 69, "材": 70, "回": 71, "家": 72, "做": 73, "晚": 74, "饭": 75, "完": 76, "最": 77,
            "新": 78, "上": 79, "映": 80, "音": 81, "乐": 82, "量": 83, "亮": 84, "度": 85, "录": 86, "音": 87,
            "，": 88, "。": 89, "？": 90, "！": 91, "；": 92
        }
        self.id2word = {v: k for k, v in self.word2id.items()}
        self.vocab_size = len(self.word2id)
        self.word_set = set(self.word2id.keys()) - {"<pad>", "<sos>", "<<<eos>"}
        self.sorted_words = sorted(self.word_set, key=lambda x: len(x), reverse=True)
    # 中文分词
    # 最长匹配策略
    def _chinese_word_segment(self, text):
        words = []
        i = 0
        text_len = len(text)
        while i < text_len:
            matched = False
            for word in self.sorted_words: # 从最长的词开始匹配
                word_len = len(word)
                if i + word_len <= text_len and text[i:i + word_len] == word:
                    words.append(word)
                    i += word_len
                    matched = True
                    break
            if not matched:
                words.append(text[i] if text[i] in self.word2id else "<unk>")
                i += 1
        return words
    # 文本转ID序列
    # 中文文本->ID序列
    def text2ids(self, text):
        words = self._chinese_word_segment(text)
        ids = [self.word2id["<sos>"]]
        for word in words:
            ids.append(self.word2id.get(word, 0))
        ids.append(self.word2id["<<<eos>"])

        if len(ids) > self.max_text_len:
            ids = ids[:self.max_text_len]
            ids[-1] = self.word2id["<<<eos>"]
        else:
            ids += [self.word2id["<pad>"]] * (self.max_text_len - len(ids))

        return torch.LongTensor(ids).to(DEVICE)
    # ID序列转文本
    def ids2text(self, ids):
        words = []
        for id in ids:
            id = id.item() if isinstance(id, torch.Tensor) else id
            if id == self.word2id["<<<eos>"]:
                break
            if id not in [self.word2id["<pad>"], self.word2id["<sos>"]] and id in self.id2word:
                words.append(self.id2word[id])
        return "".join(words)

#位置编码
#定义位置编码类，继承自nn.Module（PyTorch所有网络层的基类），用于向Transformer注入位置信息
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=8000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout) # Dropout层，用于随机丢弃部分信息，防止过拟合
        position = torch.arange(max_len).unsqueeze(1).to(DEVICE)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)).to(DEVICE)
        pe = torch.zeros(max_len, 1, d_model).to(DEVICE)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
    #前向传播方法，PyTorch网络层的核心方法，定义数据流转逻辑
    def forward(self, x):
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)

#核心模型，定义Transformer-based ASR核心模型，继承自nn.Module
class TransformerASR(nn.Module):
    def __init__(self, n_mels=40, vocab_size=93, d_model=256, nhead=4, num_layers=4, max_text_len=80):
        super().__init__()
        self.d_model = d_model
        self.max_text_len = max_text_len
        self.vocab_size = vocab_size
        self.word2id = None

        self.audio_proj = nn.Sequential(
            nn.Linear(n_mels, d_model),
            nn.LayerNorm(d_model).to(DEVICE),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model).to(DEVICE),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2)
        ).to(DEVICE)

        self.text_emb = nn.Embedding(vocab_size, d_model).to(DEVICE)
        self.pos_encoder = PositionalEncoding(d_model, dropout=0.1).to(DEVICE)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            batch_first=False,
            dropout=0.2,
            layer_norm_eps=1e-5,
            norm_first=True,
            device=DEVICE
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers).to(DEVICE)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            batch_first=False,
            dropout=0.2,
            layer_norm_eps=1e-5,
            norm_first=True,
            device=DEVICE
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers).to(DEVICE)

        self.fc = nn.Linear(d_model, vocab_size).to(DEVICE)
        self._init_weights()
    #权重初始化
    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p, gain=0.8)
        nn.init.normal_(self.text_emb.weight, mean=0, std=self.d_model ** -0.5)
    # 前向传播
    def forward(self, audio_feature, text_ids):
        audio_emb = self.audio_proj(audio_feature)
        audio_emb = audio_emb.transpose(0, 1)
        audio_emb = self.pos_encoder(audio_emb)

        pos_weights = torch.exp(-torch.arange(audio_emb.shape[0], device=DEVICE).float() / 100)
        pos_weights = pos_weights.unsqueeze(1).unsqueeze(2)
        audio_emb = audio_emb * pos_weights

        memory = self.encoder(audio_emb)

        text_emb = self.text_emb(text_ids)
        text_emb = text_emb.transpose(0, 1)
        text_emb = self.pos_encoder(text_emb)

        tgt_mask = nn.Transformer.generate_square_subsequent_mask(text_emb.shape[0], device=DEVICE)
        output = self.decoder(tgt=text_emb, memory=memory, tgt_mask=tgt_mask)
        output = output.transpose(0, 1)
        output = self.fc(output)
        return output
    #推理波束搜索
    def infer(self, audio_feature, beam_size=3, repetition_penalty=3.0, temperature=0.5):
        self.eval()
        if self.word2id is None:
            raise ValueError("请先绑定word2id到模型")

        sos_id = self.word2id["<sos>"]
        eos_id = self.word2id["<<<eos>"]
        pad_id = self.word2id["<pad>"]

        with torch.no_grad():
            audio_emb = self.audio_proj(audio_feature.unsqueeze(0))
            audio_emb = audio_emb.transpose(0, 1)
            audio_emb = self.pos_encoder(audio_emb)

            pos_weights = torch.exp(-torch.arange(audio_emb.shape[0], device=DEVICE).float() / 100)
            pos_weights = pos_weights.unsqueeze(1).unsqueeze(2)
            audio_emb = audio_emb * pos_weights

            memory = self.encoder(audio_emb)

            beams = [([sos_id], 0.0, defaultdict(int))]
            max_gen_len = self.max_text_len

            for step in range(max_gen_len - 1):
                new_beams = []
                for seq, score, token_counts in beams:
                    if seq[-1] == eos_id:
                        new_beams.append((seq, score, token_counts))
                        continue

                    tgt = torch.LongTensor(seq).unsqueeze(1).to(DEVICE)
                    tgt_emb = self.text_emb(tgt)
                    tgt_emb = self.pos_encoder(tgt_emb)

                    tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_emb.shape[0], device=DEVICE)
                    pred = self.decoder(tgt_emb, memory, tgt_mask=tgt_mask)
                    logits = self.fc(pred[-1]) / temperature
                    log_probs = torch.log_softmax(logits, dim=1).squeeze()

                    for token_id in token_counts:
                        if token_counts[token_id] >= 2:
                            log_probs[token_id] /= (repetition_penalty ** (token_counts[token_id] - 1))

                    log_probs[pad_id] = -float('inf')
                    log_probs[sos_id] = -float('inf')

                    top_probs, top_ids = log_probs.topk(beam_size * 3)
                    for prob, idx in zip(top_probs, top_ids):
                        idx = idx.item()
                        new_seq = seq.copy()
                        new_seq.append(idx)
                        new_token_counts = defaultdict(int, token_counts)
                        new_token_counts[idx] += 1
                        new_score = score + prob.item()
                        new_beams.append((new_seq, new_score, new_token_counts))

                if not new_beams:
                    break
                new_beams.sort(key=lambda x: (x[1], len(x[0])), reverse=True)
                beams = new_beams[:beam_size]

                if any(seq[-1] == eos_id and len(seq) >= max_gen_len * 0.6 for seq, _, _ in beams):
                    break

        self.train()
        best_seq = max(beams, key=lambda x: (x[1], len(x[0])))
        return best_seq[0]


# ====================== 可复用模型类（核心） ======================
class ASRModel:
    """语音识别模型封装类（训练一次，永久复用）"""

    def __init__(self):
        self.model = None
        self.audio_processor = None
        self.text_processor = None
        self.config = {
            "sample_rate": 16000,
            "n_mels": 40,
            "max_audio_len": 800,
            "max_text_len": 80,
            "d_model": 256,
            "nhead": 4,
            "num_layers": 4
        }
        # 时间统计变量
        self.train_time_stats = {
            "total_train_time": 0.0,
            "epoch_times": [],
            "avg_batch_time": 0.0
        }
        self.infer_time_stats = {
            "total_infer_time": 0.0,
            "avg_infer_time": 0.0,
            "infer_times": []
        }

    def train(self, train_root: str, epochs: int = 15, batch_size: int = 1, save_path: str = "asr_model_final.pth"):

        # 重置训练时间统计
        self.train_time_stats = {
            "total_train_time": 0.0,
            "epoch_times": [],
            "avg_batch_time": 0.0
        }

        # 记录总训练开始时间
        total_train_start = time.time()

        # 1. 初始化处理器
        self.audio_processor = AudioFeatureExtractor(
            self.config["sample_rate"],
            self.config["n_mels"],
            self.config["max_audio_len"]
        )
        self.text_processor = TextProcessor(self.config["max_text_len"])

        # 2. 加载训练数据
        train_map = self._load_train_data(train_root)
        if not train_map:
            raise RuntimeError("无有效训练数据！")
        print(f"加载到 {len(train_map)} 条训练数据")

        # 3. 构建数据集
        train_dataset = ASRDataset(train_map, self.audio_processor, self.text_processor)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=CUDARandomSampler(train_dataset),
            drop_last=True,
            pin_memory=False,
            num_workers=0
        )

        # 4. 初始化模型
        self.model = TransformerASR(
            n_mels=self.config["n_mels"],
            vocab_size=self.text_processor.vocab_size,
            d_model=self.config["d_model"],
            nhead=self.config["nhead"],
            num_layers=self.config["num_layers"],
            max_text_len=self.config["max_text_len"]
        )
        self.model.word2id = self.text_processor.word2id

        # 5. 开始训练
        criterion = nn.CrossEntropyLoss(
            ignore_index=self.text_processor.word2id["<pad>"],
            label_smoothing=0.1
        ).to(DEVICE)
        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=8e-5,
            weight_decay=1e-5,
            betas=(0.9, 0.98)
        )
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=2, eta_min=1e-6
        )

        best_acc = 0.0
        total_batch_time = 0.0
        total_batches = 0

        for epoch in range(epochs):
            # 记录epoch开始时间
            epoch_start = time.time()
            self.model.train()
            total_loss = 0.0

            for batch_idx, (audio, text) in enumerate(train_loader):
                batch_start = time.time()

                optimizer.zero_grad()
                output = self.model(audio, text[:, :-1])
                loss = criterion(output.reshape(-1, self.model.vocab_size), text[:, 1:].reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += loss.item()

                # 统计批次时间
                batch_time = time.time() - batch_start
                total_batch_time += batch_time
                total_batches += 1

                if (batch_idx + 1) % 2 == 0:
                    avg_loss = total_loss / (batch_idx + 1)
                    print(
                        f"Epoch {epoch + 1}/{epochs}, Batch {batch_idx + 1}, Loss: {avg_loss:.4f}, Batch time: {batch_time:.3f}s")

            # 统计epoch时间
            epoch_time = time.time() - epoch_start
            self.train_time_stats["epoch_times"].append(epoch_time)
            scheduler.step()

            # 验证并保存最优模型
            acc = self._validate(train_map)
            print(f"Epoch {epoch + 1} 准确率: {acc:.1f}%, Epoch time: {epoch_time:.2f}s")
            if acc > best_acc:
                best_acc = acc
                self.save(save_path)
                print(f"最优模型已保存（准确率: {best_acc:.1f}%）")

        # 统计总训练时间
        self.train_time_stats["total_train_time"] = time.time() - total_train_start
        self.train_time_stats["avg_batch_time"] = total_batch_time / total_batches if total_batches > 0 else 0.0

        # 打印训练时间统计
        print("\n===== 训练时间统计 =====")
        print(
            f"总训练时间: {self.train_time_stats['total_train_time']:.2f}秒 ({self.train_time_stats['total_train_time'] / 60:.2f}分钟)")
        print(f"平均每轮训练时间: {np.mean(self.train_time_stats['epoch_times']):.2f}秒")
        print(f"平均每批次训练时间: {self.train_time_stats['avg_batch_time']:.3f}秒")
        print(f"最快轮次: {np.min(self.train_time_stats['epoch_times']):.2f}秒")
        print(f"最慢轮次: {np.max(self.train_time_stats['epoch_times']):.2f}秒")
        print(f"训练完成！最终模型保存至: {save_path}")

    def _load_train_data(self, train_root):
        base_annotations = {
            "sample9.wav": "世界",
            "sample1.wav": "你好世界",
            "sample2.wav": "这是一段测试音频 ",
            "sample10.wav": "语音",
            "sample4.wav": "你好，世界",
            "sample5.wav": "你好",
            "sample20.wav": "你今天吃了吗",
            "sample3.wav": "今天天气不错",
            "sample6.wav": "语音识别测试",
            "sample7.wav": "今天天气怎么样",
            "sample8.wav": "我想取快递",
            "sample15.wav": "关闭音乐",
            "sample14.wav": "打开灯光",
            "sample16.wav": "调高音量",
            "sample11.wav": "测试",
            "sample24.wav": "周末我打算和朋友一起去看电影",
            "sample26.wav": "早上出门的时候记得带伞，天气预报说下午会有雨，温度也会降个三五度",
            "sample18.wav": "播放歌曲",
            "sample12.wav": "今天",
            "sample13.wav": "天气",
            "sample21.wav": "明天会下雨吗",
            "sample25.wav": "语音识别技术在生活中越来越常用",
            "sample17.wav": "降低亮度",
            "sample19.wav": "停止录音",
            "sample27.wav": "等下我们先去超市买些食材，然后回家做晚饭，吃完可以一起看个最新上映的电影",
            "sample22.wav": "这是我的手机",
            "sample23.wav": "我要一杯咖啡",
            "sample28.wav": "你好",
            "sample29.wav": "世界",
            "sample30.wav": "语音",
            "sample31.wav": "测试",
            "sample32.wav": "今天",
            "sample33.wav": "天气",
            "sample34.wav": "打开灯光",
            "sample35.wav": "关闭音乐",
            "sample36.wav": "调高音量",
            "sample37.wav": "降低亮度",
            "sample38.wav": "播放歌曲",
            "sample39.wav": "停止录音",
            "sample40.wav": "明天会下雨吗",
            "sample41.wav": "这是我的手机",
            "sample42.wav": "我要一杯咖啡",
            "sample43.wav": "语音识别技术在生活中越来越常用",
            "sample44.wav": "周末我打算和朋友一起去看电影",
            "sample45.wav": "早上出门的时候记得带伞，天气预报说下午会有雨，温度也会降个三五度",
            "sample46.wav": "等下我们先去超市买些食材，然后回家做晚饭，吃完可以一起看个最新上映的电影",
            "sample47.wav": "你好",
            "sample48.wav": "世界",
            "sample49.wav": "语音",
            "sample50.wav": "测试",
            "sample51.wav": "今天",
            "sample52.wav": "天气",
            "sample53.wav": "打开灯光",
            "sample54.wav": "关闭音乐",
            "sample55.wav": "调高音量",
            "sample56.wav": "调低亮度",
            "sample57.wav": "播放歌曲",
            "sample58.wav": "停止录音",
            "sample59.wav": "你今天吃了吗",
            "sample60.wav": "明天会下雨吗",
            "sample61.wav": "这是我的手机",
            "sample62.wav": "我要一杯咖啡",
            "sample63.wav": "语音识别技术在生活中越来越常用",
            "sample64.wav": "周末我打算和朋友一起去看电影",
            "sample65.wav": "早上出门的时候记得带伞，天气预报说下午会有雨，温度也会降个三五度",
            "sample85.wav": "等下我们先去超市买些食材，然后回家做晚饭，吃完可以一起看个最新上映的电影",
            "sample66.wav": "你好",
            "sample67.wav": "世界",
            "sample68.wav": "语音",
            "sample69.wav": "测试",
            "sample70.wav": "今天",
            "sample71.wav": "天气",
            "sample72.wav": "打开灯光",
            "sample73.wav": "关闭音乐",
            "sample74.wav": "调高音量",
            "sample75.wav": "降低亮度",
            "sample76.wav": "播放歌曲",
            "sample77.wav": "停止录音",
            "sample78.wav": "你今天吃了吗",
            "sample79.wav": "明天会下雨吗",
            "sample80.wav": "这是我的手机",
            "sample81.wav": "我要一杯咖啡",
            "sample82.wav": "语音识别技术在生活中越来越常用",
            "sample83.wav": "周末我打算和朋友一起去看电影",
            "sample84.wav": "早上出门的时候记得带伞，天气预报说下午会有雨，温度也会降个三五度",
            "sample86.wav": "等下我们先去超市买些食材，然后回家做晚饭，吃完可以一起看个最新上映的电影",
            "sample87.wav": "万豪酒店正式入驻位于北京丰台科技园的华夏幸福",
            "sample88.wav": "咸阳市纪委网站发出通告",
            "sample89.wav": "而受到公众高度关注",
            "sample90.wav": "我希望活着的每一天都过得精彩充实",
            "sample91.wav": "我的生命不知道会在哪天停止",
            "sample92.wav": "我 觉得 自己 仍然 是 幸福 的",
            "sample93.wav": "当 熬过 痛苦 和 折磨 时",
            "sample94.wav": "今天 七 月 十一 日下 午 两点 左右",
            "sample95.wav": "相关 公司 股票 走势 华夏 幸福",
            "sample96.wav": "与 之 形成 强势 联合",
            "sample97.wav": "引进 国际 知名 品牌 运营",
            "sample98.wav": "在 中国 也 会 走 这 一 步",
            "sample99.wav": "比赛 赛程 长 难度 大",
            "sample100.wav": "中国 经济 网讯 今年 八月"
        }

        train_map = {}
        for file in os.listdir(train_root):
            if file.startswith("sample") and file.endswith(".wav"):
                file_path = os.path.join(train_root, file)
                if file in base_annotations and os.path.exists(file_path):
                    train_map[file_path] = base_annotations[file]
        return train_map

    def _load_aishell_test_data(self, aishell_root: str, max_samples: int = 100):
        """加载AISHELL测试集数据（适配train下的S000X子文件夹）"""
        test_map = {}
        # 1. 加载标注文件（注意：标注文件需对应AISHELL的transcript，路径根据实际调整）
        transcript_path = os.path.join(os.path.dirname(os.path.dirname(aishell_root)), "transcript",
                                       "aishell_transcript_v0.8.txt")
        transcript_dict = {}
        if os.path.exists(transcript_path):
            with open(transcript_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):  # 记录行号，方便定位错误
                    line = line.strip()
                    if not line:
                        continue
                    # ========== 增加异常处理：处理格式错误的行 ==========
                    try:
                        audio_id, text = line.split(maxsplit=1)  # 最多分割1次，确保得到2个部分
                        transcript_dict[audio_id] = text.replace(' ', '')  # 去掉标注中的空格
                    except ValueError:
                        print(f"警告：标注文件第{line_num}行格式错误，内容为：{line}（跳过该行）")
            print(f"成功加载标注文件，共{len(transcript_dict)}条有效标注")
        else:
            print(f"标注文件不存在：{transcript_path}，请确认AISHELL数据集的transcript目录位置")

        # 2. 遍历train下的所有子文件夹（S0002、S0003等）
        test_audio_dir = aishell_root  # 传入的路径是"E:\语音识别\aishell\aishell\ai\train"
        if os.path.exists(test_audio_dir):
            # 遍历train下的子文件夹（S000X）
            for speaker_folder in os.listdir(test_audio_dir):
                speaker_path = os.path.join(test_audio_dir, speaker_folder)
                if not os.path.isdir(speaker_path):
                    continue  # 跳过非文件夹
                print(f"正在遍历说话人文件夹：{speaker_folder}")

                # 遍历子文件夹内的WAV文件
                for wav_file in os.listdir(speaker_path):
                    if not wav_file.endswith(".wav"):
                        continue
                    if len(test_map) >= max_samples:
                        break  # 达到最大样本数则停止

                    audio_id = os.path.splitext(wav_file)[0]  # 提取音频ID（如"BAC009S0002W0123"）
                    audio_path = os.path.join(speaker_path, wav_file)
                    # 匹配标注（AISHELL的音频ID与transcript中的ID一致）
                    if audio_id in transcript_dict:
                        test_map[audio_path] = transcript_dict[audio_id]
                    else:
                        test_map[audio_path] = f"无标注音频_{audio_id}"
                if len(test_map) >= max_samples:
                    break

        # 兜底：若未找到数据
        if not test_map:
            print("未找到任何WAV文件，请检查路径是否正确")
        else:
            print(f"共加载{len(test_map)}条音频数据")
        return test_map

    def _validate(self, train_map):
        correct = 0
        total = len(train_map)
        self.model.eval()
        with torch.no_grad():
            for audio_path, true_text in train_map.items():
                try:
                    feature = self.audio_processor.audio2feature(audio_path)
                    pred_ids = self.model.infer(feature)
                    pred_text = self.text_processor.ids2text(pred_ids)

                    true_clean = true_text.replace("，", "").replace("。", "").replace("？", "").replace("！", "")
                    pred_clean = pred_text.replace("，", "").replace("。", "").replace("？", "").replace("！", "")
                    if len(set(true_clean) & set(pred_clean)) / len(set(true_clean)) >= 0.7:
                        correct += 1
                except:
                    continue
        return correct / total * 100

    def test_aishell(self, aishell_root: str = r"E:\语音识别\aishell\aishell", max_samples: int = 100):
        """
        测试AISHELL数据集并统计解码时间
        :param aishell_root: AISHELL数据集根目录
        :param max_samples: 最大测试样本数
        :return: 测试结果统计
        """
        if self.model is None:
            raise RuntimeError("请先加载或训练模型")

        # 重置推理时间统计
        self.infer_time_stats = {
            "total_infer_time": 0.0,
            "avg_infer_time": 0.0,
            "infer_times": [],
            "accuracy": 0.0,
            "total_samples": 0,
            "success_samples": 0
        }

        # 加载测试数据
        test_map = self._load_aishell_test_data(aishell_root, max_samples)
        if not test_map:
            raise RuntimeError("未找到AISHELL测试数据")

        # 开始测试
        correct = 0
        total = len(test_map)
        self.model.eval()

        print("\n===== 开始测试AISHELL数据集 =====")
        print(f"测试样本总数: {total}")

        with torch.no_grad():
            for idx, (audio_path, true_text) in enumerate(test_map.items(), 1):
                try:
                    # 记录特征提取时间
                    feature_start = time.time()
                    feature = self.audio_processor.audio2feature(audio_path)
                    feature_time = time.time() - feature_start

                    # 记录解码时间
                    infer_start = time.time()
                    pred_ids = self.model.infer(feature)
                    infer_time = time.time() - infer_start

                    # 总推理时间（特征提取+解码）
                    total_time = feature_time + infer_time

                    # 统计时间
                    self.infer_time_stats["infer_times"].append({
                        "audio_path": audio_path,
                        "feature_time": feature_time,
                        "decode_time": infer_time,
                        "total_time": total_time
                    })
                    self.infer_time_stats["total_infer_time"] += total_time
                    self.infer_time_stats["success_samples"] += 1

                    # 识别结果
                    pred_text = self.text_processor.ids2text(pred_ids)

                    # 计算准确率
                    true_clean = true_text.replace("，", "").replace("。", "").replace("？", "").replace("！", "")
                    pred_clean = pred_text.replace("，", "").replace("。", "").replace("？", "").replace("！", "")

                    if len(true_clean) > 0:
                        match_ratio = len(set(true_clean) & set(pred_clean)) / len(set(true_clean))
                        if match_ratio >= 0.7:
                            correct += 1

                    # 打印进度
                    if idx % 10 == 0:
                        print(f"进度: {idx}/{total}, 当前音频: {os.path.basename(audio_path)}")
                        print(f"  真实文本: {true_text[:50]}")
                        print(f"  识别文本: {pred_text[:50]}")
                        print(f"  耗时: 特征提取 {feature_time:.3f}s, 解码 {infer_time:.3f}s, 总计 {total_time:.3f}s")
                        print("-" * 50)

                except Exception as e:
                    print(f"处理 {audio_path} 失败: {str(e)}")
                    continue

        # 计算统计结果
        if self.infer_time_stats["success_samples"] > 0:
            self.infer_time_stats["avg_infer_time"] = self.infer_time_stats["total_infer_time"] / self.infer_time_stats[
                "success_samples"]
            self.infer_time_stats["accuracy"] = (correct / total) * 100 if total > 0 else 0.0
        self.infer_time_stats["total_samples"] = total

        # 打印详细统计
        print("\n===== AISHELL测试集结果统计 =====")
        print(f"总测试样本数: {total}")
        print(f"成功处理样本数: {self.infer_time_stats['success_samples']}")
        print(f"识别准确率: {self.infer_time_stats['accuracy']:.2f}%")
        print(f"总推理时间: {self.infer_time_stats['total_infer_time']:.2f}秒")
        print(f"平均推理时间: {self.infer_time_stats['avg_infer_time']:.3f}秒/音频")

        # 详细时间分析
        if self.infer_time_stats["infer_times"]:
            decode_times = [item["decode_time"] for item in self.infer_time_stats["infer_times"]]
            feature_times = [item["feature_time"] for item in self.infer_time_stats["infer_times"]]

            print(f"\n=== 时间细分统计 ===")
            print(
                f"特征提取 - 平均: {np.mean(feature_times):.3f}s, 最快: {np.min(feature_times):.3f}s, 最慢: {np.max(feature_times):.3f}s")
            print(
                f"解码时间 - 平均: {np.mean(decode_times):.3f}s, 最快: {np.min(decode_times):.3f}s, 最慢: {np.max(decode_times):.3f}s")

        # 保存统计结果到文件
        stats_file = "asr_infer_stats.json"
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump({
                "train_time_stats": self.train_time_stats,
                "infer_time_stats": self.infer_time_stats
            }, f, ensure_ascii=False, indent=2)
        print(f"\n详细统计结果已保存至: {stats_file}")

        return self.infer_time_stats

    def save(self, save_path: str = "asr_model_final.pth"):
        """保存完整模型（结构+权重+配置+处理器）"""
        if self.model is None:
            raise RuntimeError("模型未训练，无法保存！")

        save_dict = {
            "model_state_dict": self.model.state_dict(),
            "audio_processor_config": {
                "sample_rate": self.audio_processor.sample_rate,
                "n_mels": self.audio_processor.n_mels,
                "max_audio_len": self.audio_processor.max_audio_len
            },
            "text_processor_config": {
                "max_text_len": self.text_processor.max_text_len,
                "word2id": self.text_processor.word2id,
                "id2word": self.text_processor.id2word
            },
            "model_config": self.config,
            "train_time_stats": self.train_time_stats
        }
        torch.save(save_dict, save_path)
        print(f"模型已保存至: {save_path}")

    def load(self, load_path: str = "asr_model_final.pth"):
        """加载预训练模型（一键复用，无需重新训练）"""
        if not os.path.exists(load_path):
            raise FileNotFoundError(f"模型文件不存在: {load_path}")

        # 加载保存的字典
        save_dict = torch.load(load_path, map_location=DEVICE, weights_only=False)

        # 1. 恢复配置
        self.config = save_dict["model_config"]

        # 恢复训练时间统计
        if "train_time_stats" in save_dict:
            self.train_time_stats = save_dict["train_time_stats"]

        # 2. 恢复音频处理器
        audio_config = save_dict["audio_processor_config"]
        self.audio_processor = AudioFeatureExtractor(
            audio_config["sample_rate"],
            audio_config["n_mels"],
            audio_config["max_audio_len"]
        )

        # 3. 恢复文本处理器
        text_config = save_dict["text_processor_config"]
        self.text_processor = TextProcessor(text_config["max_text_len"])
        self.text_processor.word2id = text_config["word2id"]
        self.text_processor.id2word = text_config["id2word"]
        self.text_processor.vocab_size = len(text_config["word2id"])

        # 4. 恢复模型
        self.model = TransformerASR(
            n_mels=self.config["n_mels"],
            vocab_size=self.text_processor.vocab_size,
            d_model=self.config["d_model"],
            nhead=self.config["nhead"],
            num_layers=self.config["num_layers"],
            max_text_len=self.config["max_text_len"]
        )
        self.model.load_state_dict(save_dict["model_state_dict"])
        self.model.to(DEVICE)
        self.model.word2id = self.text_processor.word2id
        self.model.eval()

        print(f"模型加载成功！可直接调用infer方法推理")
        if "train_time_stats" in self.train_time_stats:
            print(f"训练时间统计: 总耗时 {self.train_time_stats['total_train_time']:.2f}秒")

    def infer(self, audio_path: str, return_time: bool = False) -> str or tuple:
        """
        语音识别推理（加载模型后直接调用）
        :param audio_path: 音频文件路径
        :param return_time: 是否返回推理时间
        :return: 识别出的文本 (如果return_time=True，返回(文本, 耗时))
        """
        if self.model is None:
            raise RuntimeError("请先加载预训练模型（调用load方法）")

        try:
            # 记录总推理时间
            start_time = time.time()

            feature = self.audio_processor.audio2feature(audio_path)
            with torch.no_grad():
                pred_ids = self.model.infer(feature)

            infer_time = time.time() - start_time

            result = self.text_processor.ids2text(pred_ids)

            if return_time:
                return result, infer_time
            return result
        except Exception as e:
            raise RuntimeError(f"推理失败: {str(e)}")


# ====================== 辅助类（训练用） ======================
class ASRDataset(Dataset):
    def __init__(self, audio_text_map, audio_extractor, text_processor, augment=True):
        self.audio_text_map = audio_text_map
        self.expanded_data = []
        for path, text in audio_text_map.items():
            for _ in range(3):
                self.expanded_data.append((path, text))
        self.audio_extractor = audio_extractor
        self.text_processor = text_processor
        self.augment = augment

    def _augment(self, signal):
        aug_methods = [
            lambda x: self._add_noise(x, 0.002),
            lambda x: self._volume_scaling(x, random.uniform(0.8, 1.2)),
            lambda x: self._time_shift(x, 0.1),
            lambda x: self._speed_perturb(x, [0.9, 1.0, 1.1]),
            lambda x: x
        ]
        return random.choice(aug_methods)(signal)

    def _speed_perturb(self, signal, speeds):
        speed = random.choice(speeds)
        target_length = int(len(signal) / speed)
        indices = np.linspace(0, len(signal) - 1, target_length)
        return np.interp(indices, np.arange(len(signal)), signal).astype(np.int16)

    def _add_noise(self, signal, level):
        noise = np.random.normal(0, level, len(signal))
        return (signal.astype(np.float32) + noise * 32768).clip(-32768, 32767).astype(np.int16)

    def _volume_scaling(self, signal, scale):
        return (signal.astype(np.float32) * scale).clip(-32768, 32767).astype(np.int16)

    def _time_shift(self, signal, max_shift):
        shift = int(len(signal) * max_shift * (random.random() * 2 - 1))
        if shift > 0:
            return np.concatenate([np.zeros(shift, np.int16), signal[:-shift]])
        elif shift < 0:
            return np.concatenate([signal[-shift:], np.zeros(-shift, np.int16)])
        return signal

    def __len__(self):
        return len(self.expanded_data)

    def __getitem__(self, idx):
        audio_path, transcript = self.expanded_data[idx]
        with wave.open(audio_path, 'r') as f:
            signal = np.frombuffer(f.readframes(f.getnframes()), np.int16)
            if f.getnchannels() > 1:
                signal = signal.reshape(-1, 2).mean(axis=1).astype(np.int16)

        if self.augment:
            signal = self._augment(signal)

        signal = self.audio_extractor._resample_audio(signal, f.getframerate())
        signal = self.audio_extractor._remove_silence(signal)
        signal = np.append(signal[0], signal[1:] - 0.97 * signal[:-1])
        stft = self.audio_extractor._stft(signal)
        magnitude = np.abs(stft)

        magnitude_tensor = torch.FloatTensor(magnitude).to(DEVICE)
        mel_spectrum = torch.matmul(self.audio_extractor.mel_filter_banks, magnitude_tensor)
        mel_spectrum = 20 * torch.log10(torch.clamp(mel_spectrum, 1e-10, None))
        mel_spectrum = (mel_spectrum - mel_spectrum.mean()) / (mel_spectrum.std() + 1e-8)
        mel_spectrum = mel_spectrum.T

        if mel_spectrum.shape[0] > self.audio_extractor.max_audio_len:
            mel_spectrum = mel_spectrum[:self.audio_extractor.max_audio_len]
        else:
            mel_spectrum = torch.cat([mel_spectrum, torch.zeros(
                self.audio_extractor.max_audio_len - mel_spectrum.shape[0],
                self.audio_extractor.n_mels
            ).to(DEVICE)], dim=0)

        return mel_spectrum, self.text_processor.text2ids(transcript)


class CUDARandomSampler(torch.utils.data.Sampler):
    def __init__(self, data_source):
        self.data_source = data_source
        self.generator = torch.Generator(device=DEVICE).manual_seed(42)

    def __iter__(self):
        return iter(torch.randperm(len(self.data_source), generator=self.generator).cpu().tolist())

    def __len__(self):
        return len(self.data_source)
# ====================== 使用示例 ======================
if __name__ == "__main__":
    # ========== 第一步：训练模型（仅需执行一次） ==========
    asr = ASRModel()
    asr.train(
        train_root=r"E:\语音识别期末",  # 你的训练音频文件夹
        epochs=15,
        save_path="asr_model_final.pth"  # 模型保存路径
    )
    # ========== 第二步：加载模型（训练后，永久复用） ==========
    #asr = ASRModel()
    #asr.load("asr_model_final.pth")  # 加载训练好的模型
    # ========== 第三步：测试AISHELL数据集并统计解码时间 ==========
    #test_stats = asr.test_aishell(
    #     aishell_root=r"E:\语音识别\aishell\aishell\ai\train",
    #     max_samples=100  # 可调整测试样本数量
    # )
    # ========== 第四步：单个音频推理并获取解码时间 ==========
    #test_audio = r"E:\语音识别期末\sample1.wav"  # 你的测试音频
    #result, infer_time = asr.infer(test_audio, return_time=True)
    #print(f"音频识别结果: {result}")
    #print(f"推理耗时: {infer_time:.3f}秒")


