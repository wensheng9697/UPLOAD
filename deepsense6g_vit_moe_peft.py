"""
DeepSense6G 多模态波束预测 - ViT + MoE + PEFT 架构实现

基于最新研究的架构设计:
- Vision Transformer (ViT) 作为骨干网络
- Mixture of Experts (MoE) 处理多模态数据
- PEFT (LoRA) 实现参数高效微调

参考论文:
1. ViMoE (2024) - Vision Mixture-of-Experts
2. DeepSense 6G Dataset (2022)
3. Multimodal Transformers for Beam Prediction (2024)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List
import math


# ==================== LoRA (PEFT) Implementation ====================
class LoRALayer(nn.Module):
    """
    Low-Rank Adaptation (LoRA) 层
    在注意力权重中添加低秩分解矩阵，实现参数高效微调
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: int = 16,
        dropout: float = 0.1
    ):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        # LoRA 低秩矩阵: W = BA, 其中 B: (out, rank), A: (rank, in)
        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播: h = W_0 x + \alpha/r * B A x
        其中 W_0 是冻结的预训练权重
        """
        # x: (batch, seq_len, in_features)
        lora_output = self.dropout(x) @ self.lora_A.T @ self.lora_B.T
        return lora_output * self.scaling


class LoRALinear(nn.Module):
    """带有 LoRA 适配的线性层"""
    def __init__(
        self,
        linear: nn.Linear,
        rank: int = 8,
        alpha: int = 16,
        dropout: float = 0.1
    ):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(
            linear.in_features,
            linear.out_features,
            rank,
            alpha,
            dropout
        )
        # 冻结原始权重
        self.linear.weight.requires_grad = False
        if self.linear.bias is not None:
            self.linear.bias.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + self.lora(x)


# ==================== Mixture of Experts Implementation ====================
class Expert(nn.Module):
    """单个专家网络 - FFN结构"""
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MoELayer(nn.Module):
    """
    Mixture of Experts 层
    基于 ViMoE (2024) 的设计，包含共享专家和动态路由
    """
    def __init__(
        self,
        dim: int,
        num_experts: int = 8,
        num_experts_per_token: int = 2,
        hidden_dim: int = None,
        dropout: float = 0.1,
        use_shared_expert: bool = True
    ):
        super().__init__()
        self.num_experts = num_experts
        self.num_experts_per_token = num_experts_per_token
        self.use_shared_expert = use_shared_expert

        if hidden_dim is None:
            hidden_dim = dim * 4

        # 专家网络
        self.experts = nn.ModuleList([
            Expert(dim, hidden_dim, dropout)
            for _ in range(num_experts)
        ])

        # 共享专家 - 学习通用表示
        if use_shared_expert:
            self.shared_expert = Expert(dim, hidden_dim, dropout)

        # 门控网络 - 路由机制
        self.gate = nn.Linear(dim, num_experts)

        # 负载均衡损失权重
        self.load_balance_loss_weight = 0.01

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch_size, seq_len, dim)
        Returns:
            output: (batch_size, seq_len, dim)
            load_balance_loss: 标量张量
        """
        batch_size, seq_len, dim = x.shape

        # 计算门控分数
        gate_logits = self.gate(x)  # (batch, seq_len, num_experts)
        gate_scores = F.softmax(gate_logits, dim=-1)

        # Top-k 路由 - 选择最佳的 k 个专家
        top_k_scores, top_k_indices = torch.topk(
            gate_scores,
            self.num_experts_per_token,
            dim=-1
        )  # (batch, seq_len, k)

        # 归一化 top-k 分数
        top_k_scores = top_k_scores / top_k_scores.sum(dim=-1, keepdim=True)

        # 专家计算
        output = torch.zeros_like(x)
        for i in range(self.num_experts_per_token):
            expert_idx = top_k_indices[:, :, i]  # (batch, seq_len)
            expert_weight = top_k_scores[:, :, i:i+1]  # (batch, seq_len, 1)

            # 为每个token路由到相应专家
            for expert_id in range(self.num_experts):
                mask = (expert_idx == expert_id)  # (batch, seq_len)
                if mask.any():
                    expert_input = x[mask]  # (num_tokens, dim)
                    expert_output = self.experts[expert_id](expert_input)
                    output[mask] += expert_output * expert_weight[mask]

        # 添加共享专家输出
        if self.use_shared_expert:
            shared_output = self.shared_expert(x)
            output = output + shared_output

        # 计算负载均衡损失
        load_balance_loss = self._compute_load_balance_loss(gate_scores)

        return output, load_balance_loss

    def _compute_load_balance_loss(self, gate_scores: torch.Tensor) -> torch.Tensor:
        """
        计算负载均衡损失，鼓励专家均匀使用
        """
        # 计算每个专家的平均使用率
        expert_usage = gate_scores.mean(dim=[0, 1])  # (num_experts,)

        # 理想情况下，每个专家的使用率应该是 1/num_experts
        target_usage = 1.0 / self.num_experts

        # L2 损失
        load_balance_loss = ((expert_usage - target_usage) ** 2).sum()
        return load_balance_loss * self.load_balance_loss_weight


# ==================== Vision Transformer with MoE ====================
class MultiHeadAttentionWithLoRA(nn.Module):
    """带有 LoRA 适配的多头注意力"""
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        lora_rank: int = 8,
        lora_alpha: int = 16
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Q, K, V 投影
        self.qkv = nn.Linear(dim, dim * 3)

        # 添加 LoRA 适配器到 Q, K, V
        self.qkv_lora = LoRALinear(self.qkv, lora_rank, lora_alpha, dropout)

        # 输出投影
        self.proj = nn.Linear(dim, dim)
        self.proj_lora = LoRALinear(self.proj, lora_rank, lora_alpha, dropout)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, dim = x.shape

        # 计算 Q, K, V (使用 LoRA)
        qkv = self.qkv_lora(x)
        qkv = qkv.reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch, heads, seq_len, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # 计算注意力分数
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # 加权求和
        out = attn @ v  # (batch, heads, seq_len, head_dim)
        out = out.transpose(1, 2).reshape(batch_size, seq_len, dim)

        # 输出投影 (使用 LoRA)
        out = self.proj_lora(out)
        return out


class ViTMoEBlock(nn.Module):
    """Vision Transformer Block with MoE"""
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        num_experts: int = 8,
        num_experts_per_token: int = 2,
        dropout: float = 0.1,
        lora_rank: int = 8,
        lora_alpha: int = 16
    ):
        super().__init__()

        # Layer Norm
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        # Multi-Head Self-Attention with LoRA
        self.attn = MultiHeadAttentionWithLoRA(
            dim, num_heads, dropout, lora_rank, lora_alpha
        )

        # MoE FFN
        self.moe = MoELayer(
            dim,
            num_experts,
            num_experts_per_token,
            hidden_dim=dim * 4,
            dropout=dropout
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Self-Attention with residual
        attn_out = self.attn(self.norm1(x))
        x = x + self.dropout(attn_out)

        # MoE FFN with residual
        moe_out, load_balance_loss = self.moe(self.norm2(x))
        x = x + self.dropout(moe_out)

        return x, load_balance_loss


# ==================== Multi-Modal Encoders ====================
class ImageEncoder(nn.Module):
    """图像/相机数据编码器"""
    def __init__(self, img_size: int = 224, patch_size: int = 16, in_channels: int = 3, embed_dim: int = 768):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2

        # Patch embedding
        self.patch_embed = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

        # Position embedding
        self.pos_embed = nn.Parameter(
            torch.randn(1, self.num_patches + 1, embed_dim) * 0.02
        )

        # CLS token
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, channels, height, width)
        Returns:
            (batch, num_patches + 1, embed_dim)
        """
        batch_size = x.shape[0]

        # Patch embedding
        x = self.patch_embed(x)  # (batch, embed_dim, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)  # (batch, num_patches, embed_dim)

        # Add CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)

        # Add position embedding
        x = x + self.pos_embed

        return x


class LiDAREncoder(nn.Module):
    """LiDAR 点云数据编码器"""
    def __init__(self, num_points: int = 1024, embed_dim: int = 768):
        super().__init__()
        # 简化版本: 投影到 2D 鸟瞰图，然后使用卷积
        self.conv = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, embed_dim, kernel_size=1),
        )
        self.num_tokens = 16  # 假设输出 16 个 token
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_tokens, embed_dim) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, 1, height, width) - BEV representation
        Returns:
            (batch, num_tokens, embed_dim)
        """
        x = self.conv(x)  # (batch, embed_dim, H', W')
        batch_size = x.shape[0]
        x = x.flatten(2).transpose(1, 2)  # (batch, H'*W', embed_dim)

        # 自适应池化到固定数量的 token
        if x.shape[1] != self.num_tokens:
            x = F.adaptive_avg_pool1d(
                x.transpose(1, 2), self.num_tokens
            ).transpose(1, 2)

        x = x + self.pos_embed
        return x


class RadarEncoder(nn.Module):
    """雷达距离-多普勒图编码器"""
    def __init__(self, embed_dim: int = 768):
        super().__init__()
        # 类似于图像处理
        self.conv = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, embed_dim, kernel_size=1),
        )
        self.num_tokens = 16
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_tokens, embed_dim) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, 1, height, width) - Range-Doppler map
        Returns:
            (batch, num_tokens, embed_dim)
        """
        x = self.conv(x)
        x = x.flatten(2).transpose(1, 2)

        if x.shape[1] != self.num_tokens:
            x = F.adaptive_avg_pool1d(
                x.transpose(1, 2), self.num_tokens
            ).transpose(1, 2)

        x = x + self.pos_embed
        return x


class GPSEncoder(nn.Module):
    """GPS 位置编码器"""
    def __init__(self, embed_dim: int = 768):
        super().__init__()
        # GPS: (latitude, longitude, altitude)
        self.encoder = nn.Sequential(
            nn.Linear(3, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, embed_dim)
        )
        self.pos_embed = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, 3) - GPS coordinates
        Returns:
            (batch, 1, embed_dim)
        """
        x = self.encoder(x).unsqueeze(1)  # (batch, 1, embed_dim)
        x = x + self.pos_embed
        return x


# ==================== Main Model ====================
class DeepSense6G_ViT_MoE_PEFT(nn.Module):
    """
    DeepSense6G 多模态波束预测模型
    架构: ViT + MoE + PEFT (LoRA)

    主要特点:
    1. 多模态编码器: 处理图像、LiDAR、雷达、GPS数据
    2. ViT-MoE骨干网络: 每个block包含MoE层
    3. LoRA微调: 在注意力层添加低秩适配器
    4. 波束预测头: 输出最优波束索引/向量
    """
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        num_beams: int = 64,  # 波束数量
        embed_dim: int = 768,
        depth: int = 12,  # Transformer 层数
        num_heads: int = 12,
        num_experts: int = 8,
        num_experts_per_token: int = 2,
        dropout: float = 0.1,
        lora_rank: int = 8,
        lora_alpha: int = 16,
        use_image: bool = True,
        use_lidar: bool = True,
        use_radar: bool = True,
        use_gps: bool = True
    ):
        super().__init__()

        self.use_image = use_image
        self.use_lidar = use_lidar
        self.use_radar = use_radar
        self.use_gps = use_gps

        # 多模态编码器
        if use_image:
            self.image_encoder = ImageEncoder(img_size, patch_size, 3, embed_dim)
        if use_lidar:
            self.lidar_encoder = LiDAREncoder(embed_dim=embed_dim)
        if use_radar:
            self.radar_encoder = RadarEncoder(embed_dim=embed_dim)
        if use_gps:
            self.gps_encoder = GPSEncoder(embed_dim=embed_dim)

        # 模态类型 embedding
        num_modalities = sum([use_image, use_lidar, use_radar, use_gps])
        self.modality_embed = nn.Parameter(
            torch.randn(num_modalities, 1, embed_dim) * 0.02
        )

        # ViT-MoE Blocks
        self.blocks = nn.ModuleList([
            ViTMoEBlock(
                dim=embed_dim,
                num_heads=num_heads,
                num_experts=num_experts,
                num_experts_per_token=num_experts_per_token,
                dropout=dropout,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha
            )
            for _ in range(depth)
        ])

        # Final layer norm
        self.norm = nn.LayerNorm(embed_dim)

        # 波束预测头
        self.beam_predictor = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_beams)
        )

        # 初始化
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(
        self,
        image: Optional[torch.Tensor] = None,
        lidar: Optional[torch.Tensor] = None,
        radar: Optional[torch.Tensor] = None,
        gps: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            image: (batch, 3, H, W) - 相机图像
            lidar: (batch, 1, H, W) - LiDAR BEV
            radar: (batch, 1, H, W) - 雷达距离-多普勒图
            gps: (batch, 3) - GPS坐标

        Returns:
            beam_logits: (batch, num_beams) - 波束预测 logits
            total_load_balance_loss: 标量 - MoE 负载均衡损失
        """
        tokens_list = []
        modality_idx = 0

        # 编码各个模态
        if self.use_image and image is not None:
            image_tokens = self.image_encoder(image)
            image_tokens = image_tokens + self.modality_embed[modality_idx]
            tokens_list.append(image_tokens)
            modality_idx += 1

        if self.use_lidar and lidar is not None:
            lidar_tokens = self.lidar_encoder(lidar)
            lidar_tokens = lidar_tokens + self.modality_embed[modality_idx]
            tokens_list.append(lidar_tokens)
            modality_idx += 1

        if self.use_radar and radar is not None:
            radar_tokens = self.radar_encoder(radar)
            radar_tokens = radar_tokens + self.modality_embed[modality_idx]
            tokens_list.append(radar_tokens)
            modality_idx += 1

        if self.use_gps and gps is not None:
            gps_tokens = self.gps_encoder(gps)
            gps_tokens = gps_tokens + self.modality_embed[modality_idx]
            tokens_list.append(gps_tokens)
            modality_idx += 1

        # 拼接所有模态的 tokens
        x = torch.cat(tokens_list, dim=1)  # (batch, total_tokens, embed_dim)

        # 通过 ViT-MoE blocks
        total_load_balance_loss = 0.0
        for block in self.blocks:
            x, load_balance_loss = block(x)
            total_load_balance_loss += load_balance_loss

        # Layer norm
        x = self.norm(x)

        # 全局平均池化 (或使用 CLS token)
        x = x.mean(dim=1)  # (batch, embed_dim)

        # 波束预测
        beam_logits = self.beam_predictor(x)  # (batch, num_beams)

        return beam_logits, total_load_balance_loss

    def get_trainable_parameters(self):
        """获取可训练参数 (仅 LoRA 参数)"""
        trainable_params = []
        for name, param in self.named_parameters():
            if 'lora' in name or 'beam_predictor' in name:
                trainable_params.append(param)
            else:
                param.requires_grad = False
        return trainable_params

    def print_trainable_parameters(self):
        """打印可训练参数统计"""
        trainable_params = 0
        all_params = 0
        for name, param in self.named_parameters():
            all_params += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()

        print(
            f"可训练参数: {trainable_params:,} || "
            f"总参数: {all_params:,} || "
            f"可训练比例: {100 * trainable_params / all_params:.2f}%"
        )


# ==================== Training Utilities ====================
def create_model_for_deepsense6g(
    num_beams: int = 64,
    pretrained_vit: bool = False
) -> DeepSense6G_ViT_MoE_PEFT:
    """
    创建用于 DeepSense6G 的模型

    Args:
        num_beams: 波束数量 (默认64)
        pretrained_vit: 是否使用预训练 ViT (需要额外实现)

    Returns:
        模型实例
    """
    model = DeepSense6G_ViT_MoE_PEFT(
        img_size=224,
        patch_size=16,
        num_beams=num_beams,
        embed_dim=768,
        depth=12,
        num_heads=12,
        num_experts=8,
        num_experts_per_token=2,
        dropout=0.1,
        lora_rank=8,
        lora_alpha=16,
        use_image=True,
        use_lidar=True,
        use_radar=True,
        use_gps=True
    )

    # 冻结非 LoRA 参数
    model.get_trainable_parameters()

    return model


def compute_top_k_accuracy(logits: torch.Tensor, targets: torch.Tensor, k: int = 5) -> float:
    """
    计算 Top-K 波束预测准确率

    Args:
        logits: (batch, num_beams)
        targets: (batch,) - 真实波束索引
        k: Top-K

    Returns:
        准确率 (0-1)
    """
    _, pred_indices = torch.topk(logits, k, dim=-1)  # (batch, k)
    targets = targets.unsqueeze(-1).expand_as(pred_indices)  # (batch, k)
    correct = (pred_indices == targets).any(dim=-1).float()
    return correct.mean().item()


# ==================== Example Usage ====================
if __name__ == "__main__":
    # 创建模型
    model = create_model_for_deepsense6g(num_beams=64)
    model.print_trainable_parameters()

    # 模拟输入
    batch_size = 4
    image = torch.randn(batch_size, 3, 224, 224)
    lidar = torch.randn(batch_size, 1, 64, 64)
    radar = torch.randn(batch_size, 1, 64, 64)
    gps = torch.randn(batch_size, 3)

    # 前向传播
    beam_logits, load_balance_loss = model(
        image=image,
        lidar=lidar,
        radar=radar,
        gps=gps
    )

    print(f"\n输入形状:")
    print(f"  图像: {image.shape}")
    print(f"  LiDAR: {lidar.shape}")
    print(f"  雷达: {radar.shape}")
    print(f"  GPS: {gps.shape}")

    print(f"\n输出形状:")
    print(f"  波束 logits: {beam_logits.shape}")
    print(f"  负载均衡损失: {load_balance_loss.item():.4f}")

    # 计算 Top-5 准确率 (示例)
    targets = torch.randint(0, 64, (batch_size,))
    top5_acc = compute_top_k_accuracy(beam_logits, targets, k=5)
    print(f"\nTop-5 准确率: {top5_acc:.2%}")

    # 总损失示例
    criterion = nn.CrossEntropyLoss()
    beam_loss = criterion(beam_logits, targets)
    total_loss = beam_loss + load_balance_loss

    print(f"\n损失:")
    print(f"  波束预测损失: {beam_loss.item():.4f}")
    print(f"  负载均衡损失: {load_balance_loss.item():.4f}")
    print(f"  总损失: {total_loss.item():.4f}")
