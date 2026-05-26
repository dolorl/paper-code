# import torch
# import torch.nn.functional as F
# import torch.nn as nn


# def mask_correlated_samples(batch_size):
#     N = 2 * batch_size
#     mask = torch.ones((N, N))
#     mask = mask.fill_diagonal_(0)
#     for i in range(batch_size):
#         mask[i, batch_size + i] = 0
#         mask[batch_size + i, i] = 0
#     mask = mask.bool()
#     return mask


# def compute_infonce_loss(z_i, z_j, temperature, reduction: str = 'mean'):
#     batch_size = z_i.size(0)
#     mask = mask_correlated_samples(batch_size)
#     N = 2 * batch_size
#     z = torch.cat((z_i, z_j), dim=0)

#     sim = torch.matmul(z, z.T) / temperature
#     sim_i_j = torch.diag(sim, batch_size)
#     sim_j_i = torch.diag(sim, -batch_size)

#     positive_samples = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)
#     negative_samples = sim[mask].reshape(N, -1)

#     labels = torch.zeros(N).to(positive_samples.device).long()
#     logits = torch.cat((positive_samples, negative_samples), dim=1)
#     return F.cross_entropy(logits, labels, reduction=reduction)

# class InstanceLoss(nn.Module):
#     def __init__(self, temperature, batch_size):
#         super(InstanceLoss, self).__init__()
#         self.temperature = temperature
#         self.batch_size = batch_size
#         self.mask = self.mask_correlated_samples(batch_size)  # 提前计算并保存 mask

#     def mask_correlated_samples(self, batch_size):
#         N = 2 * batch_size
#         mask = torch.ones((N, N))
#         mask.fill_diagonal_(0)
#         for i in range(batch_size):
#             mask[i, batch_size + i] = 0
#             mask[batch_size + i, i] = 0
#         return mask.bool()  # 确保返回布尔类型的 mask

#     def forward(self, z_i, z_j):
#         batch_size = z_i.size(0)
#         N = 2 * batch_size
#         z = torch.cat((z_i, z_j), dim=0)       
#         self.mask = self.mask_correlated_samples(batch_size)
#         # print(f"Mask shape: {self.mask.shape}")  # 打印 mask 的形状

#         sim = torch.matmul(z, z.T) / self.temperature
#         positive_samples = torch.cat((torch.diag(sim, batch_size), torch.diag(sim, -batch_size)), dim=0)
#         negative_samples = sim[self.mask].reshape(N, -1)  # 使用预计算好的 mask

#         labels = torch.zeros(N).to(z.device).long()
#         logits = torch.cat((positive_samples.unsqueeze(1), negative_samples), dim=1)
#         loss = F.cross_entropy(logits, labels)
#         return loss


# if __name__ == '__main__':
#     x1 = torch.zeros(128, 10)
#     x2 = torch.zeros(128, 10)
#     loss = compute_infonce_loss(x1, x2, 1.0, reduction='none')
#     print(loss.size())

import torch
import torch.nn.functional as F
import torch.nn as nn

class InstanceLoss(nn.Module):
    def __init__(self, temperature, batch_size, reduction='mean'):
        super(InstanceLoss, self).__init__()
        self.temperature = temperature
        self.batch_size = batch_size
        self.reduction = reduction

    def mask_correlated_samples(self, batch_size):
        """
        创建一个 mask 矩阵，屏蔽掉正样本对的相似度计算（即，避免样本与自身比较）。
        """
        N = 2 * batch_size
        mask = torch.ones((N, N), device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
        mask.fill_diagonal_(0)  # 填充对角线为0，避免样本与自己比较
        for i in range(batch_size):
            mask[i, batch_size + i] = 0  # 避免同一对正样本进行对比
            mask[batch_size + i, i] = 0  # 避免同一对正样本进行对比
        return mask.bool()  # 返回布尔类型的 mask

    def forward(self, z_i, z_j):
        """
        计算对比损失。输入 z_i 和 z_j 是通过不同的数据增强得到的嵌入表示。
        """
        batch_size = z_i.size(0)
        N = 2 * batch_size
        z = torch.cat((z_i, z_j), dim=0)  # 合并两个增强视图

        # 计算相似度矩阵
        sim = torch.matmul(z, z.T) / self.temperature  # 除以温度进行缩放

        # 动态生成 mask，确保与 sim 矩阵大小一致
        mask = self.mask_correlated_samples(batch_size)

        # 提取正样本（对角线上的元素）
        positive_samples = torch.cat((torch.diag(sim, batch_size), torch.diag(sim, -batch_size)), dim=0)
        negative_samples = sim[mask].reshape(N, -1)  # 使用动态生成的 mask 提取负样本

        # 为交叉熵损失构造标签，正样本的标签为0，负样本的标签为1及以上
        labels = torch.zeros(N, device=z.device).long()

        # 将正负样本拼接并计算损失
        logits = torch.cat((positive_samples.unsqueeze(1), negative_samples), dim=1)
        loss = F.cross_entropy(logits, labels, reduction=self.reduction)
        return loss

# 测试 InstanceLoss
if __name__ == '__main__':
    x1 = torch.randn(128, 10).cuda()  # 模拟一个 batch 的嵌入
    x2 = torch.randn(128, 10).cuda()  # 另一个批次的嵌入（经过增强的视图）
    
    loss_fn = InstanceLoss(temperature=0.07, batch_size=128, reduction='mean')
    loss = loss_fn(x1, x2)
    print(f"Loss: {loss.item()}")
