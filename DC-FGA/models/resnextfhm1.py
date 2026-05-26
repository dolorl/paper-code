import torch
from torch import Tensor
import torch.nn as nn
from typing import Type, Any, Callable, Union, List, Optional
import torch.nn.functional as F
import math


class FHM(nn.Module):

    def __init__(self, num_classes, feat_dim, beta=0.9, m=3, c=4, start_epoch=20):
        super(FHM, self).__init__()
        self.num_classes = num_classes
        self.beta = beta
        self.m = m
        self.c = c
        self.start_epoch = start_epoch 
        
        self.register_buffer('running_mean', torch.zeros(num_classes, feat_dim))
        self.register_buffer('running_var', torch.ones(num_classes, feat_dim))
        self.register_buffer('is_initialized', torch.zeros(num_classes, dtype=torch.bool))

    def update_stats(self, features, labels):
        unique_labels = labels.unique()
        for label in unique_labels:
            cls_feats = features[labels == label]
            if cls_feats.shape[0] == 0: continue
            
            current_mean = cls_feats.mean(dim=0).detach()
            current_var = cls_feats.var(dim=0, unbiased=False).detach()
            idx = label.item()
            
            if not self.is_initialized[idx]:
                self.running_mean[idx] = current_mean
                self.running_var[idx] = current_var
                self.is_initialized[idx] = True
            else:
                self.running_mean[idx] = self.beta * self.running_mean[idx] + (1 - self.beta) * current_mean
                self.running_var[idx] = self.beta * self.running_var[idx] + (1 - self.beta) * current_var

    def forward(self, features, labels, epoch=0, class_counts_list=None):
        if self.training:
            self.update_stats(features, labels) 
        if not self.training or epoch < self.start_epoch:
            return None, None

   
        if class_counts_list is not None:
            counts = torch.tensor(class_counts_list, device=features.device, dtype=torch.float)
            probs = 1.0 / (counts + 1e-6)
            probs = probs / probs.sum()
        else:
            probs = torch.ones(self.num_classes, device=features.device) / self.num_classes

        num_sample = min(self.c, self.num_classes)
        selected_indices = torch.multinomial(probs, num_sample, replacement=False)
        
        hallucinated_feats_list = []
        hallucinated_labels_list = []

  
        for idx in selected_indices:
            if not self.is_initialized[idx]: continue
            
            mean = self.running_mean[idx]
            std = torch.sqrt(self.running_var[idx] + 1e-6)
            

            noise_scale = 0.25 
            
            epsilon = torch.randn(self.m, features.shape[1], device=features.device)
            new_features = mean + epsilon * std * noise_scale
            
            hallucinated_feats_list.append(new_features)
            hallucinated_labels_list.append(torch.full((self.m,), idx, device=features.device, dtype=torch.long))

        if len(hallucinated_feats_list) > 0:
            return torch.cat(hallucinated_feats_list, dim=0), torch.cat(hallucinated_labels_list, dim=0)
        else:
            return None, None


class Attention(nn.Module):

    def __init__(self, embedding_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.embedding_dim = embedding_dim
        self.head_dim = embedding_dim // num_heads
        assert self.head_dim * num_heads == embedding_dim

        self.q_proj = nn.Linear(embedding_dim, embedding_dim)
        self.k_proj = nn.Linear(embedding_dim, embedding_dim)
        self.v_proj = nn.Linear(embedding_dim, embedding_dim)
        self.out_proj = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, q, k, v):
        # q: (B, Nq, C)
        # k, v: (B, Nk, C)
        B, Nq, C = q.shape
        Nk = k.shape[1]

        q = self.q_proj(q).reshape(B, Nq, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(k).reshape(B, Nk, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(v).reshape(B, Nk, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # Attention Score
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = torch.softmax(attn, dim=-1)

        # Output
        out = (attn @ v).transpose(1, 2).reshape(B, Nq, C)
        return self.out_proj(out)

class TwoWayClassRefiner(nn.Module):
    def __init__(self, feat_dim, num_classes, num_heads=4):
        super().__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        

        self.class_tokens = nn.Parameter(torch.Tensor(num_classes, feat_dim))

        self.attn_feat_to_token = Attention(feat_dim, num_heads)
        self.norm_attn = nn.LayerNorm(feat_dim)

        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, feat_dim * 2),
            nn.GELU(),
            nn.Linear(feat_dim * 2, feat_dim)
        )
        self.norm_mlp = nn.LayerNorm(feat_dim)
        

        self.scale = nn.Parameter(torch.tensor(10.0))
        
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.normal_(self.class_tokens, mean=0, std=0.01)
        nn.init.constant_(self.scale, 10.0)

    def forward(self, x):

        B, C = x.shape
    
        image_feats = x.unsqueeze(1)
        
        tokens = self.class_tokens.unsqueeze(0).expand(B, -1, -1)
        

        feat_update = self.attn_feat_to_token(q=image_feats, k=tokens, v=tokens)
        image_feats = self.norm_attn(image_feats + feat_update)
        
        # MLP
        image_feats = self.norm_mlp(image_feats + self.mlp(image_feats))
        

        feat_final = image_feats.squeeze(1) # (B, C)
        

        feat_norm = F.normalize(feat_final, p=2, dim=1)
        tokens_norm = F.normalize(self.class_tokens, p=2, dim=1)

        logits = self.scale * F.linear(feat_norm, tokens_norm)
        
        return logits


def conv3x3(in_planes: int, out_planes: int, stride: int = 1, groups: int = 1, dilation: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation)

def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

class BasicBlock(nn.Module):
    expansion: int = 1
    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample: Optional[nn.Module] = None,
            groups: int = 1, base_width: int = 64, dilation: int = 1, norm_layer: Optional[Callable[..., nn.Module]] = None) -> None:
        super(BasicBlock, self).__init__()
        if norm_layer is None: norm_layer = nn.BatchNorm2d
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample

    def forward(self, x: Tensor) -> Tensor:
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None: identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out

class Bottleneck(nn.Module):
    expansion: int = 4
    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample: Optional[nn.Module] = None,
            groups: int = 1, base_width: int = 64, dilation: int = 1, norm_layer: Optional[Callable[..., nn.Module]] = None) -> None:
        super(Bottleneck, self).__init__()
        if norm_layer is None: norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.)) * groups
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride, groups, dilation)
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x: Tensor) -> Tensor:
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        if self.downsample is not None: identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out

class ResNet(nn.Module):
    def __init__(self, block: Type[Union[BasicBlock, Bottleneck]], layers: List[int], num_classes: int = 1000,
            zero_init_residual: bool = False, groups: int = 1, width_per_group: int = 64,
            replace_stride_with_dilation: Optional[List[bool]] = None, norm_layer: Optional[Callable[..., nn.Module]] = None,
            cifar: bool = False) -> None:
        super(ResNet, self).__init__()
        if norm_layer is None: norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer
        self.inplanes = 64
        self.dilation = 1
        if replace_stride_with_dilation is None: replace_stride_with_dilation = [False, False, False]
        self.groups = groups
        self.base_width = width_per_group
        
        if cifar:
            self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=3, stride=1, padding=1, bias=False)
            self.bn1 = norm_layer(self.inplanes)
            self.relu = nn.ReLU(inplace=True)
        else:
            self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=7, stride=2, padding=3, bias=False)
            self.bn1 = norm_layer(self.inplanes)
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.layer1 = self._make_layer(block, 64, layers[0])
        if len(layers) > 1: self.layer2 = self._make_layer(block, 128, layers[1], stride=2, dilate=replace_stride_with_dilation[0])
        if len(layers) > 2: self.layer3 = self._make_layer(block, 256, layers[2], stride=2, dilate=replace_stride_with_dilation[1])
        if len(layers) > 3: self.layer4 = self._make_layer(block, 512, layers[3], stride=2, dilate=replace_stride_with_dilation[2])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        for m in self.modules():
            if isinstance(m, nn.Conv2d): nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)): nn.init.constant_(m.weight, 1); nn.init.constant_(m.bias, 0)

    def _make_layer(self, block: Type[Union[BasicBlock, Bottleneck]], planes: int, blocks: int, stride: int = 1, dilate: bool = False) -> nn.Sequential:
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation
        if dilate: self.dilation *= stride; stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(conv1x1(self.inplanes, planes * block.expansion, stride), norm_layer(planes * block.expansion))
        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, self.groups, self.base_width, previous_dilation, norm_layer))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, groups=self.groups, base_width=self.base_width, dilation=self.dilation, norm_layer=norm_layer))
        return nn.Sequential(*layers)

    def _forward_impl(self, x: Tensor) -> Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        if hasattr(self, 'maxpool'): x = self.maxpool(x)
        x = self.layer1(x)
        if hasattr(self, 'layer2'): x = self.layer2(x)
        if hasattr(self, 'layer3'): x = self.layer3(x)
        if hasattr(self, 'layer4'): x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x

    def forward(self, x: Tensor) -> Tensor:
        return self._forward_impl(x)

def _resnet(arch: str, block: Type[Union[BasicBlock, Bottleneck]], layers: List[int], **kwargs: Any) -> ResNet:
    model = ResNet(block, layers, **kwargs)
    return model

def resnet50(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> ResNet:
    return _resnet('resnet50', Bottleneck, [3, 4, 6, 3], **kwargs)

def resnext50(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> ResNet:
    kwargs['groups'] = 32
    kwargs['width_per_group'] = 4
    return _resnet('resnext50_32x4d', Bottleneck, [3, 4, 6, 3], **kwargs)

def resnet32(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> ResNet:
    kwargs['cifar'] = True
    return _resnet('resnet32', BasicBlock, [5, 5, 5], **kwargs)

model_dict = {
    'resnet50': [resnet50, 2048],
    'resnext50': [resnext50, 2048],
    'resnet32': [resnet32, 256] 
}

class Model(nn.Module):
    def __init__(self, num_classes=1000, name='resnet50', head='mlp', use_norm=True, feat_dim=128, cls_num_list=None):
        super(Model, self).__init__()
        model_fun, dim_in = model_dict[name]
        self.encoder = model_fun()
        

        self.fhm = FHM(num_classes=num_classes, feat_dim=dim_in, start_epoch=20)
        self.cls_num_list = cls_num_list
        
        if head == 'mlp':
            self.head = nn.Sequential(nn.Linear(dim_in, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True),
                                      nn.Linear(512, feat_dim))
        else:
            raise NotImplementedError('head not supported')
            

        self.classifier = TwoWayClassRefiner(feat_dim=dim_in, num_classes=num_classes)
            
        self.head_fc = nn.Sequential(nn.Linear(dim_in, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True),
                                   nn.Linear(512, feat_dim))

    def forward(self, x, labels=None, epoch=0): 

        feat = self.encoder(x)

        feat_mlp = F.normalize(self.head(feat), dim=1)
        total_feat_for_cls = feat
        hallucinated_labels = None
        
        if self.training and labels is not None:
            h_feats, h_labels = self.fhm(feat, labels, epoch=epoch, class_counts_list=self.cls_num_list)
            if h_feats is not None:
                total_feat_for_cls = torch.cat([feat, h_feats], dim=0)
                hallucinated_labels = h_labels 
        
        logits = self.classifier(total_feat_for_cls)
        
        centers_logits = F.normalize(self.head_fc(self.classifier.class_tokens), dim=1)
        
        if self.training and hallucinated_labels is not None:
            return feat_mlp, logits, centers_logits, hallucinated_labels
        else:
            return feat_mlp, logits, centers_logits
