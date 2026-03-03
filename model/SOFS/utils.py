import torch
import torch.nn.functional as F
from einops import rearrange


def conv_down_sample_vit(mask, patch_size=14):
    conv_param = torch.ones(patch_size, patch_size).cuda()
    down_sample_mask_vit = F.conv2d(
        mask,
        conv_param.unsqueeze(0).unsqueeze(0),
        stride=patch_size
    )
    down_sample_mask_vit = down_sample_mask_vit / (patch_size * patch_size)
    return down_sample_mask_vit


def Weighted_GAP(supp_feat, mask):
    supp_feat = supp_feat * mask
    feat_h, feat_w = supp_feat.shape[-2:][0], supp_feat.shape[-2:][1]
    area = F.avg_pool2d(mask, (supp_feat.size()[2], supp_feat.size()[3])) * feat_h * feat_w + 0.0005
    supp_feat = F.avg_pool2d(input=supp_feat, kernel_size=supp_feat.shape[-2:]) * feat_h * feat_w / area
    return supp_feat


def create_multiscale_feature(feat, scales=[2, 4], betas=[0.5, 0.25]):
    """
    Create multi-scale feature by concatenating local (original) and coarse (pooled) features.
    
    Args:
        feat: Input feature tensor (B, C, H, W)
        scales: List of pooling scales (e.g., [2, 4] for k=2 and k=4 avg pooling)
        betas: List of weights for each coarse scale (e.g., [0.5, 0.25])
    
    Returns:
        Multi-scale feature tensor (B, C*(1+len(scales)), H, W)
    """
    B, C, H, W = feat.shape
    features = [feat]  # Original (local) feature
    
    for scale, beta in zip(scales, betas):
        # Coarse feature via average pooling
        coarse = F.avg_pool2d(feat, kernel_size=scale, stride=scale, padding=0)
        # Upsample back to original resolution
        upsampled = F.interpolate(coarse, size=(H, W), mode='bilinear', align_corners=False)
        # Apply weight
        features.append(beta * upsampled)
    
    # Concatenate along channel dimension
    return torch.cat(features, dim=1)


def get_similarity_multiscale(q, s, mask, patch_size=14, conv_vit_down_sampling=False, 
                               use_multiscale=True, scales=[2, 4], betas=[0.5, 0.25]):
    """
    Compute cosine similarity with multi-scale features.
    
    Args:
        q: Query feature (B, C, H, W)
        s: Support feature (B, C, H, W)
        mask: Support mask
        use_multiscale: Whether to use multi-scale features
        scales: Pooling scales for coarse features
        betas: Weights for coarse features
    """
    if len(mask.shape) == 3:
        mask = mask.unsqueeze(1)
    if conv_vit_down_sampling:
        mask = conv_down_sample_vit(mask, patch_size=patch_size)
    else:
        mask = F.interpolate(
            (mask == 1).float(), q.shape[-2:],
            mode="bilinear",
            align_corners=False
        )
    
    cosine_eps = 1e-7
    
    # Apply multi-scale if enabled
    if use_multiscale:
        q = create_multiscale_feature(q, scales=scales, betas=betas)
        s = create_multiscale_feature(s, scales=scales, betas=betas)
    
    s = s * mask
    bsize, ch_sz, sp_sz, _ = q.size()[:]
    tmp_query = q
    tmp_query = tmp_query.contiguous().view(bsize, ch_sz, -1)
    tmp_query_norm = torch.norm(tmp_query, 2, 1, True)
    tmp_supp = s
    tmp_supp = tmp_supp.contiguous().view(bsize, ch_sz, -1).contiguous()
    tmp_supp = tmp_supp.contiguous().permute(0, 2, 1).contiguous()
    tmp_supp_norm = torch.norm(tmp_supp, 2, 2, True)
    similarity = torch.bmm(tmp_supp, tmp_query) / (torch.bmm(tmp_supp_norm, tmp_query_norm) + cosine_eps)
    similarity = similarity.max(1)[0]
    similarity = similarity.view(bsize, sp_sz * sp_sz)
    similarity = similarity.view(bsize, 1, sp_sz, sp_sz)
    return similarity


def get_similarity(q, s, mask, patch_size=14, conv_vit_down_sampling=False):
    if len(mask.shape) == 3:
        mask = mask.unsqueeze(1)
    if conv_vit_down_sampling:
        mask = conv_down_sample_vit(mask, patch_size=patch_size)
    else:
        mask = F.interpolate(
            (mask == 1).float(), q.shape[-2:],
            mode="bilinear",
            align_corners=False
        )
    cosine_eps = 1e-7
    s = s * mask
    bsize, ch_sz, sp_sz, _ = q.size()[:]
    tmp_query = q
    tmp_query = tmp_query.contiguous().view(bsize, ch_sz, -1)
    tmp_query_norm = torch.norm(tmp_query, 2, 1, True)
    tmp_supp = s
    tmp_supp = tmp_supp.contiguous().view(bsize, ch_sz, -1).contiguous()
    tmp_supp = tmp_supp.contiguous().permute(0, 2, 1).contiguous()
    tmp_supp_norm = torch.norm(tmp_supp, 2, 2, True)
    similarity = torch.bmm(tmp_supp, tmp_query) / (torch.bmm(tmp_supp_norm, tmp_query_norm) + cosine_eps)
    similarity = similarity.max(1)[0]
    similarity = similarity.view(bsize, sp_sz * sp_sz)
    similarity = similarity.view(bsize, 1, sp_sz, sp_sz)
    return similarity


def get_normal_similarity(tmp_q, tmp_s, mask, shot, patch_size=14, conv_vit_down_sampling=False):
    tmp_s = rearrange(tmp_s, "(b n) c h w -> b n c h w", n=shot)
    bs, shot, d, h, w = tmp_s.shape
    if conv_vit_down_sampling:
        tmp_mask = conv_down_sample_vit(mask, patch_size=patch_size)
    else:
        tmp_mask = F.interpolate(mask,
                                 size=(h, w),
                                 mode="bilinear",
                                 align_corners=False)
    tmp_mask = rearrange(tmp_mask, "(b n) 1 h w -> b n 1 h w", n=shot)

    # b h*w c
    tmp_q = tmp_q.reshape(bs, d, -1).permute(0, 2, 1)

    tmp_s = tmp_s.reshape(bs, shot, d, -1).permute(0, 2, 1, 3).reshape(bs, d, -1).permute(
        0, 2, 1)
    tmp_mask = tmp_mask.reshape(bs, shot, 1, -1).permute(0, 2, 1, 3).reshape(bs, 1, -1)

    l2_normalize_s = F.normalize(tmp_s, dim=2)
    l2_normalize_q = F.normalize(tmp_q, dim=2)

    # b hw (n*hw)
    similarity = torch.bmm(l2_normalize_q, l2_normalize_s.permute(0, 2, 1))

    # for abnormal segmentation
    normal_similarity = similarity * (1 - tmp_mask)
    normal_cos_dis = 1 - normal_similarity.max(2)[0]

    min_max_abnormal_dis = normal_cos_dis.view(bs, 1, h, w)
    return min_max_abnormal_dis


def get_normal_similarity_multiscale(tmp_q, tmp_s, mask, shot, patch_size=14, conv_vit_down_sampling=False,
                                      use_multiscale=True, scales=[2, 4], betas=[0.5, 0.25]):
    """
    Compute normal similarity with multi-scale features for detecting both small defects and large pattern anomalies.
    
    Args:
        tmp_q: Query feature (B, C, H, W)
        tmp_s: Support feature ((B*N), C, H, W)
        mask: Support mask
        shot: Number of shots
        use_multiscale: Whether to use multi-scale features
        scales: Pooling scales for coarse features
        betas: Weights for coarse features
    """
    # Apply multi-scale if enabled (before reshaping)
    if use_multiscale:
        tmp_q = create_multiscale_feature(tmp_q, scales=scales, betas=betas)
        tmp_s = create_multiscale_feature(tmp_s, scales=scales, betas=betas)
    
    tmp_s = rearrange(tmp_s, "(b n) c h w -> b n c h w", n=shot)
    bs, shot, d, h, w = tmp_s.shape
    if conv_vit_down_sampling:
        tmp_mask = conv_down_sample_vit(mask, patch_size=patch_size)
    else:
        tmp_mask = F.interpolate(mask,
                                 size=(h, w),
                                 mode="bilinear",
                                 align_corners=False)
    tmp_mask = rearrange(tmp_mask, "(b n) 1 h w -> b n 1 h w", n=shot)

    # b h*w c
    tmp_q = tmp_q.reshape(bs, d, -1).permute(0, 2, 1)

    tmp_s = tmp_s.reshape(bs, shot, d, -1).permute(0, 2, 1, 3).reshape(bs, d, -1).permute(
        0, 2, 1)
    tmp_mask = tmp_mask.reshape(bs, shot, 1, -1).permute(0, 2, 1, 3).reshape(bs, 1, -1)

    l2_normalize_s = F.normalize(tmp_s, dim=2)
    l2_normalize_q = F.normalize(tmp_q, dim=2)

    # b hw (n*hw)
    similarity = torch.bmm(l2_normalize_q, l2_normalize_s.permute(0, 2, 1))

    # for abnormal segmentation
    normal_similarity = similarity * (1 - tmp_mask)
    normal_cos_dis = 1 - normal_similarity.max(2)[0]

    min_max_abnormal_dis = normal_cos_dis.view(bs, 1, h, w)
    return min_max_abnormal_dis
