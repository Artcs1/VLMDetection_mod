# ライブラリ
import torch
import torch.nn as nn
import clip


class TextCLIP(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = (
            x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)]
            @ self.text_projection
        )

        return x


class TextCLIP_origin(nn.Module):
    def __init__(self, model):
        super(TextCLIP_origin, self).__init__()
        self.model = model

    def forward(self, text):
        return self.model.encode_text(text)


class ImageCLIP(nn.Module):
    def __init__(self, model):
        super(ImageCLIP, self).__init__()
        self.model = model

    def forward(self, image):
        return self.model.encode_image(image)


def create_logits(x1, x2, logit_scale):
    x1 = x1 / x1.norm(dim=-1, keepdim=True)
    x2 = x2 / x2.norm(dim=-1, keepdim=True)

    # cosine similarity as logits
    logits_per_x1 = logit_scale * x1 @ x2.t()
    logits_per_x2 = logit_scale * x2 @ x1.t()

    # shape = [global_batch_size, global_batch_size]
    return logits_per_x1, logits_per_x2


class Group_CLIP(nn.Module):
    def __init__(self, cfg, device, clip_model):
        super().__init__()
        self.device = device
        self.model = clip_model
        self.model_text = TextCLIP(self.model)
        self.model_image = ImageCLIP(self.model)
        self.model_text = torch.nn.DataParallel(
            self.model_text, device_ids=cfg.device_ids
        )
        self.model_image = torch.nn.DataParallel(
            self.model_image, device_ids=cfg.device_ids
        )

    def create_logits(self, x1, x2, logit_scale):
        x1 = x1 / x1.norm(dim=-1, keepdim=True)
        x2 = x2 / x2.norm(dim=-1, keepdim=True)

        # cosine similarity as logits
        logits_per_x1 = logit_scale * x1 @ x2.t()
        logits_per_x2 = logit_scale * x2 @ x1.t()

        # shape = [global_batch_size, global_batch_size]
        return logits_per_x1, logits_per_x2

    def forward(self, img, prompts, tokenized_prompts):
        image_embedding = self.model_image(img)
        text_embedding = self.model_text(prompts, tokenized_prompts)
        logit_scale = self.model.logit_scale.exp()
        logits_per_image, logits_per_text = self.create_logits(
            image_embedding, text_embedding, logit_scale
        )
        return logits_per_image
