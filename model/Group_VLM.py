import math
import torch
import torch.nn.functional as F
from torch import nn
from einops import repeat
from einops.layers.torch import Rearrange


class TemporalDenseConvLayer1(nn.Module):

    def __init__(self, indim, outdim, middle_dim, num_convs=2):
        super().__init__()
        self.convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(
                        indim + i * middle_dim,
                        middle_dim,
                        3,
                        1,
                        1,
                        bias=False,
                        padding_mode="replicate",
                    ),
                    nn.BatchNorm1d(middle_dim),
                    nn.ReLU(),
                )
                for i in range(num_convs)
            ]
        )
        self.outconv = nn.Sequential(
            nn.Conv1d(
                indim + num_convs * middle_dim,
                outdim,
                3,
                1,
                1,
                bias=False,
                padding_mode="replicate",
            ),
            nn.BatchNorm1d(outdim),
            nn.ReLU(),
        )

    def forward(self, x):
        # x : [ num_person, feature_dim, seq_len]
        for cv in self.convs:
            x1 = cv(x)
            x = torch.cat([x, x1], dim=1)
        return self.outconv(x)


class TrajEmbedding(nn.Module):

    def __init__(
        self,
        indim,
        temporal_hidden_dim1,
        temporal_hidden_middle_dim1,
        temporal_hidden_layernum1,
    ):
        super().__init__()
        self.temporal_conv1 = TemporalDenseConvLayer1(
            indim,
            temporal_hidden_dim1,
            temporal_hidden_middle_dim1,
            temporal_hidden_layernum1,
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, temporal_hidden_dim1))

    def forward(self, x):
        x = self.temporal_conv1(x)
        x = torch.transpose(x, 1, 2)
        cls_tokens = repeat(self.cls_token, "1 1 d -> b 1 d", b=x.shape[0])
        x = torch.concat([cls_tokens, x], dim=1)
        return x


class BertLayerNorm(nn.Module):

    def __init__(self, hidden_size: float, eps: float = 1e-6):
        super(BertLayerNorm, self).__init__()
        self.gamma = nn.Parameter(torch.ones(hidden_size))
        self.beta = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps
        return

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.gamma * x + self.beta


class BertEmbeddings(nn.Module):

    def __init__(self, config: dict):
        super(BertEmbeddings, self).__init__()

        self.config = config

        self.src_pos_enc = nn.Embedding(
            config.max_position_embeddings, config.hidden_size, padding_idx=2
        )

        self.LayerNorm = BertLayerNorm(config.hidden_size, eps=1e-6)

        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        self.traj_emb = TrajEmbedding(
            config.indim,
            config.temporal_hidden_dim1,
            config.temporal_hidden_middle_dim1,
            config.temporal_hidden_layernum1,
        ).float()

        return

    def forward(
        self, input_ids: torch.Tensor, token_type_ids: torch.Tensor = None
    ) -> torch.Tensor:

        input_ids = self.traj_emb(input_ids.float())

        if self.config.scale_emb:
            input_ids *= self.config.hidden_size**0.5

        position_ids = torch.arange(
            input_ids.size(1), dtype=torch.long, device=input_ids.device
        )
        # print(position_ids.shape)
        position_ids = position_ids.unsqueeze(0).expand_as(
            torch.zeros((input_ids.shape[0], input_ids.shape[1]))
        )
        src_pos_emb = self.src_pos_enc(position_ids)

        embeddings = input_ids + src_pos_emb
        embeddings = self.dropout(self.LayerNorm(embeddings))

        return embeddings


class BertLayer(nn.Module):

    def __init__(self, config: dict):
        super(BertLayer, self).__init__()

        self.src_attn = BertAttention(config)
        self.intrmed = BertIntermediate(config)
        self.src_out = BertOutput(config)
        return

    def forward(
        self,
        src_hidden: torch.Tensor,
        src_attn_mask: torch.Tensor = None,
        src_attn_flg=False,
    ) -> torch.Tensor:

        if src_attn_flg:
            src_attn_out, src_attn_prb = self.src_attn(
                src_hidden, src_attn_mask, src_attn_flg
            )

            intermediate_output = self.intrmed(src_attn_out)

            src_layer_output = self.src_out(intermediate_output, src_attn_out)

            return src_layer_output, src_attn_prb

        elif not src_attn_flg:
            src_attn_out = self.src_attn(src_hidden, src_attn_mask, src_attn_flg)

            intermediate_output = self.intrmed(src_attn_out)

            src_layer_output = self.src_out(intermediate_output, src_attn_out)

            return src_layer_output


class BertAttention(nn.Module):

    def __init__(self, config: dict):
        super(BertAttention, self).__init__()
        self.src_selfattn = BertSelfAttention(config)
        self.src_output = BertSelfOutput(config)
        return

    def forward(
        self,
        hidden_state: torch.Tensor,
        attention_mask: torch.Tensor,
        attention_show_flg=False,
    ) -> torch.Tensor:
        if attention_show_flg:
            self_output, attention_probs = self.src_selfattn(
                hidden_state, attention_mask, attention_show_flg
            )
            attention_output = self.src_output(self_output, hidden_state)

            return attention_output, attention_probs

        elif not attention_show_flg:
            self_output = self.src_selfattn(
                hidden_state, attention_mask, attention_show_flg
            )
            attention_output = self.src_output(self_output, hidden_state)

            return attention_output


class BertSelfAttention(nn.Module):
    """scaled dot-product attention(SDA) + multi-head attention(MHA)クラス"""

    def __init__(self, config: dict):
        super(BertSelfAttention, self).__init__()

        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)

        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)
        return

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        new_x_shape = x.size()[:-1] + (
            self.num_attention_heads,
            self.attention_head_size,
        )
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(
        self,
        hidden_state: torch.Tensor,
        attention_mask: torch.Tensor = None,
        attention_show_flg=False,
    ) -> torch.Tensor:
        mixed_query_layer = self.query(hidden_state)
        mixed_key_layer = self.key(hidden_state)
        mixed_value_layer = self.value(hidden_state)

        query_layer = self.split_heads(mixed_query_layer)
        key_layer = self.split_heads(mixed_key_layer)
        value_layer = self.split_heads(mixed_value_layer)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)

        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        attention_probs = self.dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer)

        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)

        if attention_show_flg:
            return context_layer, attention_probs

        elif not attention_show_flg:
            return context_layer


class BertSelfOutput(nn.Module):

    def __init__(self, config: dict):
        super(BertSelfOutput, self).__init__()

        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.LayerNorm = BertLayerNorm(config.hidden_size, eps=1e-6)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        return

    def forward(
        self, hidden_state: torch.Tensor, input_tensor: torch.Tensor
    ) -> torch.Tensor:
        hidden_state = self.dropout(self.dense(hidden_state))
        hidden_state = self.LayerNorm(hidden_state + input_tensor)
        return hidden_state


def gelu(x: torch.Tensor) -> torch.Tensor:
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def mish(x: torch.Tensor) -> torch.Tensor:
    return x * torch.tanh(F.softplus(x))


def Swish(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


class BertIntermediate(nn.Module):

    def __init__(self, config: dict):
        super(BertIntermediate, self).__init__()

        self.dense = nn.Linear(config.hidden_size, config.intermediate_size)
        self.intermediate_act_fn = gelu
        # self.intermediate_act_fn = mish
        return

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:

        hidden_states = self.intermediate_act_fn(self.dense(hidden_states))
        return hidden_states


class BertOutput(nn.Module):

    def __init__(self, config):
        super(BertOutput, self).__init__()

        self.dense = nn.Linear(config.intermediate_size, config.hidden_size)
        self.LayerNorm = BertLayerNorm(config.hidden_size, eps=1e-6)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        return

    def forward(
        self, hidden_states: torch.Tensor, input_tensor: torch.Tensor
    ) -> torch.Tensor:
        hidden_states = self.dropout(self.dense(hidden_states))
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


class BertEncoder(nn.Module):

    def __init__(self, config):
        super(BertEncoder, self).__init__()

        self.layer = nn.ModuleList(
            [BertLayer(config) for _ in range(config.num_hidden_layers)]
        )
        return

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor = None,
        output_all_encoded_layers: bool = False,
        attention_show_flg: bool = False,
    ):

        all_encoder_layers = []

        for layer_module in self.layer:

            if attention_show_flg:
                hidden_states, attention_probs = layer_module(
                    hidden_states, attention_mask, attention_show_flg
                )

            elif not attention_show_flg:
                hidden_states = layer_module(
                    hidden_states, attention_mask, attention_show_flg
                )

            if output_all_encoded_layers:
                all_encoder_layers.append(hidden_states)

        if not output_all_encoded_layers:
            all_encoder_layers.append(hidden_states)

        if attention_show_flg:
            return all_encoder_layers, attention_probs

        elif not attention_show_flg:
            return all_encoder_layers


class BertPooler(nn.Module):

    def __init__(self, config):
        super(BertPooler, self).__init__()

        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = nn.Tanh()
        return

    def forward(self, hidden_states: torch.Tensor, frame=None) -> torch.Tensor:
        if frame == None:
            first_token_tensor = hidden_states[:, 0]
        else:
            row_indices = torch.arange(frame.size(0))
            first_token_tensor = hidden_states[row_indices, frame]
        pooled_output = self.activation(self.dense(first_token_tensor))
        return pooled_output


class MLPHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.fusion_type == "Add":
            self.net = nn.Sequential(
                nn.LayerNorm(config.hidden_size),
                nn.Linear(config.hidden_size, config.clip_hidden_size),
                nn.Tanh(),
            )
        elif config.fusion_type == "Concat":
            self.net = nn.Sequential(
                nn.LayerNorm(config.hidden_size),
                nn.Linear(config.hidden_size, config.hidden_size),
                nn.Tanh(),
            )

    def forward(self, x):
        x = self.net(x)
        return x


class BertModel(nn.Module):

    def __init__(self, config):
        super(BertModel, self).__init__()

        self.embeddings = BertEmbeddings(config)
        self.encoder = BertEncoder(config)
        self.pooler = BertPooler(config)
        self.mlphead = MLPHead(config)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor = None,
        output_all_encoded_layers: bool = False,
        attention_show_flg: bool = False,
        frame=None,
    ):

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)

        extended_attention_mask = attention_mask.unsqueeze(1)
        extended_attention_mask = extended_attention_mask.to(dtype=torch.float32)

        embedding_output = self.embeddings(input_ids, token_type_ids)

        if attention_show_flg:
            encoded_layers, attention_probs = self.encoder(
                embedding_output,
                extended_attention_mask,
                output_all_encoded_layers,
                attention_show_flg,
            )

        elif not attention_show_flg:
            encoded_layers = self.encoder(
                embedding_output,
                extended_attention_mask,
                output_all_encoded_layers,
                attention_show_flg,
            )

        if frame == None:
            pooled_output = self.pooler(encoded_layers[-1])
        else:
            pooled_output = self.pooler(encoded_layers[-1], frame)

        if not output_all_encoded_layers:
            encoded_layers = encoded_layers[-1]

        if attention_show_flg == True:
            output = self.mlphead(encoded_layers[-1][:, 1:, :])
            return encoded_layers, attention_probs, output

        elif attention_show_flg == False:
            pooled_output = self.mlphead(pooled_output)
            return pooled_output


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
        x = (
            x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)]
            @ self.text_projection
        )

        return x


class ImageCLIP(nn.Module):

    def __init__(self, model):
        super(ImageCLIP, self).__init__()
        self.model = model

    def forward(self, image):
        return self.model.encode_image(image)


class Fusion_Layer(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.textencoder == False:
            outdim = 2
        else:
            outdim = config.clip_hidden_size
        if config.add_layer == True:
            self.net = nn.Sequential(
                nn.LayerNorm(config.hidden_size + config.clip_hidden_size),
                nn.Linear(
                    config.hidden_size + config.clip_hidden_size,
                    config.hidden_size + config.clip_hidden_size,
                ),
                nn.ReLU(),
                nn.Linear(config.hidden_size + config.clip_hidden_size, outdim),
                nn.ReLU(),
            )
        else:
            self.net = nn.Sequential(
                nn.LayerNorm(config.hidden_size + config.clip_hidden_size),
                nn.Linear(config.hidden_size + config.clip_hidden_size, outdim),
                nn.Tanh(),
            )

    def forward(self, x):
        x = self.net(x)
        return x


class CLIP_BERT(nn.Module):

    def __init__(self, clip_model, bert_config, device):
        super().__init__()
        if bert_config.joint == None:
            for name, param in clip_model.named_parameters():
                param.requires_grad = False
        else:
            #self.clip_model = clip_model
            pass
        self.model_text = TextCLIP(clip_model)
        self.model_image = ImageCLIP(clip_model)
        self.bert = BertModel(bert_config)
        self.logit_scale = clip_model.logit_scale.exp()
        self.fusion_type = bert_config.fusion_type
        self.fusion = Fusion_Layer(bert_config)
        self.textencoder = bert_config.textencoder
        self.bert_config = bert_config
        self.device = device

    def create_logits(self, x1, x2, logit_scale):
        x1 = x1 / x1.norm(dim=-1, keepdim=True)
        x2 = x2 / x2.norm(dim=-1, keepdim=True)

        # cosine similarity as logits
        logits_per_x1 = logit_scale * x1 @ x2.t()
        logits_per_x2 = logit_scale * x2 @ x1.t()

        # shape = [global_batch_size, global_batch_size]
        return logits_per_x1, logits_per_x2

    def forward(self, img, traj, frame=None):
        if self.bert_config.trajectory == True:
            traj = self.bert(
                input_ids=traj,
                attention_mask=None,
                token_type_ids=None,
                output_all_encoded_layers=False,
                attention_show_flg=False,
                frame=frame,
            )
        else:
            traj = torch.full((traj.size(0), self.bert_config.hidden_size), 1.0).to(
                self.device
            )  
        if self.bert_config.appearance == True:
            img_feature = self.model_image(img)
        else:
            img_feature = torch.full(
                (img.size(0), self.bert_config.clip_hidden_size), 1.0
            ).to(
                self.device
            )  
        # traj = self.bert(input_ids=traj,attention_mask=None,token_type_ids=None,output_all_encoded_layers=False,attention_show_flg=False,frame=frame)
        # img_feature = self.model_image(img)
        # print("traj",traj.shape)
        # print("img", img_feature.shape)
        if self.fusion_type == "Add":
            group_feature = traj + img_feature
        elif self.fusion_type == "Concat":
            group_feature = torch.concat([img_feature, traj], dim=1)
            group_feature = self.fusion(group_feature)
        # print("group_feature", group_feature.shape)
        # print("text_embedding", self.text_embedding.shape)
        if self.textencoder == False:
            return group_feature
        group_feature = group_feature.to(self.text_embedding.dtype)
        logits_per_image, logits_per_text = self.create_logits(
            group_feature, self.text_embedding, self.logit_scale
        )
        return logits_per_image

class CLIP_BERT_othermodel(nn.Module):
    """
    CLIP+BERTのクラス
    
    Attributes
    ----------
    clip_model : object
    　clipの何かしらのモデル
    bert_config : object
    　bertのコンフィグファイル
    prompt : list
    　テキストプロンプトを格納したリスト
    """
    def __init__(self,dino_model,bert_config,device):
        super().__init__()
        for name, param in dino_model.named_parameters():
            param.requires_grad = False
        self.model_image = dino_model
        self.bert = BertModel(bert_config)
        self.fusion_type = bert_config.fusion_type
        self.fusion = Fusion_Layer(bert_config)
        self.textencoder = bert_config.textencoder
        self.bert_config = bert_config
        self.device = device
    
    def create_logits(self,x1,x2,logit_scale):
        x1 = x1 / x1.norm(dim=-1, keepdim=True)
        x2 = x2 / x2.norm(dim=-1, keepdim=True)

        # cosine similarity as logits
        logits_per_x1 =  logit_scale*x1 @ x2.t()
        logits_per_x2 =  logit_scale*x2 @ x1.t()

        # shape = [global_batch_size, global_batch_size]
        return logits_per_x1, logits_per_x2

    def forward(self,img,traj,frame=None):
        if self.bert_config.trajectory == True:
            traj = self.bert(input_ids=traj,attention_mask=None,token_type_ids=None,output_all_encoded_layers=False,attention_show_flg=False,frame=frame)
        else:
            traj = torch.full((traj.size(0),self.bert_config.hidden_size),1.0).to(self.device) #traj使わない場合は1で埋める
        if self.bert_config.appearance == True:
            img_feature = self.model_image(img)
        else:
            img_feature = torch.full((img.size(0),self.bert_config.clip_hidden_size),1.0).to(self.device) #appearance使わない場合は1で埋める
        if self.fusion_type == "Add":
            group_feature = traj + img_feature
        elif self.fusion_type == "Concat":
            group_feature = torch.concat([img_feature,traj],dim=1)
            group_feature = self.fusion(group_feature)
        if self.textencoder == False:
            return group_feature
