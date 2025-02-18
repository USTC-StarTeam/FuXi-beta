"""
Implements FLASH (https://arxiv.org/abs/2202.10447, ICML'22).
"""

from typing import Dict, Optional, Tuple

import torch
from torch import nn

import logging

import torch.nn.functional as F

from generative_recommenders.modeling.ndp_module import NDPModule
from generative_recommenders.modeling.sequential.embedding_modules import (
    EmbeddingModule,
)
from generative_recommenders.modeling.sequential.input_features_preprocessors import (
    InputFeaturesPreprocessorModule,
)
from generative_recommenders.modeling.sequential.output_postprocessors import (
    OutputPostprocessorModule,
)
from generative_recommenders.modeling.sequential.utils import get_current_embeddings
from generative_recommenders.modeling.similarity_module import (
    GeneralizedInteractionModule,
)

class RoPE(nn.Module):
    def __init__(self):
        super(RoPE, self).__init__()

    def forward(self, x, axis):
        shape = list(x.shape)
        if isinstance(axis, int):
            axis = [axis]

        spatial_shape = [shape[i] for i in axis]
        total_len = 1
        for i in spatial_shape:
            total_len *= i

        position = torch.arange(total_len, dtype=torch.float32, device=x.device).reshape(spatial_shape)

        for i in range(axis[-1] + 1, len(shape) - 1):
            position = position.unsqueeze(-1)

        half_size = shape[-1] // 2
        freq_seq = torch.arange(half_size, dtype=torch.float32, device=x.device) / half_size
        inv_freq = 10000 ** (-freq_seq)
        sinusoid = torch.einsum('...,d->...d', position, inv_freq)
        sin = torch.sin(sinusoid)
        cos = torch.cos(sinusoid)

        x1, x2 = torch.chunk(x, 2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

class GatedAttentionUnit(nn.Module):
    def __init__(
        self, 
        embedding_dim: int, 
        attention_dim: int, 
        activation: str = 'silu', 
        norm_type: str = 'ln', 
        expansion_factor: str = 2,
        rope_module: RoPE = None,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.attention_dim = attention_dim
        self.norm_type = norm_type
        self._rope = rope_module
        
        if activation == 'silu' :
            self._activate_fn = F.silu
        else :
            raise NotImplementedError(f'Unsupportable function {activation}')

        hidden_dim = embedding_dim * expansion_factor
        self._hidden_dim = hidden_dim

        self.norm = nn.LayerNorm([embedding_dim]) if norm_type == 'ln' else nn.Identity()
        self.dense_uv = nn.Linear(embedding_dim, hidden_dim * 2 + self.attention_dim, bias=True)
        self.gamma = nn.Parameter(torch.randn(2, attention_dim, dtype=torch.float32) * 0.02)
        self.beta = nn.Parameter(torch.zeros(2, attention_dim, dtype=torch.float32))
        self.dense_x = nn.Linear(hidden_dim, embedding_dim, bias=True)
        
        with torch.no_grad() :
            self.dense_uv.weight.normal_(std=0.02)
            self.dense_x.weight.normal_(std=0.02)

    def forward(
        self, 
        x: torch.Tensor,
        valid_mask: torch.Tensor
    ):
        causal_mask = True
        shortcut = x
        x = self.norm(x)
        
        # Dense layer to produce u, v, base
        uv = self.dense_uv(x)
        u, v, base = torch.split(F.silu(uv), [self._hidden_dim, self._hidden_dim, self.attention_dim], dim=-1)

        # Generate Query (q) and Key (k) from base
        base = torch.einsum('...d,sd->...sd', base, self.gamma) + self.beta
        if self._rope is not None :
            base = self._rope(base, axis=1)
        q, k = torch.unbind(base, dim=-2)

        # Calculate the quadratic attention
        seq_len = x.size(1)
        qk = torch.einsum('bnd,bmd->bnm', q, k)
        kernel = torch.square(F.relu(qk / seq_len))

        # Apply the causal mask for auto-regressive tasks
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device))
        kernel *= causal_mask

        x = u * torch.einsum('bnm,bme->bne', kernel, v)
        x = (self.dense_x(x) + shortcut) * valid_mask

        return x

class CasualMixedChunkAttention (nn.Module) :
    def __init__(
        self, 
        embedding_dim: int,
        attention_dim: int,
        chunk_size: int,
        activation: str = 'silu',
        norm_type: str = 'ln',
        expansion_factor: str = 2,
        rope_module: RoPE = None
    ):
        super().__init__()
        self._embedding_dim = embedding_dim
        self._attention_dim = attention_dim
        self._chunk_size = chunk_size
        if activation == 'silu' :
            self._activate = F.silu
        else :
            raise Exception(f'Unsupportable activation function name {activation}')
        
        hidden_size = embedding_dim * expansion_factor
        self._hidden_size = hidden_size
        
        self._uvz = nn.Linear(embedding_dim, hidden_size * 2 + attention_dim)
        self._gamma = nn.Parameter(torch.empty(4, attention_dim, dtype=torch.float32).normal_(std=0.02))
        self._beta = nn.Parameter(torch.empty(4, attention_dim, dtype=torch.float32).zero_())
        self._W_o = nn.Linear(hidden_size, embedding_dim)
        self._rope = rope_module
        with torch.no_grad():
            self._uvz.weight.normal_(std=0.02)
            self._W_o.weight.normal_(std=0.02)
        
        if norm_type == 'ln' :
            self._norm = nn.LayerNorm([embedding_dim])
        
        self.register_buffer(
            name='_casual_mask', 
            tensor=torch.triu(
                torch.ones(
                    (
                        self._chunk_size,
                        self._chunk_size,
                    ),
                    dtype=torch.bool,
                ),
                diagonal=1,
            ).unsqueeze(0).unsqueeze(0)
        )
        
        
    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        B: int = x.size(0) - 1
        
        shortcut, x = x, self._norm(x)
        
        u, v, z = torch.split(
            self._activate(self._uvz(x)),
            [self._hidden_size, self._hidden_size, self._attention_dim],
            dim=-1
        )
        
        z = torch.einsum('...d,hd->...hd', z, self._gamma) + self._beta
        if self._rope is not None :
            z = self._rope(z, axis=[1, 2])
        quad_q, quad_k, lin_q, lin_k = torch.unbind(z, dim=-2)
        
        # padded_v = torch.ops.fbgemm.jagged_to_padded_dense(v, [x_offsets], [n]).reshape(
        #     B, -1, self._chunk_size, self._embedding_dim
        # )
        v_quad = self._local_quadratic_attn(
            B=B,
            q=quad_q,
            k=quad_k,
            v=v,
            # x_offsets=x_offsets,
            invalid_attn_mask=1.0 - self._casual_mask.to(x.dtype),
        )
        v_lin = self._global_linear_attn(
            B=B,
            q=lin_q,
            k=lin_k,
            v=v,
        )
        attn_output = v_quad + v_lin
        # attn_output = torch.ops.fbgemm.dense_to_jagged(
        #     v_quad + v_lin, [x_offsets],
        # )[0]
        output = self._W_o(u * attn_output) + shortcut
        return output * valid_mask
        
    
    def _local_quadratic_attn(
        self,
        B: int,
        q: torch.Tensor, 
        k: torch.Tensor, 
        v: torch.Tensor, 
        # x_offsets: torch.Tensor,
        invalid_attn_mask: torch.Tensor,
    ) -> torch.Tensor :
        # padded_q = torch.ops.fbgemm.jagged_to_padded_dense(q, [x_offsets], [n]).reshape(
        #     B, -1, self._chunk_size, self._attention_dim
        # )
        # padded_k = torch.ops.fbgemm.jagged_to_padded_dense(k, [x_offsets], [n]).reshape(
        #     B, -1, self._chunk_size, self._attention_dim
        # )
        qk_attn = torch.einsum('bgqd,bgkd->bgqk', q, k)
        qk_attn = F.relu(qk_attn / self._chunk_size) ** 2
        qk_attn = torch.einsum('bgqk,...qk->bgqk', qk_attn, invalid_attn_mask)
        return torch.einsum('bgqk,bgkd->bgqd', qk_attn, v)
    
    def _global_linear_attn(
        self,
        B: int,
        q: torch.Tensor, 
        k: torch.Tensor, 
        v: torch.Tensor, 
        # x_offsets: torch.Tensor,
    ) :
        # padded_q = torch.ops.fbgemm.jagged_to_padded_dense(q, [x_offsets], [n]).reshape(
        #     B, -1, self._chunk_size, self._attention_dim
        # )
        # padded_k = torch.ops.fbgemm.jagged_to_padded_dense(k, [x_offsets], [n]).reshape(
        #     B, -1, self._chunk_size, self._attention_dim
        # )
        kv = torch.einsum('bgcs,bgce->bgse', k, v) / self._chunk_size
        kv = torch.cumsum(kv, axis=1)
        b, g, d, d = kv.shape
        shifted_kv = torch.concat([
                torch.zeros(b, 1, d, d, dtype=kv.dtype, device=kv.device),
                kv[:, :-1]
            ],
            dim=1,
        )
        return torch.einsum('bgcs,bgse->bgce', q, shifted_kv)
        
        
class FLASH(GeneralizedInteractionModule):
    def __init__(
        self,
        max_sequence_len: int,
        max_output_len: int,
        embedding_dim: int,
        num_blocks: int,
        attention_dim: int,
        chunk_size: Optional[int],
        activation_fn: str,
        norm_type: str,
        expansion_factor: str,
        embedding_module: EmbeddingModule,
        similarity_module: NDPModule,
        input_features_preproc_module: InputFeaturesPreprocessorModule,
        output_postproc_module: OutputPostprocessorModule,
        activation_checkpoint: bool = False,
        verbose: bool = False,
    ) -> None:
        super().__init__(ndp_module=similarity_module)

        self._embedding_module: EmbeddingModule = embedding_module
        self._embedding_dim: int = embedding_dim
        self._item_embedding_dim: int = embedding_module.item_embedding_dim
        self._max_sequence_length: int = max_sequence_len + max_output_len
        self._input_features_preproc: InputFeaturesPreprocessorModule = (
            input_features_preproc_module
        )
        logging.info(type(input_features_preproc_module))
        
        self._output_postproc: OutputPostprocessorModule = output_postproc_module
        self._activation_checkpoint: bool = activation_checkpoint
        self._verbose: bool = verbose

        self._num_blocks: int = num_blocks
        self._chunk_size: int = chunk_size
        self._attention_dim: int = attention_dim

        rope = RoPE()

        if self._chunk_size is not None :
            self._layers = torch.nn.ModuleList([
                CasualMixedChunkAttention(
                    embedding_dim=embedding_dim,
                    attention_dim=attention_dim,
                    chunk_size=chunk_size,
                    activation=activation_fn,
                    norm_type=norm_type,
                    expansion_factor=expansion_factor,
                    rope_module=rope,
                ) for _ in range(num_blocks)
            ])
        else :
            self._layers = torch.nn.ModuleList([
                GatedAttentionUnit(
                    embedding_dim=embedding_dim,
                    attention_dim=attention_dim,
                    activation=activation_fn,
                    norm_type=norm_type,
                    expansion_factor=expansion_factor,
                    rope_module=rope,
                ) for _ in range(num_blocks)
            ])

        self.register_buffer(
            "_attn_mask",
            torch.triu(
                torch.ones(
                    (self._max_sequence_length, self._max_sequence_length),
                    dtype=torch.bool,
                ),
                diagonal=1,
            ),
        )
        self.reset_state()

    def reset_state(self) -> None:
        for name, params in self.named_parameters():
            if (
                "_input_features_preproc" in name
                or "_embedding_module" in name
                or "_output_postproc" in name
                or 'FLASH' in name
            ):
                if self._verbose:
                    print(f"Skipping initialization for {name}")
                continue
            try:
                torch.nn.init.xavier_normal_(params.data)
                if self._verbose:
                    print(
                        f"Initialize {name} as xavier normal: {params.data.size()} params"
                    )
            except:
                if self._verbose:
                    print(f"Failed to initialize {name}: {params.data.size()} params")

    def get_item_embeddings(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self._embedding_module.get_item_embeddings(item_ids)

    def debug_str(self) -> str:
        return (
            f"FLASH-d{self._item_embedding_dim}-b{self._num_blocks}-c{self._chunk_size}"
            + "-"
            + self._input_features_preproc.debug_str()
            + "-"
            + self._output_postproc.debug_str()
            + f"-attn{self._attention_dim}"
            + f"{'-ac' if self._activation_checkpoint else ''}"
        )

    def _run_one_layer(
        self,
        i: int,
        user_embeddings: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self._layers[i](user_embeddings, valid_mask)

    def generate_user_embeddings(
        self,
        past_lengths: torch.Tensor,
        past_ids: torch.Tensor,
        past_embeddings: torch.Tensor,
        past_payloads: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Args:
            past_ids: (B, N,) x int

        Returns:
            (B, N, D,) x float
        """
        past_lengths, user_embeddings, valid_mask = self._input_features_preproc(
            past_lengths=past_lengths,
            past_ids=past_ids,
            past_embeddings=past_embeddings,
            past_payloads=past_payloads,
        )

        # valid_mask: (B, N, 1) x float
        
        B, n, d = past_embeddings.shape
        
        if self._chunk_size is not None :
            padded_n: int = (n + self._chunk_size - 1) // self._chunk_size * self._chunk_size 

            if padded_n != n :
                user_embeddings = torch.concat([
                        user_embeddings,
                        torch.zeros(B, padded_n - n, d, dtype=user_embeddings.dtype, device=user_embeddings.device)
                    ],
                    dim=1
                )
                valid_mask = torch.concat([
                        valid_mask,
                        torch.zeros(B, padded_n - n, 1, dtype=valid_mask.dtype, device=valid_mask.device)
                    ],
                    dim=1,
                )

            user_embeddings = user_embeddings.reshape(B, -1, self._chunk_size, d)
            valid_mask = valid_mask.reshape(B, -1, self._chunk_size, 1)

        for i in range(self._num_blocks):
            if self._activation_checkpoint:
                user_embeddings = torch.utils.checkpoint.checkpoint(
                    self._run_one_layer,
                    i,
                    user_embeddings,
                    valid_mask,
                    use_reentrant=False,
                )
            else:
                user_embeddings = self._run_one_layer(i, user_embeddings, valid_mask)

        if self._chunk_size is not None :
            user_embeddings = user_embeddings.reshape(B, -1, d)
            user_embeddings = user_embeddings[:, :n, :]
        return self._output_postproc(user_embeddings)

    def forward(
        self,
        past_lengths: torch.Tensor,
        past_ids: torch.Tensor,
        past_embeddings: torch.Tensor,
        past_payloads: Dict[str, torch.Tensor],
        batch_id: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Args:
            past_ids: [B, N] x int64 where the latest engaged ids come first. In
                particular, [:, 0] should correspond to the last engaged values.
            past_ratings: [B, N] x int64.
            past_timestamps: [B, N] x int64.

        Returns:
            encoded_embeddings of [B, N, D].
        """
        encoded_embeddings = self.generate_user_embeddings(
            past_lengths,
            past_ids,
            past_embeddings,
            past_payloads,
        )
        # logging.info(encoded_embeddings[0, 5])
        return encoded_embeddings

    def encode(
        self,
        past_lengths: torch.Tensor,
        past_ids: torch.Tensor,  # [B, N] x int64
        past_embeddings: torch.Tensor,
        past_payloads: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        encoded_seq_embeddings = self.generate_user_embeddings(
            past_lengths, past_ids, past_embeddings, past_payloads
        )  # [B, N, D]
        return get_current_embeddings(
            lengths=past_lengths, encoded_embeddings=encoded_seq_embeddings
        )

    def predict(
        self,
        past_ids: torch.Tensor,
        past_ratings: torch.Tensor,
        past_timestamps: torch.Tensor,
        next_timestamps: torch.Tensor,
        target_ids: torch.Tensor,
        batch_id: Optional[int] = None,
    ) -> torch.Tensor:
        return self.interaction(
            self.encode(past_ids, past_ratings, past_timestamps, next_timestamps),  # pyre-ignore [6]
            target_ids,
        )  # [B, X]
