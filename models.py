"""Generative models and single/multi-objective reward evaluators."""
import os
from typing import Dict, List, Optional, Sequence, Tuple
import sys
import types
import numpy as np
import torch
import torch.nn as nn
from diffusers import DPMSolverMultistepScheduler, LCMScheduler, StableDiffusionPipeline
from transformers import AutoModel, AutoProcessor, CLIPModel, CLIPProcessor

ALL_REWARDS = ["clip", "aesthetic", "pickscore", "imagereward", "hpsv2"]


def _extract_features(out) -> torch.Tensor:
    """相容新舊版 transformers：若回傳 ModelOutput 則取出 pooler_output。"""
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    return out[0]


class SD15Generator:
    """Stable Diffusion v1.5 generator with DPM-Solver or 4-step LCM-LoRA proxy."""

    MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    LCM_LORA_ID = "latent-consistency/lcm-lora-sdv1-5"
    LATENT_SHAPE = (4, 64, 64)

    def __init__(self, use_lcm: bool = False, device: str = "cuda"):
        self.device = device
        self.use_lcm = use_lcm
        print(f"[Init] Loading SD1.5 ({self.MODEL_ID}), use_lcm={use_lcm} ...", flush=True)

        self.pipe = StableDiffusionPipeline.from_pretrained(
            self.MODEL_ID, torch_dtype=torch.float16, safety_checker=None
        ).to(device)

        if use_lcm:
            self.pipe.load_lora_weights(self.LCM_LORA_ID)
            self.pipe.scheduler = LCMScheduler.from_config(self.pipe.scheduler.config)
            self.steps, self.cfg = 4, 1.0
        else:
            self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                self.pipe.scheduler.config
            )
            self.steps, self.cfg = 20, 7.5
        self.pipe.set_progress_bar_config(disable=True)

    def generate(self, prompt: str, x0: np.ndarray):
        lat = torch.from_numpy(x0).float()[None].to(self.device, torch.float16)
        g = torch.Generator(self.device).manual_seed(0)
        return self.pipe(
            prompt,
            latents=lat,
            num_inference_steps=self.steps,
            guidance_scale=self.cfg,
            height=512,
            width=512,
            generator=g,
        ).images[0]


class CLIPReward:
    """CLIP cosine similarity reward scorer (typical range: ~20-40)."""

    CLIP_ID = "openai/clip-vit-large-patch14"

    def __init__(self, device: str = "cuda"):
        self.device = device
        print(f"[Init] Loading CLIP ({self.CLIP_ID}) ...", flush=True)
        self.model = (
            CLIPModel.from_pretrained(self.CLIP_ID, torch_dtype=torch.float16)
            .to(device)
            .eval()
        )
        self.processor = CLIPProcessor.from_pretrained(self.CLIP_ID)

    @torch.no_grad()
    def score(self, prompt: str, image) -> float:
        inp = self.processor(
            text=[prompt], images=image, return_tensors="pt", padding=True, truncation=True
        ).to(self.device)
        inp["pixel_values"] = inp["pixel_values"].half()
        out = self.model(**inp)
        sim = torch.nn.functional.cosine_similarity(out.image_embeds, out.text_embeds)
        return float(100.0 * sim.item())


class _AestheticMLP(nn.Module):
    """LAION Improved Aesthetic Predictor v2 MLP head on CLIP ViT-L/14 embeddings."""

    def __init__(self, input_size: int = 768):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class AestheticReward:
    """LAION Aesthetic Predictor v2 (prompt-independent visual quality, typical range: ~4-8)."""

    WEIGHT_URL = (
        "https://github.com/christophschuhmann/improved-aesthetic-predictor/"
        "raw/main/sac+logos+ava1-l14-linearMSE.pth"
    )

    def __init__(
        self,
        device: str = "cuda",
        clip_reward: Optional[CLIPReward] = None,
        weight_path: Optional[str] = None,
    ):
        self.device = device
        if clip_reward is not None:
            print("[Init] Loading Aesthetic MLP (sharing CLIP ViT-L/14 backbone) ...", flush=True)
            self.clip_model = clip_reward.model
            self.processor = clip_reward.processor
        else:
            print(f"[Init] Loading Aesthetic Predictor with {CLIPReward.CLIP_ID} ...", flush=True)
            self.clip_model = (
                CLIPModel.from_pretrained(CLIPReward.CLIP_ID, torch_dtype=torch.float16)
                .to(device)
                .eval()
            )
            self.processor = CLIPProcessor.from_pretrained(CLIPReward.CLIP_ID)

        if weight_path is None:
            cache_root = os.environ.get("HF_HOME", os.path.expanduser("~/.cache"))
            cache_dir = os.path.join(cache_root, "laion_aesthetic")
            os.makedirs(cache_dir, exist_ok=True)
            weight_path = os.path.join(cache_dir, "sac+logos+ava1-l14-linearMSE.pth")
            if not os.path.exists(weight_path):
                print(f"[Init] Downloading LAION Aesthetic weights to {weight_path} ...", flush=True)
                torch.hub.download_url_to_file(self.WEIGHT_URL, weight_path)

        self.mlp = _AestheticMLP(768)
        state = torch.load(weight_path, map_location="cpu", weights_only=True)
        self.mlp.load_state_dict(state)
        self.mlp = self.mlp.to(device).eval()

    @torch.no_grad()
    def score(self, prompt: str, image) -> float:
        inp = self.processor(images=image, return_tensors="pt").to(self.device)
        inp["pixel_values"] = inp["pixel_values"].half()
        img_emb = _extract_features(self.clip_model.get_image_features(**inp)).float()
        img_emb = img_emb / img_emb.norm(p=2, dim=-1, keepdim=True)
        return float(self.mlp(img_emb).item())


class PickScoreReward:
    """PickScore v1 human preference scorer (typical range: ~18-25)."""

    PROCESSOR_ID = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
    MODEL_ID = "yuvalkirstain/PickScore_v1"

    def __init__(self, device: str = "cuda"):
        self.device = device
        print(f"[Init] Loading PickScore ({self.MODEL_ID}) ...", flush=True)
        self.processor = AutoProcessor.from_pretrained(self.PROCESSOR_ID)
        self.model = (
            AutoModel.from_pretrained(self.MODEL_ID, torch_dtype=torch.float16)
            .to(device)
            .eval()
        )

    @torch.no_grad()
    def score(self, prompt: str, image) -> float:
        img_inp = self.processor(
            images=image, padding=True, truncation=True, max_length=77, return_tensors="pt"
        ).to(self.device)
        img_inp["pixel_values"] = img_inp["pixel_values"].half()

        txt_inp = self.processor(
            text=[prompt], padding=True, truncation=True, max_length=77, return_tensors="pt"
        ).to(self.device)

        img_emb = _extract_features(self.model.get_image_features(**img_inp)).float()
        img_emb = img_emb / img_emb.norm(p=2, dim=-1, keepdim=True)

        txt_emb = _extract_features(self.model.get_text_features(**txt_inp)).float()
        txt_emb = txt_emb / txt_emb.norm(p=2, dim=-1, keepdim=True)

        logit_scale = self.model.logit_scale.exp().float()
        val = (logit_scale * (txt_emb @ img_emb.T))[0, 0]
        return float(val.item())


class HPSv2Reward:
    """Human Preference Score v2 / v2.1 scorer (scaled x100 to match SES paper, typical range: ~24-33).

    Uses `open_clip_torch` + official `xswu/HPSv2` weights when available,
    otherwise falls back cleanly to pure-`transformers` (`adams-story/HPSv2-hf`, v2.0).
    """

    REPO_ID = "xswu/HPSv2"
    HF_FALLBACK_ID = "adams-story/HPSv2-hf"
    PROCESSOR_ID = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"

    def __init__(self, device: str = "cuda", version: str = "v2.1"):
        self.device = device
        self._is_cuda = str(device).startswith("cuda")
        self.version = version

        try:
            import open_clip
            from huggingface_hub import hf_hub_download

            ckpt_file = (
                "HPS_v2.1_compressed.pt" if version == "v2.1" else "HPS_v2_compressed.pt"
            )
            print(f"[Init] Loading HPS{version} via open_clip ({self.REPO_ID}/{ckpt_file}) ...", flush=True)

            ckpt_path = hf_hub_download(repo_id=self.REPO_ID, filename=ckpt_file)
            model, _, preprocess = open_clip.create_model_and_transforms(
                "ViT-H-14", pretrained=None, device="cpu"
            )
            try:
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            except Exception:
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
            model.load_state_dict(state, strict=False)

            if self._is_cuda:
                model = model.half()
            self.model = model.to(device).eval()
            self.preprocess = preprocess
            self.tokenizer = open_clip.get_tokenizer("ViT-H-14")
            self._backend = "open_clip"

        except ImportError:
            print(
                f"[Init] `open_clip_torch` not found; loading HPSv2 via transformers "
                f"({self.HF_FALLBACK_ID}, v2.0). Install `open_clip_torch` for official v2.1.",
                flush=True,
            )
            self.processor = AutoProcessor.from_pretrained(self.PROCESSOR_ID)
            dtype = torch.float16 if self._is_cuda else torch.float32
            self.model = (
                CLIPModel.from_pretrained(self.HF_FALLBACK_ID, torch_dtype=dtype)
                .to(device)
                .eval()
            )
            self._backend = "transformers"

    @torch.no_grad()
    def score(self, prompt: str, image) -> float:
        if self._backend == "open_clip":
            img_t = self.preprocess(image).unsqueeze(0).to(self.device)
            if self._is_cuda:
                img_t = img_t.half()
            txt_t = self.tokenizer([prompt]).to(self.device)

            img_emb = self.model.encode_image(img_t).float()
            img_emb = img_emb / img_emb.norm(p=2, dim=-1, keepdim=True)
            txt_emb = self.model.encode_text(txt_t).float()
            txt_emb = txt_emb / txt_emb.norm(p=2, dim=-1, keepdim=True)
            sim = (img_emb @ txt_emb.T)[0, 0]
            return float(100.0 * sim.item())

        img_inp = self.processor(
            images=image, padding=True, truncation=True, max_length=77, return_tensors="pt"
        ).to(self.device)
        if self._is_cuda:
            img_inp["pixel_values"] = img_inp["pixel_values"].half()
        txt_inp = self.processor(
            text=[prompt], padding=True, truncation=True, max_length=77, return_tensors="pt"
        ).to(self.device)

        img_emb = _extract_features(self.model.get_image_features(**img_inp)).float()
        img_emb = img_emb / img_emb.norm(p=2, dim=-1, keepdim=True)
        txt_emb = _extract_features(self.model.get_text_features(**txt_inp)).float()
        txt_emb = txt_emb / txt_emb.norm(p=2, dim=-1, keepdim=True)
        sim = (img_emb @ txt_emb.T)[0, 0]
        return float(100.0 * sim.item())
def _patch_transformers_for_imagereward() -> None:
    """Compatibility shim for ImageReward's legacy BLIP under transformers >= 5.0."""
    import sys
    import types
    import transformers.modeling_utils as _mu
    from transformers.modeling_utils import PreTrainedModel as _PTM
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase as _PTB

    try:
        import transformers.pytorch_utils as _pu
    except ImportError:
        _pu = None

    # 1. Skip unused training module (avoids pulling in `datasets` / `accelerate`)
    if "ImageReward.ReFL" not in sys.modules:
        dummy_refl = types.ModuleType("ImageReward.ReFL")
        dummy_refl.__all__ = []
        sys.modules["ImageReward.ReFL"] = dummy_refl

    # 2. Restore removed modeling_utils helpers
    if not hasattr(_mu, "apply_chunking_to_forward"):
        fn = getattr(_pu, "apply_chunking_to_forward", None) if _pu else None
        if fn is None:
            def fn(forward_fn, chunk_size, chunk_dim, *input_tensors):
                if chunk_size > 0:
                    num_chunks = input_tensors[0].shape[chunk_dim] // chunk_size
                    chunks = tuple(t.chunk(num_chunks, dim=chunk_dim) for t in input_tensors)
                    return torch.cat(tuple(forward_fn(*t) for t in zip(*chunks)), dim=chunk_dim)
                return forward_fn(*input_tensors)
        _mu.apply_chunking_to_forward = fn

    if not hasattr(_mu, "find_pruneable_heads_and_indices"):
        fn = getattr(_pu, "find_pruneable_heads_and_indices", None) if _pu else None
        if fn is None:
            def fn(heads, n_heads, head_size, already_pruned_heads):
                mask = torch.ones(n_heads, head_size)
                heads = set(heads) - already_pruned_heads
                for head in heads:
                    head = head - sum(1 if h < head else 0 for h in already_pruned_heads)
                    mask[head] = 0
                mask = mask.view(-1).contiguous().eq(1)
                index = torch.arange(len(mask))[mask].long()
                return heads, index
        _mu.find_pruneable_heads_and_indices = fn

    if not hasattr(_mu, "prune_linear_layer"):
        fn = getattr(_pu, "prune_linear_layer", None) if _pu else None
        if fn is None:
            def fn(layer, index, dim=0):
                index = index.to(layer.weight.device)
                W = layer.weight.index_select(dim, index).clone().detach()
                new_size = list(layer.weight.size())
                new_size[dim] = len(index)
                new_layer = nn.Linear(
                    new_size[1], new_size[0], bias=layer.bias is not None
                ).to(layer.weight.device)
                new_layer.weight.requires_grad = False
                new_layer.weight.copy_(W.contiguous())
                new_layer.weight.requires_grad = True
                if layer.bias is not None:
                    b = layer.bias.clone().detach() if dim == 1 else layer.bias[index].clone().detach()
                    new_layer.bias.requires_grad = False
                    new_layer.bias.copy_(b.contiguous())
                    new_layer.bias.requires_grad = True
                return new_layer
        _mu.prune_linear_layer = fn

    # 3. Restore removed tokenizer properties (additional_special_tokens* -> extra_special_tokens*)
    def _extract_extra_tokens(tok):
        raw = getattr(tok, "extra_special_tokens", None)
        if raw is None:
            raw = getattr(tok, "_extra_special_tokens", None)
        if isinstance(raw, dict):
            return list(raw.values())
        return list(raw) if raw else []

    if not hasattr(_PTB, "additional_special_tokens"):
        _PTB.additional_special_tokens = property(_extract_extra_tokens)

    if not hasattr(_PTB, "additional_special_tokens_ids"):
        def _get_add_special_ids(self):
            if hasattr(self, "extra_special_tokens_ids"):
                ids = list(self.extra_special_tokens_ids)
                if ids:
                    return ids
            toks = _extract_extra_tokens(self)
            return self.convert_tokens_to_ids(toks) if toks else []
        _PTB.additional_special_tokens_ids = property(_get_add_special_ids)

    # 4. Restore removed PreTrainedModel methods used by BLIP/med.py
    if not hasattr(_PTM, "get_head_mask"):
        def _get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
            if head_mask is None:
                return [None] * num_hidden_layers
            if head_mask.dim() == 1:
                head_mask = head_mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
                head_mask = head_mask.expand(num_hidden_layers, -1, -1, -1, -1)
            elif head_mask.dim() == 2:
                head_mask = head_mask.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
            head_mask = head_mask.to(dtype=self.dtype)
            if is_attention_chunked:
                head_mask = head_mask.unsqueeze(-1)
            return head_mask
        _PTM.get_head_mask = _get_head_mask

    if not hasattr(_PTM, "invert_attention_mask"):
        def _invert_attention_mask(self, encoder_attention_mask: torch.Tensor) -> torch.Tensor:
            if encoder_attention_mask.dim() == 3:
                ext = encoder_attention_mask[:, None, :, :]
            elif encoder_attention_mask.dim() == 2:
                ext = encoder_attention_mask[:, None, None, :]
            else:
                raise ValueError(f"Unexpected encoder_attention_mask shape: {encoder_attention_mask.shape}")
            ext = ext.to(dtype=self.dtype)
            return (1.0 - ext) * torch.finfo(self.dtype).min
        _PTM.invert_attention_mask = _invert_attention_mask

    if not hasattr(_PTM, "all_tied_weights_keys"):
        _PTM.all_tied_weights_keys = {}
class ImageRewardScorer:
    """ImageReward v1.0 human preference scorer (typical range: ~ -2 to +2)."""

    def __init__(self, device: str = "cuda"):
        _patch_transformers_for_imagereward()
        try:
            import ImageReward as RM
        except ImportError as e:
            raise ImportError(f"Failed to import ImageReward ({e}).") from e

        self.device = device
        print("[Init] Loading ImageReward-v1.0 ...", flush=True)
        self.model = RM.load("ImageReward-v1.0", device=device)

    @torch.no_grad()
    def score(self, prompt: str, image) -> float:
        return float(self.model.score(prompt, image))
    
def build_reward(
    name: str,
    device: str = "cuda",
    shared_clip: Optional[CLIPReward] = None,
):
    """Factory for single reward models."""
    key = name.lower()
    if key == "clip":
        return shared_clip if shared_clip is not None else CLIPReward(device=device)
    if key == "aesthetic":
        return AestheticReward(device=device, clip_reward=shared_clip)
    if key == "pickscore":
        return PickScoreReward(device=device)
    if key == "imagereward":
        return ImageRewardScorer(device=device)
    if key == "hpsv2":
        return HPSv2Reward(device=device, version="v2.1")
    if key == "hpsv2.0":
        return HPSv2Reward(device=device, version="v2.0")
    raise ValueError(f"Unknown reward '{name}'. Choose from: {', '.join(ALL_REWARDS)}")


class MultiReward:
    """Evaluates a single generated image across multiple reward models."""

    def __init__(self, reward_names: Sequence[str], device: str = "cuda"):
        self.names: List[str] = [n.lower() for n in reward_names]
        self.models: Dict[str, object] = {}

        # 若同時包含 clip 與 aesthetic，先載入 clip 讓 aesthetic 共用骨幹
        shared_clip = None
        if "clip" in self.names:
            shared_clip = CLIPReward(device=device)
            self.models["clip"] = shared_clip

        for name in self.names:
            if name not in self.models:
                self.models[name] = build_reward(name, device=device, shared_clip=shared_clip)

    def score_dict(self, prompt: str, image) -> Dict[str, float]:
        return {name: self.models[name].score(prompt, image) for name in self.names}

    def score_vector(self, prompt: str, image) -> np.ndarray:
        return np.array([self.models[name].score(prompt, image) for name in self.names], dtype=np.float64)


class TaskEvaluator:
    """Combines a generator and single/multi reward model(s) into black-box objectives."""

    def __init__(self, generator, reward_model):
        self.generator = generator
        self.reward_model = reward_model

    @property
    def latent_shape(self):
        return self.generator.LATENT_SHAPE

    def generate(self, prompt: str, x0: np.ndarray):
        return self.generator.generate(prompt, x0)

    def score(self, prompt: str, image):
        if isinstance(self.reward_model, MultiReward):
            return self.reward_model.score_vector(prompt, image)
        return self.reward_model.score(prompt, image)

    def make_objective(self, prompt: str):
        """Returns f(x0) -> float (single-objective) or np.ndarray (multi-objective)."""
        def objective(x0: np.ndarray):
            img = self.generator.generate(prompt, x0)
            return self.score(prompt, img)
        return objective

    def make_multi_objective_with_image(self, prompt: str):
        """Returns f(x0) -> (scores_vector, PIL.Image) so MOEA can save images without regenerating."""
        def objective(x0: np.ndarray) -> Tuple[np.ndarray, object]:
            img = self.generator.generate(prompt, x0)
            scores = self.reward_model.score_vector(prompt, img)
            return scores, img
        return objective