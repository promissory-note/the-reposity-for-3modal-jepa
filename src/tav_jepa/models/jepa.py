from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .audio_encoder import AudioEncoder
from .base import EncoderOutput, masked_zero
from .dynamics import TimeMemory
from .hades import HorizonReader, SemanticHead, WindowQueue
from .observations import ObservationHeads, descriptors
from .ema import TargetEncoderBank
from .fusion import MODALITY_ORDER, SharedFusionTransformer
from .jepa_types import (
    JepaContext,
    JepaOutput,
    JepaPredictions,
    JepaTargets,
)
from .predictor import PrivatePredictor, SharedPredictor
from .shared_private import ModalityProjection, ProjectedLatents
from .text_encoder import TextEncoder
from .transformer_utils import (
    continuous_time_encoding,
    future_slot_positions,
    pool_tokens_to_sub_bins,
)
from .video_encoder import VideoEncoder

CONTEXT_KEYS = {
    "text": {
        "input_ids",
        "attention_mask",
        "type_ids",
        "language_ids",
        "time_values",
        "positions",
    },
    "audio": {"mel", "attention_mask", "frame_times", "positions", "frame_positions"},
    "video": {"frames", "attention_mask", "frame_times", "positions"},
}


class JepaCore(nn.Module):
    """Shared/private latent, fusion, JEPA predictor and EMA target core.

    Time-coordinate convention
    --------------------------
    Context token positions are normalized to [0, 1] over the half-open
    context window [t-4.0, t). Future slots are the four equal 250 ms bins of
    [t, t+1.0), represented by their bin centers 0.125, 0.375, 0.625, 0.875.

    A data adapter may pass explicit ``positions`` tensors per modality. If
    omitted, the encoder's own token positions are used. In production these
    should be derived from original timestamps relative to the window; tests
    may supply canonical positions directly.
    """

    def __init__(
        self,
        config: Mapping[str, Any],
        encoders: Mapping[str, nn.Module] | None = None,
    ) -> None:
        super().__init__()
        self.config = dict(config)
        model = config["model"]
        self.ar_rollout = bool(model.get("ar_rollout", False))
        self.context_motion_condition = bool(
            model.get("context_motion_condition", False)
        )
        self.context_motion_projection = (
            nn.Linear(4, int(model["d_model"]))
            if self.context_motion_condition
            else None
        )
        self.context_action_condition = bool(
            model.get("context_action_condition", False)
        )
        self.context_action_mode = str(model.get("context_action_mode", "token"))
        self.context_action_dropout = float(model.get("context_action_dropout", 0.0))
        if not 0.0 <= self.context_action_dropout < 1.0:
            raise ValueError("context_action_dropout must be in [0, 1)")
        if self.context_action_mode not in {"token", "film", "both"}:
            raise ValueError("context_action_mode must be token, film or both")
        if self.context_action_condition:
            verb_vocab = int(model.get("action_verb_vocab", 128))
            noun_vocab = int(model.get("action_noun_vocab", 512))
            self.action_verb_embedding = nn.Embedding(verb_vocab, int(model["d_model"]))
            self.action_noun_embedding = nn.Embedding(noun_vocab, int(model["d_model"]))
            self.action_norm = nn.LayerNorm(int(model["d_model"]))
            self.action_projection = nn.Linear(
                int(model["d_model"]), int(model["d_model"])
            )
            self.action_film = (
                nn.Linear(int(model["d_model"]), 2 * int(model["d_model"]))
                if self.context_action_mode in {"film", "both"}
                else None
            )
            if self.action_film is not None:
                nn.init.zeros_(self.action_film.weight)
                nn.init.zeros_(self.action_film.bias)
        else:
            self.action_verb_embedding = None
            self.action_noun_embedding = None
            self.action_norm = None
            self.action_projection = None
            self.action_film = None
        self.ar_future_embedding = (
            nn.Parameter(torch.randn(1, 1, int(model["d_model"])) * 0.02)
            if self.ar_rollout
            else None
        )
        self.d_model = int(model["d_model"])
        self.d_shared = int(model["d_shared"])
        self.d_private = int(model["d_private"])
        self.num_future_queries = int(model["future_queries"])
        self.alignment_bins = int(model["alignment_bins"])
        self.future_spatial_tokens = int(model.get("future_spatial_tokens", 1))
        if self.future_spatial_tokens <= 0:
            raise ValueError("future_spatial_tokens must be positive")
        if self.num_future_queries != self.alignment_bins * self.future_spatial_tokens:
            raise ValueError(
                "future_queries must equal alignment_bins * future_spatial_tokens"
            )
        if encoders is None:
            encoder_mapping: dict[str, nn.Module] = {
                "text": TextEncoder.from_config(config),
                "audio": AudioEncoder.from_config(config),
                "video": VideoEncoder.from_config(config),
            }
        else:
            if set(encoders) != set(MODALITY_ORDER):
                raise ValueError("encoders must provide text, audio and video")
            encoder_mapping = dict(encoders)
        self.encoders = nn.ModuleDict(encoder_mapping)
        self.projections = nn.ModuleDict(
            {name: ModalityProjection.from_config(config) for name in MODALITY_ORDER}
        )
        self.fusion = SharedFusionTransformer.from_config(config)
        if "v16" in config:
            from .v16 import install
            install(self.fusion)
        self.unified_fusion_weights = {
            str(name): float(value)
            for name, value in model.get(
                "unified_fusion_weights",
                {"text": 1.0, "audio": 1.0, "video": 1.0},
            ).items()
        }
        self.predictor_dim_feedforward = int(
            model.get("predictor_dim_feedforward", model["dim_feedforward"])
        )
        self.zero_init_predictor_output = bool(
            model.get("zero_init_predictor_output", False)
        )
        zero_gain = bool(model.get("zero_init_shared_gain", False))
        if zero_gain and not (
            model.get("residual_target") and model.get("shared_predictor_mode") == "unified"
        ):
            raise ValueError("zero shared gain requires a unified residual predictor")
        self.shared_predictor = SharedPredictor(
            d_model=self.d_model,
            num_layers=int(model["predictor_layers"]),
            num_heads=int(model["attention_heads"]),
            dim_feedforward=self.predictor_dim_feedforward,
            dropout=float(model["dropout"]),
            num_future_queries=self.num_future_queries,
            time_encoding_bands=int(model["time_encoding_bands"]),
            mode=str(model.get("shared_predictor_mode", "joint")),
            recurrent_loops=int(model.get("shared_predictor_loops", 1)),
            zero_init_output=self.zero_init_predictor_output and not zero_gain,
        )
        if zero_gain:
            # Keep the residual identically zero but normalize a nonconstant projection.
            nn.init.zeros_(self.shared_predictor.output_norm.weight)
            nn.init.zeros_(self.shared_predictor.output_norm.bias)
        self.target_fusion_mode = str(model.get("target_fusion_mode", "fixed"))
        if self.target_fusion_mode not in {"fixed", "adaptive"}:
            raise ValueError("target_fusion_mode must be 'fixed' or 'adaptive'")
        self.target_fusion_temperature = float(
            model.get("target_fusion_temperature", 1.0)
        )
        if self.target_fusion_temperature <= 0:
            raise ValueError("target_fusion_temperature must be positive")
        self.target_fusion_prior = bool(model.get("target_fusion_prior", False))
        self.residual_target = bool(model.get("residual_target", False))
        if self.residual_target and self.shared_predictor.mode != "unified":
            raise ValueError("residual_target requires unified predictor mode")
        self.private_predictors = nn.ModuleDict(
            {
                name: PrivatePredictor(
                    d_model=self.d_model,
                    d_private=self.d_private,
                    num_layers=int(model["predictor_layers"]),
                    num_heads=int(model["attention_heads"]),
                    dim_feedforward=self.predictor_dim_feedforward,
                    dropout=float(model["dropout"]),
                    num_future_queries=self.num_future_queries,
                    time_encoding_bands=int(model["time_encoding_bands"]),
                    modality_index=index,
                    # Private predictions lack the shared branch's residual anchor.
                    zero_init_output=bool(model.get(
                        "zero_init_private_output", self.zero_init_predictor_output
                    )),
                )
                for index, name in enumerate(MODALITY_ORDER)
            }
        )
        self.target_encoder = TargetEncoderBank(self.encoders, self.projections)
        target_video_pe = str(model.get("video_target_position_encoding", "same"))
        if target_video_pe != "same":
            if not hasattr(self.target_encoder.encoders["video"], "position_encoding"):
                raise ValueError("target video encoder has no position_encoding")
            if target_video_pe not in {"index", "continuous", "none"}:
                raise ValueError(
                    "video_target_position_encoding must be same/index/continuous/none"
                )
            self.target_encoder.encoders["video"].position_encoding = target_video_pe
        self.register_buffer(
            "future_positions",
            future_slot_positions(self.alignment_bins).repeat_interleave(
                self.future_spatial_tokens
            ),
            persistent=True,
        )
        from ..losses.jepa_loss import JepaLoss

        self.criterion = JepaLoss.from_config(config)
        self.sync_target()
        mode = model.get("time_memory", "off")
        self.observation_weight = float(config["loss"].get("observation", 0.0))
        self.cross_weight = float(config["loss"].get("cross", 0.0))
        self.observations = None
        if self.observation_weight or self.cross_weight:
            if (
                self.shared_predictor.mode != "unified"
                or self.num_future_queries != 4
                or self.ar_rollout
            ):
                raise ValueError(
                    "observable targets require four unified parallel queries"
                )
            self.observations = ObservationHeads(
                self.d_model, config.get("observation_centers")
            )
        # Construct optional parameters last, without perturbing sampler/dropout RNG.
        with torch.random.fork_rng(devices=[]):
            self.memory = None if mode == "off" else TimeMemory(self.d_model, mode)
        if self.memory is not None:
            self.memory_gain = nn.Parameter(torch.zeros(1, 1, self.d_model))

        v3 = config.get("hades", {})
        self.reader = self.semantic = self.window_queue = None
        self.tensor_reader = None
        self.window_weight = float(v3.get("window_weight", 0))
        self.text_without_video = float(v3.get("text_without_video", 0))
        if not 0 <= self.text_without_video <= 1:
            raise ValueError("text_without_video must be a fraction")
        self.activation_checkpoint = config.get("runtime", {}).get(
            "gradient_checkpointing", False
        )
        self.predictor_checkpoint = bool(
            config.get("runtime", {}).get("checkpoint_predictors", False)
        )
        if v3:
            if (
                self.shared_predictor.mode != "unified"
                or self.ar_rollout
                or self.num_future_queries != 4
            ):
                raise ValueError("HADES requires four parallel unified queries")
            with torch.random.fork_rng(devices=[]):
                if v3.get("routing", "off") != "off" or (
                    self.memory is not None and v3.get("read_history")
                ):
                    self.reader = HorizonReader(
                        self.d_model, v3, self.memory is not None
                    )
            with torch.random.fork_rng(devices=[]):
                if v3.get("teacher_dim"):
                    self.semantic = SemanticHead(self.d_model, self.d_private, v3)
            if "tensor_reader" in v3:
                from .tensor_geometry import TensorReader

                with torch.random.fork_rng(devices=[]):
                    self.tensor_reader = TensorReader(
                        self.d_model, self.d_shared, **v3["tensor_reader"]
                    )
            if self.window_weight:
                self.window_queue = WindowQueue(self.d_model, v3.get("queue_size", 128))

        if "v19" in config:
            from .v19 import LatentBridge
            self.v19 = LatentBridge(self.d_model, self.d_private)

    def observe(self, context, predictions, mode=None):
        """Share exactly the same readout in training, evaluation and live forecasts."""
        if not hasattr(self, "v19"):
            return self.observations(predictions.unified)
        from .recovery import pooled
        x, valid = pooled(context.latents)
        return self.v19.decode(self.observations, x, valid, predictions.unified, context.observed_history, mode)

    def _read(self, pred, latents):
        if self.tensor_reader is not None:
            pred = self.tensor_reader(pred, latents, self.config.get("v16", {}).get("active_rank"))
        if "v16" in self.config:
            from .v16 import residual
            pred = residual(pred, latents, self.fusion.control, self.config["v16"])
        if self.reader is None:
            return pred
        return self.reader(
            pred, latents, self.memory, getattr(self, "memory_gain", None)
        )

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "JepaCore":
        return cls(config)

    def train(self, mode: bool = True) -> "JepaCore":
        super().train(mode)
        self.target_encoder.eval()
        if getattr(self, "frozen_base", False):
            for module in (
                self.encoders,
                self.projections,
                self.fusion,
                self.shared_predictor,
                self.private_predictors,
            ):
                module.eval()
        return self

    def _call_encoder(
        self,
        modality: str,
        bundle: Mapping[str, Any],
        encoder: nn.Module,
    ) -> EncoderOutput:
        unknown = set(bundle) - CONTEXT_KEYS[modality]
        if unknown:
            raise ValueError(f"unknown {modality} input keys: {sorted(unknown)}")
        if modality == "video" and self.config["model"].get("video_bin_centers", False):
            # Stage26 selects one frame per quarter-second bin. Retain missing slots
            # and membership, but do not encode the source camera's sub-bin phase.
            pos = bundle.get("positions")
            if pos is not None:
                if not torch.isfinite(pos).all() or (pos < 0).any() or (pos > 1).any():
                    raise ValueError("invalid video positions")
                n = bundle["frames"].size(1)
                snapped = ((pos.float() * n).floor().clamp_max(n - 1) + 0.5) / n
                bundle = {**bundle, "positions": snapped}
        if modality == "text":
            if "input_ids" not in bundle:
                raise ValueError("text input requires input_ids")
            output = encoder(
                input_ids=bundle["input_ids"],
                attention_mask=bundle.get("attention_mask"),
                type_ids=bundle.get("type_ids"),
                language_ids=bundle.get("language_ids"),
                time_values=bundle.get("time_values"),
            )
        elif modality == "audio":
            if "mel" not in bundle:
                raise ValueError("audio input requires mel")
            output = encoder(
                mel=bundle["mel"],
                attention_mask=bundle.get("attention_mask"),
                frame_times=bundle.get("frame_times"),
            )
        else:
            if "frames" not in bundle:
                raise ValueError("video input requires frames")
            output = encoder(
                frames=bundle["frames"],
                attention_mask=bundle.get("attention_mask"),
                frame_times=bundle.get("frame_times"),
                positions=bundle.get("positions"),
            )
        positions = bundle.get("positions")
        if positions is not None:
            if positions.shape != output.token_mask.shape:
                if (
                    modality == "video"
                    and positions.ndim == 2
                    and positions.shape[0] == output.token_mask.shape[0]
                    and output.token_mask.shape[1] % positions.shape[1] == 0
                ):
                    factor = output.token_mask.shape[1] // positions.shape[1]
                    positions = (
                        positions.unsqueeze(-1)
                        .expand(-1, -1, factor)
                        .reshape(output.token_mask.shape)
                    )
                else:
                    raise ValueError(
                        f"{modality} positions must match token mask shape"
                    )
            if not bool(torch.isfinite(positions).all()):
                raise ValueError(f"{modality} positions must be finite")
            if bool((positions < 0).any()) or bool((positions > 1).any()):
                raise ValueError(f"{modality} positions must be in [0, 1]")
            output = EncoderOutput(
                hidden_states=output.hidden_states,
                token_mask=output.token_mask,
                token_positions=positions.to(
                    device=output.hidden_states.device,
                    dtype=output.hidden_states.dtype,
                )
                * output.token_mask.to(output.hidden_states.dtype),
                modality=output.modality,
            )
        return output

    def _encode_side(
        self,
        bundles: Mapping[str, Mapping[str, Any] | None],
        use_target: bool,
    ) -> dict[str, ProjectedLatents]:
        unknown = set(bundles) - set(MODALITY_ORDER)
        if unknown:
            raise ValueError(f"unknown modalities: {sorted(unknown)}")
        latents: dict[str, ProjectedLatents] = {}
        for modality in MODALITY_ORDER:
            bundle = bundles.get(modality)
            if bundle is None:
                continue
            if use_target:
                encoder = self.target_encoder.encoders[modality]
                projection = self.target_encoder.projections[modality]
            else:
                encoder = self.encoders[modality]
                projection = self.projections[modality]
            with torch.set_grad_enabled(torch.is_grad_enabled() and not use_target):
                if self.activation_checkpoint and self.training and not use_target:
                    from torch.utils.checkpoint import checkpoint

                    output = checkpoint(
                        self._call_encoder,
                        modality,
                        bundle,
                        encoder,
                        use_reentrant=False,
                    )
                else:
                    output = self._call_encoder(modality, bundle, encoder)
                latents[modality] = projection(output)
        if not latents:
            raise ValueError("at least one modality must be provided")
        batch_size = next(iter(latents.values())).shared.shape[0]
        for latent in latents.values():
            if latent.shared.shape[0] != batch_size:
                raise ValueError("all modalities must share the same batch size")
        return latents

    def _context_motion_features(
        self,
        frames: Tensor,
        attention_mask: Tensor | None,
    ) -> Tensor:
        if frames.ndim != 5:
            raise ValueError("context frames must be [B, T, C, H, W]")
        batch, time_steps = frames.shape[:2]
        if attention_mask is None:
            attention_mask = torch.ones(
                (batch, time_steps), dtype=torch.bool, device=frames.device
            )
        if time_steps < 2:
            return torch.zeros((batch, 4), dtype=frames.dtype, device=frames.device)
        diff = (frames[:, 1:] - frames[:, :-1]).abs().mean(dim=(2, 3, 4))
        diff_mask = attention_mask[:, 1:] & attention_mask[:, :-1]
        counts = diff_mask.to(frames.dtype).sum(dim=1).clamp_min(1.0)
        mean_diff = (diff * diff_mask).sum(dim=1) / counts
        variance = ((diff - mean_diff.unsqueeze(1)).pow(2) * diff_mask).sum(
            dim=1
        ) / counts
        std_diff = variance.clamp_min(0.0).sqrt()
        frame_counts = attention_mask.to(frames.dtype).sum(dim=1).clamp_min(1.0)
        brightness = (frames.mean(dim=(2, 3, 4)) * attention_mask).sum(
            dim=1
        ) / frame_counts
        spatial_std = (frames.std(dim=(2, 3, 4)) * attention_mask).sum(
            dim=1
        ) / frame_counts
        features = torch.stack([mean_diff, std_diff, brightness, spatial_std], dim=-1)
        return torch.nan_to_num(features)

    def _memory(self, latents):
        fusion = self.fusion(latents)
        if self.memory is None or (self.reader is not None and self.reader.read_memory):
            return fusion.joint, fusion.joint_mask
        history, valid = self.memory(latents)
        index = torch.arange(history.size(1), device=history.device)
        last = (valid.long() * index).amax(1)
        summary = history[torch.arange(len(history), device=history.device), last]
        # Start exactly at the memory-free function. Never dilute fusion with padding.
        return fusion.joint + self.memory_gain.tanh().to(summary) * summary[
            :, None
        ], fusion.joint_mask

    def _observable_loss(self, context, predictions, future):
        # Leave out an entire stream BEFORE any cross-modal fusion. Reuse only unimodal features.
        y, mask = descriptors(future)
        outputs = self.observe(context, predictions)
        errors = self.observations.errors(outputs, y, mask, context.joint_mask.any(1))
        zero = predictions.unified.sum() * 0.0
        full, cross = [], []
        result = {}
        for name, err in errors.items():
            valid = mask[name] & context.joint_mask.any(1, keepdim=True)
            if valid.any():
                full.append(err[valid].mean())
                result["obs_" + name] = full[-1]
            if (
                name == "text"
                and self.text_without_video
                and valid.any()
                and "video" in context.latents
            ):
                # Auxiliary counterfactual supervision, no effect on observation
                # targets or private paths. Reuse the pre-fusion unimodal states.
                reduced = {k: v for k, v in context.latents.items() if k != "video"}
                if reduced:
                    joint, seen = self._memory(reduced)
                    pairs = valid & seen.any(1, keepdim=True)
                    if pairs.any():
                        alt = self._predict_shared(
                            joint, seen, self.future_positions
                        )
                        if self.residual_target:
                            alt = alt + self._context_anchor(
                                JepaContext(reduced, joint, seen)
                            )
                        alt = self._read(alt, reduced)
                        result["text_aux"] = F.mse_loss(
                            self.observations["text"](alt)[pairs].float(),
                            y["text"][pairs],
                        )
            others = {k: z for k, z in context.latents.items() if k != name}
            if not self.cross_weight or not others:
                continue
            memory, active = self._memory(others)
            pairs = mask[name] & active.any(1, keepdim=True)
            if pairs.any():
                z = self._predict_shared(memory, active, self.future_positions)
                if self.residual_target:
                    z = z + self._context_anchor(JepaContext(others, memory, active))
                z = self._read(z, others)
                cross.append(
                    F.mse_loss(
                        self.observations[name](z)[pairs].float(), y[name][pairs]
                    )
                )
                result["cross_" + name] = cross[-1]
        result["observation"] = torch.stack(full).mean() if full else zero
        result["cross"] = torch.stack(cross).mean() if cross else zero
        return result

    def encode_context(
        self,
        text: Mapping[str, Any] | None = None,
        audio: Mapping[str, Any] | None = None,
        video: Mapping[str, Any] | None = None,
        actions: Mapping[str, Any] | None = None,
    ) -> JepaContext:
        latents = self._encode_side(
            {"text": text, "audio": audio, "video": video}, use_target=False
        )
        joint, joint_mask = self._memory(latents)
        if (
            self.context_motion_projection is not None
            and video is not None
            and video.get("frames") is not None
        ):
            features = self._context_motion_features(
                video["frames"], video.get("attention_mask")
            )
            condition = self.context_motion_projection(features).unsqueeze(1)
            joint = torch.cat((joint, condition), dim=1)
            joint_mask = torch.cat(
                (
                    joint_mask,
                    torch.ones(
                        (joint.shape[0], 1),
                        dtype=torch.bool,
                        device=joint.device,
                    ),
                ),
                dim=1,
            )
        if self.context_action_condition and actions is not None:
            action_vector, action_valid = self._action_vector(actions)
            if self.action_film is not None:
                gamma, beta = self.action_film(action_vector).chunk(2, dim=-1)
                gamma = gamma * action_valid.unsqueeze(-1).to(gamma.dtype)
                beta = beta * action_valid.unsqueeze(-1).to(beta.dtype)
                joint = joint * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
            if self.context_action_mode in {"token", "both"}:
                joint = torch.cat((joint, action_vector.unsqueeze(1)), dim=1)
                joint_mask = torch.cat((joint_mask, action_valid.unsqueeze(1)), dim=1)
        observed_history = None
        if hasattr(self, "v19"):
            from .recovery import recent
            observed_history, _ = recent({"text": text, "audio": audio, "video": video})
        return JepaContext(
            observed_history=observed_history,
            latents=latents,
            joint=joint,
            joint_mask=joint_mask,
        )

    def _action_vector(self, actions: Mapping[str, Any]) -> tuple[Tensor, Tensor]:
        if self.action_verb_embedding is None or self.action_noun_embedding is None:
            raise ValueError("action conditioning is not enabled")
        verb_ids = actions["verb_ids"].long()
        noun_ids = actions["noun_ids"].long()
        mask = actions["mask"].bool()
        if verb_ids.shape != noun_ids.shape or verb_ids.shape != mask.shape:
            raise ValueError("action ids and mask must share shape")
        if verb_ids.ndim != 2:
            raise ValueError("action ids must be [B, A]")
        if self.training and self.context_action_dropout > 0:
            keep = (
                torch.rand(mask.shape, device=mask.device)
                >= self.context_action_dropout
            )
            mask = mask & keep
        verb = self.action_verb_embedding(verb_ids.masked_fill(~mask, 0))
        noun = self.action_noun_embedding(noun_ids.masked_fill(~mask, 0))
        values = (verb + noun) * mask.unsqueeze(-1).to(verb.dtype)
        counts = mask.sum(dim=1, keepdim=True).clamp_min(1).to(verb.dtype)
        vector = values.sum(dim=1) / counts
        vector = self.action_projection(self.action_norm(vector))
        has_action = mask.any(dim=1)
        vector = vector * has_action.unsqueeze(-1).to(vector.dtype)
        return vector, has_action

    def _action_token(self, actions: Mapping[str, Any]) -> tuple[Tensor, Tensor]:
        vector, has_action = self._action_vector(actions)
        return vector.unsqueeze(1), has_action

    def _context_anchor(self, context: JepaContext) -> Tensor:
        mask = context.joint_mask
        count = mask.sum(dim=1, keepdim=True).clamp_min(1)
        mask_values = mask.unsqueeze(-1).to(context.joint.dtype)
        anchor = (context.joint * mask_values).sum(dim=1, keepdim=True)
        return anchor / count.unsqueeze(-1).to(context.joint.dtype)

    def _predict_shared(self, joint, mask, positions):
        if (
            self.predictor_checkpoint
            and self.training
            and torch.is_grad_enabled()
        ):
            from torch.utils.checkpoint import checkpoint

            return checkpoint(
                self.shared_predictor, joint, mask, positions, use_reentrant=False
            )
        return self.shared_predictor(joint, mask, positions)

    def _predict_private(self, modality, joint, mask, latent, positions):
        if (
            self.predictor_checkpoint
            and self.training
            and torch.is_grad_enabled()
        ):
            from torch.utils.checkpoint import checkpoint

            if latent is not None:
                return checkpoint(
                    self.private_predictors[modality].forward_parts,
                    joint,
                    mask,
                    latent.private,
                    latent.token_positions,
                    latent.token_mask,
                    True,
                    positions,
                    use_reentrant=False,
                )
            empty = joint.new_empty((0,))
            return checkpoint(
                self.private_predictors[modality].forward_parts,
                joint,
                mask,
                empty,
                empty,
                empty,
                False,
                positions,
                use_reentrant=False,
            )
        return self.private_predictors[modality](joint, mask, latent, positions)

    def predict(self, context: JepaContext) -> JepaPredictions:
        unified = None
        if self.shared_predictor.mode == "unified":
            unified = self._predict_shared(
                context.joint,
                context.joint_mask,
                self.future_positions,
            )
            if self.residual_target:
                unified = unified + self._context_anchor(context)
            unified = self._read(unified, context.latents)
            shared: dict[str, Tensor] = {}
        else:
            shared = self._predict_shared(
                context.joint,
                context.joint_mask,
                self.future_positions,
            )
        shared_positions = self.future_positions.to(
            device=context.joint.device, dtype=context.joint.dtype
        )
        private: dict[str, Tensor] = {}
        for modality in MODALITY_ORDER:
            private[modality] = self._predict_private(
                modality,
                context.joint,
                context.joint_mask,
                context.latents.get(modality),
                shared_positions,
            )
        mask = context.joint_mask.any(1, keepdim=True).expand(
            -1, self.num_future_queries
        )
        return JepaPredictions(
            shared=shared,
            private=private,
            mask={modality: mask for modality in MODALITY_ORDER},
            positions=self.future_positions,
            unified=unified,
        )

    def predict_ar(
        self,
        context: JepaContext,
        targets: JepaTargets | None = None,
        teacher_forcing: bool = False,
    ) -> Tensor:
        if teacher_forcing:
            raise ValueError("AR prediction must never consume real future latents")
        predictor = self.shared_predictor
        if predictor.mode != "unified":
            raise ValueError("AR rollout requires unified shared predictor")
        batch_size = context.joint.shape[0]
        device = context.joint.device
        dtype = context.joint.dtype
        memory = context.joint
        memory_mask = context.joint_mask
        predictions: list[Tensor] = []
        anchor = self._context_anchor(context) if self.residual_target else None
        future_embedding = (
            self.ar_future_embedding.to(device=device, dtype=dtype)
            if self.ar_future_embedding is not None
            else 0.0
        )
        for index in range(self.num_future_queries):
            position = self.future_positions[index].reshape(1, 1)
            time_features = continuous_time_encoding(
                position.to(device=device, dtype=torch.float32),
                predictor.d_model,
                bands=predictor.time_encoding_bands,
            ).to(dtype)
            query = (
                predictor.query_embeddings[:, index : index + 1]
                .to(device=device, dtype=dtype)
                .expand(batch_size, -1, -1)
                + time_features
                + future_embedding
            )
            hidden = predictor.decode(query, memory, memory_mask)
            hidden = predictor.output_norm(predictor.output_head(hidden))
            valid = memory_mask.any(dim=1)
            hidden = masked_zero(hidden, valid.unsqueeze(1).expand(-1, hidden.shape[1]))
            if anchor is not None:
                hidden = hidden + anchor
            predictions.append(hidden)
            if index < self.num_future_queries - 1:
                token = hidden
                token = token + time_features + future_embedding
                memory = torch.cat((memory, token), dim=1)
                memory_mask = torch.cat(
                    (
                        memory_mask,
                        torch.ones((batch_size, 1), dtype=torch.bool, device=device),
                    ),
                    dim=1,
                )
        return torch.cat(predictions, dim=1)

    def encode_targets(
        self,
        text: Mapping[str, Any] | None = None,
        audio: Mapping[str, Any] | None = None,
        video: Mapping[str, Any] | None = None,
    ) -> JepaTargets:
        latents = self._encode_side(
            {"text": text, "audio": audio, "video": video}, use_target=True
        )
        shared: dict[str, Tensor] = {}
        private: dict[str, Tensor] = {}
        masks: dict[str, Tensor] = {}
        for modality, latent in latents.items():
            shared_values, target_mask = pool_tokens_to_sub_bins(
                latent.shared,
                latent.token_mask,
                latent.token_positions,
                self.alignment_bins,
                self.future_spatial_tokens,
            )
            private_values, private_mask = pool_tokens_to_sub_bins(
                latent.private,
                latent.token_mask,
                latent.token_positions,
                self.alignment_bins,
                self.future_spatial_tokens,
            )
            if not bool(torch.equal(target_mask, private_mask)):
                raise ValueError("shared/private target masks must match")
            shared[modality] = shared_values.detach()
            private[modality] = private_values.detach()
            masks[modality] = target_mask
        positions = self.future_positions.to(
            device=next(iter(shared.values())).device,
            dtype=next(iter(shared.values())).dtype,
        )
        unified = None
        unified_mask = None
        if self.shared_predictor.mode == "unified":
            unified, unified_mask = self._fuse_targets(shared, masks)
        return JepaTargets(
            shared=shared,
            private=private,
            mask=masks,
            positions=positions,
            unified=unified,
            unified_mask=unified_mask,
        )

    def _fuse_targets(
        self,
        shared: Mapping[str, Tensor],
        masks: Mapping[str, Tensor],
    ) -> tuple[Tensor, Tensor]:
        first = next(iter(shared.values()))
        if self.target_fusion_mode == "adaptive":
            present = [modality for modality in MODALITY_ORDER if modality in shared]
            targets = torch.stack(
                [
                    F.normalize(shared[modality].float(), dim=-1, eps=1e-6)
                    for modality in present
                ],
                dim=0,
            )
            target_masks = torch.stack([masks[modality] for modality in present], dim=0)
            counts = target_masks.sum(dim=0)
            valid = counts > 0
            mean = (targets * target_masks.unsqueeze(-1).to(targets.dtype)).sum(
                dim=0
            ) / counts.clamp_min(1).unsqueeze(-1).to(targets.dtype)
            scores = (targets * mean.unsqueeze(0)).sum(
                dim=-1
            ) / self.target_fusion_temperature
            if self.target_fusion_prior:
                prior = torch.tensor(
                    [
                        max(
                            float(self.unified_fusion_weights.get(modality, 1.0)),
                            1e-6,
                        )
                        for modality in present
                    ],
                    device=scores.device,
                    dtype=scores.dtype,
                )
                scores = scores + prior.log().view(-1, 1, 1)
            scores = scores.masked_fill(~target_masks, float("-inf"))
            scores = torch.where(valid.unsqueeze(0), scores, torch.zeros_like(scores))
            weights = torch.softmax(scores, dim=0)
            weights = weights * target_masks.to(weights.dtype)
            fused = (weights.unsqueeze(-1) * targets).sum(dim=0)
            return fused.to(first.dtype), valid
        fused = torch.zeros_like(first)
        weights = torch.zeros(first.shape[:2], dtype=first.dtype, device=first.device)
        for modality in MODALITY_ORDER:
            if modality not in shared:
                continue
            mask = masks[modality]
            weight = float(self.unified_fusion_weights.get(modality, 1.0))
            normalized = F.normalize(shared[modality].float(), dim=-1, eps=1e-6)
            fused = fused + weight * normalized * mask.unsqueeze(-1).to(fused.dtype)
            weights = weights + weight * mask.to(weights.dtype)
        fused = fused / weights.clamp_min(1e-6).unsqueeze(-1)
        unified_mask = weights > 0
        return fused.to(first.dtype), unified_mask

    def forward(
        self,
        context: Mapping[str, Mapping[str, Any] | None],
        future: Mapping[str, Mapping[str, Any] | None] | None = None,
        compute_loss: bool = True,
        context_modality_valid: Tensor | None = None,
    ) -> JepaOutput:
        context_output = self.encode_context(
            text=context.get("text"),
            audio=context.get("audio"),
            video=context.get("video"),
            actions=context.get("actions"),
        )
        targets = None
        if future is not None:
            targets = self.encode_targets(
                text=future.get("text"),
                audio=future.get("audio"),
                video=future.get("video"),
            )
        if self.ar_rollout:
            unified = self.predict_ar(
                context_output,
                teacher_forcing=False,
            )
            predictions = JepaPredictions(
                shared={},
                private={},
                mask={},
                positions=self.future_positions,
                unified=unified,
            )
        else:
            predictions = self.predict(context_output)
        loss = None
        if targets is not None and compute_loss:
            loss = self.criterion(
                predictions,
                targets,
                context_output,
                context_modality_valid=context_modality_valid,
            )
            if self.window_queue is not None and self.training:
                with torch.autocast(
                    device_type=context_output.joint.device.type, enabled=False
                ):
                    loss["window_reg"] = self.window_queue(context_output.latents)
                    loss["total"] = (
                        loss["total"] + self.window_weight * loss["window_reg"]
                    )
            if self.observations is not None:
                loss.update(self._observable_loss(context_output, predictions, future))
                loss["total"] = (
                    loss["total"]
                    + self.observation_weight * loss["observation"]
                    + self.cross_weight * loss["cross"]
                    + self.text_without_video * loss.get("text_aux", 0.0)
                )
        return JepaOutput(
            context=context_output,
            predictions=predictions,
            targets=targets,
            loss=loss,
        )

    def online_parameters(self):
        return [parameter for parameter in self.parameters() if parameter.requires_grad]

    def online_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.online_parameters())

    def target_parameter_count(self) -> int:
        return self.target_encoder.target_parameter_count()

    def ema_update(self, decay: float | None = None) -> None:
        if getattr(self, "frozen_base", False):
            return
        value = (
            float(self.config["training"]["ema_decay"])
            if decay is None
            else float(decay)
        )
        self.target_encoder.ema_update(self.encoders, self.projections, value)

    @torch.no_grad()
    def sync_target(self) -> None:
        self.target_encoder.load_from_online(self.encoders, self.projections)
