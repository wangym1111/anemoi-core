# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

from __future__ import annotations

import logging
from enum import Enum
from typing import Annotated
from typing import Any
from typing import Literal
from typing import Optional
from typing import Union

from omegaconf import DictConfig
from omegaconf import OmegaConf
from pydantic import BaseModel as PydanticBaseModel
from pydantic import Field
from pydantic import NonNegativeFloat
from pydantic import NonNegativeInt
from pydantic import PositiveFloat
from pydantic import PositiveInt
from pydantic import model_validator

from anemoi.models.layers.target_features import VALID_TARGET_FEATURES
from anemoi.models.schemas.schema_utils import DatasetDict
from anemoi.utils.schemas import BaseModel

from .aggregator import AggregatorSchema  # noqa: TC001
from .bounding import BoundingSchema
from .decoder import GNNDecoderSchema  # noqa: TC001
from .decoder import GraphTransformerDecoderSchema  # noqa: TC001
from .decoder import PointWiseBackwardMapperSchema  # noqa: TC001
from .decoder import TransformerDecoderSchema  # noqa: TC001
from .encoder import GNNEncoderSchema  # noqa: TC001
from .encoder import GraphTransformerEncoderSchema  # noqa: TC001
from .encoder import PointWiseForwardMapperSchema  # noqa: TC001
from .encoder import TransformerEncoderSchema  # noqa: TC001
from .processor import GNNProcessorSchema  # noqa: TC001
from .processor import GraphTransformerProcessorSchema  # noqa: TC001
from .processor import NoOpProcessorSchema  # noqa: TC001
from .processor import PointWiseMLPProcessorSchema  # noqa: TC001
from .processor import TransformerProcessorSchema  # noqa: TC001
from .residual import ResidualConnectionSchema

LOGGER = logging.getLogger(__name__)


class DefinedModels(str, Enum):
    ANEMOI_MODEL_ENC_PROC_DEC = "anemoi.models.models.encoder_processor_decoder.AnemoiModelEncProcDec"
    ANEMOI_MODEL_ENC_PROC_DEC_SHORT = "anemoi.models.models.AnemoiModelEncProcDec"
    ANEMOI_ENS_MODEL_ENC_PROC_DEC = "anemoi.models.models.ens_encoder_processor_decoder.AnemoiEnsModelEncProcDec"
    ANEMOI_ENS_MODEL_ENC_PROC_DEC_SHORT = "anemoi.models.models.AnemoiEnsModelEncProcDec"
    ANEMOI_MODEL_HIER_ENC_PROC_DEC = "anemoi.models.models.hierarchical.AnemoiModelEncProcDecHierarchical"
    ANEMOI_MODEL_HIER_ENC_PROC_DEC_SHORT = "anemoi.models.models.AnemoiModelEncProcDecHierarchical"
    ANEMOI_TRANSPORT_MODEL_ENC_PROC_DEC = (
        "anemoi.models.models.transport_encoder_processor_decoder.AnemoiTransportModelEncProcDec"
    )
    ANEMOI_TRANSPORT_MODEL_ENC_PROC_DEC_SHORT = "anemoi.models.models.AnemoiTransportModelEncProcDec"
    ANEMOI_TRANSPORT_TEND_MODEL_ENC_PROC_DEC = (
        "anemoi.models.models.transport_encoder_processor_decoder.AnemoiTransportTendModelEncProcDec"
    )
    ANEMOI_TRANSPORT_TEND_MODEL_ENC_PROC_DEC_SHORT = "anemoi.models.models.AnemoiTransportTendModelEncProcDec"
    ANEMOI_MODEL_GRID_CONV_AUTOENCODER = "anemoi.models.models.grid_conv_autoencoder.AnemoiModelGridConvAutoEncoder"
    ANEMOI_MODEL_GRID_CONV_AUTOENCODER_SHORT = "anemoi.models.models.AnemoiModelGridConvAutoEncoder"
    ANEMOI_MODEL_LATENT_PROCESSOR_AUTOENCODER = (
        "anemoi.models.models.latent_processor_autoencoder.AnemoiModelLatentProcessorAutoEncoder"
    )
    ANEMOI_MODEL_LATENT_PROCESSOR_AUTOENCODER_SHORT = "anemoi.models.models.AnemoiModelLatentProcessorAutoEncoder"
    ANEMOI_MODEL_TWO_GRID_AUTOENCODER = "anemoi.models.models.two_grid_autoencoder.AnemoiModelTwoGridAutoEncoder"
    ANEMOI_MODEL_TWO_GRID_AUTOENCODER_SHORT = "anemoi.models.models.AnemoiModelTwoGridAutoEncoder"


class Model(BaseModel):
    target_: DefinedModels = Field(..., alias="_target_")
    "Model object defined in anemoi.models.model."
    hidden_nodes_name: str | list[str] = Field(examples=["hidden", ["hidden1", "hidden2"]])
    "Name of the hidden nodes. If the model is hierarchical, it can be a list of names for each level."
    latent_skip: bool = Field(default=True)
    "Add skip connection in latent space before/after processor."
    convert_: str = Field("none", alias="_convert_")
    "Keep OmegaConf containers when instantiating — model code uses attribute-style access throughout."


class SparseProjectorSchema(BaseModel):
    num_chunks: PositiveInt = Field(default=1, examples=[1])
    "Number of chunks to use for sparse projection matmuls."


class TransportSourceConfig(BaseModel):
    """Configuration of the starting/source field for transport objectives.

    The defaults map 1:1 to :class:`TransportSourceSettings` in
    ``anemoi.models.transport.settings`` and are restated here so that importing
    the schemas does not pull in the model code.
    """

    kind: Literal["default", "zero", "gaussian", "reference_state"] = "default"
    "Starting field used before the transport objective moves toward the target."
    scale: NonNegativeFloat = Field(default=1.0, examples=[1.0])
    "Multiplier applied to the starting/source field."
    noise_scale: NonNegativeFloat = Field(default=0.0, examples=[0.1])
    "Additional additive Gaussian noise applied to the starting/source field."


class TransportConfig(BaseModel):
    """Configuration of the transport objective, path, conditioning and inference.

    The defaults map 1:1 to :class:`EdmSettings`, :class:`NoiseConditioningSettings`
    and :class:`StochasticInterpolantSettings` in ``anemoi.models.transport.settings``
    and are restated here so that importing the schemas does not pull in the model code.
    """

    objective: Literal["edm_diffusion", "stochastic_interpolant"] = "edm_diffusion"
    "Training and sampling objective used by the transport model."
    sigma_data: PositiveFloat = Field(default=1.0, examples=[1.0])
    "Typical data scale used by EDM diffusion."
    noise_channels: PositiveInt = Field(default=32, examples=[32])
    "Number of channels in the noise or bridge-time embedding."
    noise_cond_dim: PositiveInt = Field(default=16, examples=[16])
    "Size of the conditioning vector passed to conditional layers."
    sigma_max: PositiveFloat = Field(default=100.0, examples=[100.0])
    "Maximum EDM diffusion noise level used during training."
    sigma_min: PositiveFloat = Field(default=0.02, examples=[0.02])
    "Minimum EDM diffusion noise level used during training."
    rho: PositiveFloat = Field(default=7.0, examples=[7.0])
    "Shape parameter for the Karras EDM noise schedule."
    si_alpha_schedule: Literal["linear"] = "linear"
    "Schedule for how strongly the SI bridge keeps the source field."
    si_beta_schedule: Literal["linear", "quadratic"] = "linear"
    "Schedule for how strongly the SI bridge moves toward the target field."
    si_sigma_schedule: Literal["brownian_bridge", "quadratic_bridge"] = "brownian_bridge"
    "Schedule for the SI bridge-noise amplitude."
    source: TransportSourceConfig = Field(default_factory=TransportSourceConfig)
    "Configuration for the starting/source field."
    si_noise_scale: NonNegativeFloat = Field(default=1.0, examples=[1.0])
    "Overall scale of the stochastic-interpolant bridge noise."
    training_condition: dict = Field(default_factory=dict)
    "Distribution used to sample one training noise level or bridge time per sample."
    noise_embedder: dict = Field(default_factory=dict)
    "Hydra configuration for embedding the current noise level or bridge time."
    inference_defaults: dict = Field(default_factory=dict)
    "Default sampler parameters used during inference."


class TransportModel(Model):
    transport: TransportConfig = Field(default_factory=TransportConfig)
    "Transport model objective, path, conditioning, and inference configuration."


class NoOutputMaskSchema(BaseModel):
    target_: Literal["anemoi.training.utils.masks.NoOutputMask"] = Field(..., alias="_target_")


class Boolean1DSchema(BaseModel):
    target_: Literal["anemoi.training.utils.masks.Boolean1DMask"] = Field(..., alias="_target_")
    attribute_name: str = Field(example="cutout_mask")


OutputMaskSchemas = Union[NoOutputMaskSchema, Boolean1DSchema]


class EncodersSchema(BaseModel):
    """Encoder schema"""

    source_datasets: list[str] = Field(..., example=["dataset1", "dataset2"])
    "List of datasets for which the encoder is applicable."
    dataset_fusing_strategy: Literal["not_supported"] = Field(default="not_supported")
    "Dataset fusing strategy. Default to 'not_supported'."
    mapper: Union[
        GNNEncoderSchema,
        GraphTransformerEncoderSchema,
        TransformerEncoderSchema,
        PointWiseForwardMapperSchema,
    ] = Field(
        ...,
        discriminator="target_",
    )


class DecodersSchema(BaseModel):
    """Decoder schema"""

    target_datasets: list[str] = Field(..., example=["dataset1", "dataset2"])
    "List of datasets for which the decoder is applicable."
    target_node_features: list[Literal[tuple(sorted(VALID_TARGET_FEATURES))]] = Field(
        default_factory=lambda: ["encoded_data"]
    )
    "Whether to use the encoded latents from the encoder."
    mapper: Union[
        GNNDecoderSchema,
        GraphTransformerDecoderSchema,
        TransformerDecoderSchema,
        PointWiseBackwardMapperSchema,
    ] = Field(
        ...,
        discriminator="target_",
    )


class BaseModelSchema(PydanticBaseModel):
    keep_batch_sharded: bool = Field(default=True)
    "Keep the input batch and the output of the model sharded"
    sparse_projector: SparseProjectorSchema = Field(default_factory=SparseProjectorSchema)
    "Sparse projection settings."
    model: Model = Field(default_factory=Model)
    "Model schema."
    node_trainable_parameters: dict[str, NonNegativeInt] = Field(examples=[{"data": 8, "hidden": 8}])
    "Learnable node and edge parameters."
    bounding: DatasetDict[list[BoundingSchema]]
    "List of bounding configuration applied in order to the specified variables."
    output_mask: DatasetDict[OutputMaskSchemas]  # !TODO CHECK!
    "Output mask"
    latent_skip: bool = True
    "Add skip connection in latent space before/after processor."
    latent_aggregator: AggregatorSchema
    "Latent aggregator schema."
    processor: Union[
        NoOpProcessorSchema,
        GNNProcessorSchema,
        GraphTransformerProcessorSchema,
        TransformerProcessorSchema,
        PointWiseMLPProcessorSchema,
    ] = Field(
        ...,
        discriminator="target_",
    )
    "Model processor schema."
    encoders: dict[str, EncodersSchema]
    "Model encoders schemas."
    decoders: dict[str, DecodersSchema]
    "Model decoders schemas."
    residual: DatasetDict[ResidualConnectionSchema]
    "Residual connection schema."
    compile: Optional[list[dict[str, Any]]] = Field(None)
    "Modules to be compiled"
    recompile_limit: PositiveInt = 8
    "How many times torch.compile will recompile a function for a given input shape."

    @model_validator(mode="before")
    @classmethod
    def grid_conv_model_needs_its_schema(cls, data: Any) -> Any:
        """Keep a grid conv model from validating against a schema that would drop ``grid_conv``.

        Without this, an error in ``model.grid_conv`` makes the union fall back to this schema.
        """
        try:
            target = str(data["model"]["_target_"])
        except (KeyError, TypeError):
            return data
        if "GridConvAutoEncoder" in target and not issubclass(cls, GridConvModelSchema):
            msg = f"{target} is validated by GridConvModelSchema only."
            raise ValueError(msg)
        if "LatentProcessorAutoEncoder" in target and not issubclass(cls, LatentProcessorAutoEncoderSchema):
            msg = f"{target} is validated by LatentProcessorAutoEncoderSchema only."
            raise ValueError(msg)
        if "TwoGridAutoEncoder" in target and not issubclass(cls, TwoGridAutoEncoderSchema):
            msg = f"{target} is validated by TwoGridAutoEncoderSchema only."
            raise ValueError(msg)
        return data

    @model_validator(mode="before")
    @classmethod
    def cast_encoder_decoder_keys_to_str(cls, data: Any) -> Any:
        """Cast encoder/decoder dict keys to str (YAML may parse them as int)."""
        for field in ("encoders", "decoders"):
            if field in data:
                if isinstance(data[field], dict):
                    data[field] = {str(k): v for k, v in data[field].items()}
                elif isinstance(data[field], DictConfig):
                    data[field] = OmegaConf.create({str(k): v for k, v in data[field].items()})
        return data


class NoOpNoiseInjectorSchema(BaseModel):
    """Schema for NoOpNoiseInjector - passes input through unchanged."""

    target_: Literal["anemoi.models.layers.ensemble.NoOpNoiseInjector"] = Field(..., alias="_target_")
    "No-op noise injector class"


class NoiseConditioningSchema(BaseModel):
    """Schema for NoiseConditioning - generates noise for conditioning."""

    target_: Literal["anemoi.models.layers.ensemble.NoiseConditioning"] = Field(..., alias="_target_")
    "Noise conditioning layer class"
    noise_std: NonNegativeInt = Field(example=1)
    "Standard deviation of the noise to be injected."
    noise_channels_dim: NonNegativeInt = Field(example=4)
    "Number of channels in the noise tensor."
    noise_mlp_hidden_dim: NonNegativeInt = Field(example=8)
    "Hidden dimension of the MLP used to process the noise."
    layer_kernels: Union[dict[str, dict], None] = Field(default_factory=dict)
    "Settings related to custom kernels for encoder processor and decoder blocks"
    noise_matrix: Optional[str] = Field(default=None)
    "Path to the noise projection matrix file (.npz). If None, no projection is applied."
    noise_edges_name: Optional[tuple[str, str, str]] = Field(default=None)
    "Edge type identifier (src, relation, dst) for graph-based noise projection."
    edge_weight_attribute: Optional[str] = Field(default=None)
    "Optional edge attribute name for graph-based noise projection weights."
    row_normalize_noise_matrix: bool = Field(default=False)
    "Whether to row-normalize the noise projection matrix weights."
    autocast: bool = Field(default=False)
    "Whether to use autocast for the noise projection matrix operations."


class NoiseInjectorSchema(BaseModel):
    """Schema for NoiseInjector - injects noise directly into input tensor."""

    target_: Literal["anemoi.models.layers.ensemble.NoiseInjector"] = Field(..., alias="_target_")
    "Noise injector layer class"
    noise_std: NonNegativeInt = Field(example=1)
    "Standard deviation of the noise to be injected."
    noise_channels_dim: NonNegativeInt = Field(example=4)
    "Number of channels in the noise tensor."
    noise_mlp_hidden_dim: NonNegativeInt = Field(example=8)
    "Hidden dimension of the MLP used to process the noise."
    layer_kernels: Union[dict[str, dict], None] = Field(default_factory=dict)
    "Settings related to custom kernels for encoder processor and decoder blocks"


NoiseInjectorUnion = Annotated[
    Union[NoOpNoiseInjectorSchema, NoiseConditioningSchema, NoiseInjectorSchema],
    Field(discriminator="target_"),
]


class EnsModelSchema(BaseModelSchema):
    noise_injector: NoiseInjectorUnion = Field(...)
    "Noise injection configuration. Use NoOpNoiseInjector to disable, NoiseConditioning for conditioning, or NoiseInjector for direct injection."
    condition_on_residual: bool = Field(default=False)
    "Whether to condition the noise injection on the residual connection."


class TransportModelSchema(BaseModelSchema):
    model: TransportModel = Field(default_factory=TransportModel)
    "Transport model schema."

    @model_validator(mode="after")
    def validate_no_bounding_for_transport(self) -> "TransportModelSchema":
        if self.bounding:
            if "datasets" in self.bounding:
                for dataset_name, bounding_list in self.bounding["datasets"].items():
                    if (bounding_list is not None) and len(bounding_list) > 0:
                        msg = (
                            "Transport models do not support bounding layers. "
                            f"Found {len(bounding_list)} bounding configuration(s) for dataset '{dataset_name}'. "
                            f"Please remove all bounding configurations for transport models."
                        )
                        raise ValueError(msg)
            elif len(self.bounding) > 0:
                msg = (
                    "Transport models do not support bounding layers. "
                    f"Found {len(self.bounding)} bounding configuration(s). "
                    f"Please remove all bounding configurations for transport models."
                )
                raise ValueError(msg)
        return self


class TransportTendModelSchema(TransportModelSchema):
    condition_on_residual: bool = Field(default=False)
    "Whether to condition the noise injection on the residual connection."


class HierarchicalModelSchema(BaseModelSchema):
    enable_hierarchical_level_processing: bool = Field(default=False)
    "Toggle to do message passing at every downscaling and upscaling step"
    level_process_num_layers: NonNegativeInt = Field(default=1)
    "Number of message passing steps at each level"
    upscale_mapper: Union[
        GNNEncoderSchema,
        GraphTransformerEncoderSchema,
        TransformerEncoderSchema,
        PointWiseForwardMapperSchema,
    ] = Field(
        ...,
        discriminator="target_",
    )
    "Mapper used to upscale from a lower level to a higher level in the hierarchy."
    downscale_mapper: Union[
        GNNDecoderSchema,
        GraphTransformerDecoderSchema,
        TransformerDecoderSchema,
        PointWiseBackwardMapperSchema,
    ] = Field(
        ...,
        discriminator="target_",
    )
    "Mapper used to downscale from a higher level to a lower level in the hierarchy."

    @model_validator(mode="before")
    @classmethod
    def default_num_channels_in_hierarchical_mapper(cls, data: Any) -> Any:
        """Allow num_channels to be omitted.

        It will be set at model build time.
        """
        for mapper_field in ("upscale_mapper", "downscale_mapper"):
            if mapper_field in data:
                mapper = data[mapper_field]
                if isinstance(data, dict):
                    mapper["num_channels"] = 1
                elif isinstance(data, DictConfig):
                    OmegaConf.update(mapper, "num_channels", 1, force_add=True)
        return data


class GridConvTransformerSchema(BaseModel):
    """Neighbourhood-attention transformer on the latent grid of ``AnemoiModelGridConvAutoEncoder``."""

    num_layers: NonNegativeInt = Field(default=0)
    "Transformer blocks in the encoder (before the latent projection) and in the decoder (after it) each; 0 disables."
    num_heads: PositiveInt = Field(default=8)
    "Attention heads; must divide the bottleneck width channels[-1]."
    window_radius: PositiveInt = Field(default=3)
    "Attention neighbourhood: the latent cells within r cells, (2r+1)**2 in all. Each block widens the reach by r."
    mlp_hidden_ratio: PositiveInt = Field(default=4)
    "Hidden width of the MLP relative to channels[-1]."


class GridConvSchema(BaseModel):
    """Settings of ``AnemoiModelGridConvAutoEncoder`` (a convolutional autoencoder on a regular grid)."""

    grid_shape: Optional[dict[str, Annotated[list[PositiveInt], Field(min_length=2, max_length=2)]]] = Field(
        default=None, examples=[{"data": [600, 800]}]
    )
    "Per dataset ``[ny, nx]`` of the row-major data grid; inferred from the coordinates when omitted."
    channels: list[PositiveInt] = Field(default=[32, 64, 128, 256], min_length=1)
    "Channels per resolution level; the grid is downsampled by 2 between levels (factor 2**(len-1))."
    latent_channels: PositiveInt = Field(default=16)
    "Channels of the latent state per latent grid cell."
    num_res_blocks: NonNegativeInt = Field(default=2)
    "Residual blocks per level in the encoder and the decoder."
    norm: Literal["channel_layer", "none"] = Field(default="channel_layer")
    "Per-grid-point LayerNorm over channels. Domain-wide norms (GroupNorm) would make increments non-local."
    padding_mode: Literal["replicate", "reflect", "zeros"] = Field(default="replicate")
    "Convolution padding at the domain boundary."
    downsample: Literal["avgpool", "conv"] = Field(default="avgpool")
    "Average pooling then conv3x3, or a stride-2 conv3x3."
    upsample: Literal["bilinear", "bicubic"] = Field(default="bilinear")
    "Smooth 2x interpolation before each decoder conv3x3 (no transposed convolutions)."
    gradient_checkpointing: bool = Field(default=True)
    "Recompute the activations of each level in the backward pass to save memory."
    latent_transformer: GridConvTransformerSchema = Field(default_factory=GridConvTransformerSchema)
    "Optional transformer on the latent grid (disabled by default)."

    @model_validator(mode="after")
    def check_latent_transformer_heads(self) -> "GridConvSchema":
        heads = self.latent_transformer.num_heads
        if self.latent_transformer.num_layers and self.channels[-1] % heads != 0:
            msg = f"latent_transformer.num_heads ({heads}) must divide the bottleneck channels ({self.channels[-1]})."
            raise ValueError(msg)
        return self


class GridConvModelSchema(BaseModelSchema):
    grid_conv: GridConvSchema = Field(default_factory=GridConvSchema)
    "Settings of the grid convolutional autoencoder; the mapper and processor sections are not used."

    @model_validator(mode="after")
    def check_grid_conv_target(self) -> "GridConvModelSchema":
        target = getattr(self.model.target_, "value", self.model.target_)
        if "GridConvAutoEncoder" not in str(target):
            msg = "model.grid_conv is only used by anemoi.models.models.AnemoiModelGridConvAutoEncoder."
            raise ValueError(msg)
        return self


ProcessorSchema = Union[
    NoOpProcessorSchema,
    GNNProcessorSchema,
    GraphTransformerProcessorSchema,
    TransformerProcessorSchema,
    PointWiseMLPProcessorSchema,
]


class LatentProcessorAutoEncoderSchema(BaseModelSchema):
    """``AnemoiModelLatentProcessorAutoEncoder``: ``processor`` before the latent, ``decoder_processor`` after it."""

    decoder_processor: ProcessorSchema = Field(..., discriminator="target_")
    "Processor between the latent state and the decoder mappers (same options as processor)."
    identity_init_processors: bool = Field(default=True)
    "Start both processors as the identity (zero residual branches); transformer processors only."
    latent_channels: Optional[PositiveInt] = Field(default=None, examples=[32])
    "Channels of z per hidden node, projected from/to num_channels per node; None: z has num_channels."

    @model_validator(mode="after")
    def check_latent_processor_target(self) -> "LatentProcessorAutoEncoderSchema":
        target = getattr(self.model.target_, "value", self.model.target_)
        if "LatentProcessorAutoEncoder" not in str(target):
            msg = "model.decoder_processor is only used by anemoi.models.models.AnemoiModelLatentProcessorAutoEncoder."
            raise ValueError(msg)
        return self


class CoarseLatentSchema(BaseModel):
    """Coarse latent grid of ``AnemoiModelTwoGridAutoEncoder``."""

    nodes_name: str = Field(default="hidden_coarse")
    "Coarse hidden nodes of the graph; needs hidden -> coarse and coarse -> hidden edges."
    weight_attribute: str = Field(default="gauss_weight")
    "Edge attribute with the averaging weights between the two grids (e.g. GaussianDistanceWeights)."
    filter_fine: bool = Field(default=True)
    "Remove the broad patterns from the fine latent state, so that the coarse grid has to hold them."
    decoder_processor: Optional[ProcessorSchema] = Field(default=None, discriminator="target_")
    "Processor on the coarse grid of the decoder; needs coarse -> coarse edges. None: no coarse layers."


class TwoGridAutoEncoderSchema(LatentProcessorAutoEncoderSchema):
    """``AnemoiModelTwoGridAutoEncoder``: latent state on a fine and a coarse hidden grid."""

    coarse_latent: CoarseLatentSchema
    "The coarse latent grid."

    @model_validator(mode="after")
    def check_latent_processor_target(self) -> "TwoGridAutoEncoderSchema":
        target = getattr(self.model.target_, "value", self.model.target_)
        if "TwoGridAutoEncoder" not in str(target):
            msg = "model.coarse_latent is only used by anemoi.models.models.AnemoiModelTwoGridAutoEncoder."
            raise ValueError(msg)
        return self


ModelSchema = Union[
    GridConvModelSchema,
    TwoGridAutoEncoderSchema,
    LatentProcessorAutoEncoderSchema,
    BaseModelSchema,
    EnsModelSchema,
    HierarchicalModelSchema,
    TransportModelSchema,
    TransportTendModelSchema,
]
