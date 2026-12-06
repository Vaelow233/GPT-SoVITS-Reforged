from typing import Literal, Self

from pydantic import BaseModel, Field, ConfigDict, field_validator, model_validator


class Response(BaseModel):
    success: bool
    message: str
    data: object | None

class RequestModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        validate_default=True,
    )

class Model(RequestModel):
    name: str
    bert_base_path: str
    cnhuhbert_base_path: str
    t2s_weights_path: str
    vits_weights_path: str
    version: Literal["v1", "v2", "v2Pro", "v2ProPlus", "v3", "v4", "v5dev", "v5turbo"]

class Source(RequestModel):
    type: Literal['file']
    content: str

class ReferenceAudio(RequestModel):
    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("reference text must contain non-whitespace characters")
        return value
    name: str
    source: Source
    text: str
    language: str
    auxiliary: list[str]

class InferenceParameters(RequestModel):
    top_k: int = Field(default=15, ge=1)
    top_p: float = Field(default=1.0, gt=0, le=1)
    temperature: float = Field(default=1.0, gt=0, le=1)
    text_split_method: Literal["cut0", "cut1", "cut2", "cut3", "cut4", "cut5"] = "cut5"
    batch_size: int = Field(default=1, ge=1)
    batch_threshold: float = Field(default=0.75, gt=0, le=1)
    split_bucket: bool = False
    speed_factor: float = Field(default=1.0, gt=0)
    fragment_interval: float = Field(default=0.3, ge=0)
    seed: int = Field(default=-1, ge=-1, le=4294967295)
    parallel_infer: bool = True
    repetition_penalty: float = Field(default=1.35, gt=0)
    sample_steps: int = Field(default=32, ge=1)
    cfg_rate: float | None = Field(default=None, ge=0)
    super_sampling: bool = False
    overlap_length: int = Field(default=2, ge=1)
    min_chunk_length: int = Field(default=16, ge=1)
    streaming_chunk_seconds: float = Field(default=2.0, ge=0.2, le=5.0)

class InferenceRequest(RequestModel):
    model: str
    text: str
    text_language: str
    reference: str
    parameters: InferenceParameters = Field(default_factory=InferenceParameters)
    streaming: bool

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must contain non-whitespace characters")
        return value

    @model_validator(mode="after")
    def validate_chunk_lengths(self) -> Self:
        p = self.parameters
        if self.streaming and p.min_chunk_length <= p.overlap_length:
            raise ValueError("min_chunk_length must be greater than overlap_length")
        return self

class InferenceStatus(BaseModel):
    exists: bool
    status: Literal["pending", "running", "completed", "interrupted", "timeout", "failed", "unknown"]
    chunks: int
    error: str | None
