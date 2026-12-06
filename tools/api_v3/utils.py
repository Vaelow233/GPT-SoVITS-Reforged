import gc
import time
from collections.abc import Iterable, Iterator
from io import BytesIO
from typing import Tuple, List, Literal, Any, Optional

import numpy as np
import torchaudio
from pydantic import BaseModel, ConfigDict

import torch
from module.mel_processing import spectrogram_torch, mel_spectrogram_torch
from module.models import SynthesizerTrnV3
from module.models_v5 import V5_VERSIONS, synthesize_v5_mel
from tools.audio_sr import AP_BWE

import torch.nn.functional as F

vocoder_models = {"v3", "v4"} | V5_VERSIONS

mute_tokens: dict = {
    "v1" : 486,
    "v2" : 486,
    "v2Pro": 486,
    "v2ProPlus": 486,
    "v3" : 486,
    "v4" : 486,
    "v5dev": 486,
    "v5turbo": 486,
}

default_configs = {
    "v1": {
        "device": "cpu",
        "is_half": False,
        "version": "v1",
        "t2s_weights_path": "GPT_SoVITS/pretrained_models/s1bert25hz-2kh-longer-epoch=68e-step=50232.ckpt",
        "vits_weights_path": "GPT_SoVITS/pretrained_models/s2G488k.pth",
        "cnhuhbert_base_path": "GPT_SoVITS/pretrained_models/chinese-hubert-base",
        "bert_base_path": "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
    },
    "v2": {
        "device": "cpu",
        "is_half": False,
        "version": "v2",
        "t2s_weights_path": "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt",
        "vits_weights_path": "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth",
        "cnhuhbert_base_path": "GPT_SoVITS/pretrained_models/chinese-hubert-base",
        "bert_base_path": "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
    },
    "v3": {
        "device": "cpu",
        "is_half": False,
        "version": "v3",
        "t2s_weights_path": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
        "vits_weights_path": "GPT_SoVITS/pretrained_models/s2Gv3.pth",
        "cnhuhbert_base_path": "GPT_SoVITS/pretrained_models/chinese-hubert-base",
        "bert_base_path": "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
    },
    "v4": {
        "device": "cpu",
        "is_half": False,
        "version": "v4",
        "t2s_weights_path": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
        "vits_weights_path": "GPT_SoVITS/pretrained_models/gsv-v4-pretrained/s2Gv4.pth",
        "cnhuhbert_base_path": "GPT_SoVITS/pretrained_models/chinese-hubert-base",
        "bert_base_path": "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
    },
    "v2Pro": {
        "device": "cpu",
        "is_half": False,
        "version": "v2Pro",
        "t2s_weights_path": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
        "vits_weights_path": "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2Pro.pth",
        "cnhuhbert_base_path": "GPT_SoVITS/pretrained_models/chinese-hubert-base",
        "bert_base_path": "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
    },
    "v2ProPlus": {
        "device": "cpu",
        "is_half": False,
        "version": "v2ProPlus",
        "t2s_weights_path": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
        "vits_weights_path": "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2ProPlus.pth",
        "cnhuhbert_base_path": "GPT_SoVITS/pretrained_models/chinese-hubert-base",
        "bert_base_path": "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
    },
}

for version in V5_VERSIONS:
    default_configs[version] = dict(
        default_configs["v4"],
        version=version,
        vits_weights_path=f"GPT_SoVITS/pretrained_models/gsv-v5-pretrained/s2G{version}.pth",
    )


splits = {
    "，",
    "。",
    "？",
    "！",
    ",",
    ".",
    "?",
    "!",
    "~",
    ":",
    "：",
    "—",
    "…",
}

resample_transform_dict = {}

def load_sovits_new(sovits_path):
    f = open(sovits_path, "rb")
    meta = f.read(2)
    if meta != b"PK":
        data = b"PK" + f.read()
        bio = BytesIO()
        bio.write(data)
        bio.seek(0)
        return torch.load(bio, map_location="cpu", weights_only=False)
    return torch.load(sovits_path, map_location="cpu", weights_only=False)

def resample(audio_tensor, sr0, sr1, device):
    global resample_transform_dict
    key = "%s-%s-%s" % (sr0, sr1, str(device))
    if key not in resample_transform_dict:
        resample_transform_dict[key] = torchaudio.transforms.Resample(sr0, sr1).to(device)
    return resample_transform_dict[key](audio_tensor)

class ReferenceSpecConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    sampling_rate: int
    filter_length: int
    hop_length: int
    win_length: int
    is_v2pro: bool

def get_ref_spec(config: ReferenceSpecConfig, state, ref_audio_path):
    raw_audio, raw_sr = torchaudio.load(ref_audio_path)
    raw_audio = raw_audio.to(state.device).float()

    if raw_sr != config.sampling_rate:
        audio = raw_audio.to(state.device)
        if audio.shape[0] == 2:
            audio = audio.mean(0).unsqueeze(0)
        audio = resample(audio, raw_sr, config.sampling_rate, state.device)
    else:
        audio = raw_audio.to(state.device)
        if audio.shape[0] == 2:
            audio = audio.mean(0).unsqueeze(0)

    maxx = audio.abs().max()
    if maxx > 1:
        audio /= min(2, maxx)
    spec = spectrogram_torch(
        audio,
        config.filter_length,
        config.sampling_rate,
        config.hop_length,
        config.win_length,
        center=False,
    )
    if state.use_half_precision:
        spec = spec.half()
    if config.is_v2pro == True:
        audio = resample(audio, config.sampling_rate, 16000, state.device)
        if state.use_half_precision:
            audio = audio.half()
    else:
        audio = None
    return raw_audio, raw_sr, spec, audio

def to_batch(
        data: list,
        bert_features,
        prompt_phones,
        batch_size: int = 5,
        threshold: float = 0.75,
        split_bucket: bool = True,
        device: torch.device = torch.device("cpu"),
        precision: torch.dtype = torch.float32,
):
    _data: list = []
    index_and_len_list = []
    for idx, item in enumerate(data):
        norm_text_len = len(item["norm_text"])
        index_and_len_list.append([idx, norm_text_len])

    batch_index_list = []
    if split_bucket:
        index_and_len_list.sort(key=lambda x: x[1])
        index_and_len_list = np.array(index_and_len_list, dtype=np.int64)

        batch_index_list_len = 0
        pos = 0
        while pos < index_and_len_list.shape[0]:
            # batch_index_list.append(index_and_len_list[pos:min(pos+batch_size,len(index_and_len_list))])
            pos_end = min(pos + batch_size, index_and_len_list.shape[0])
            while pos < pos_end:
                batch = index_and_len_list[pos:pos_end, 1].astype(np.float32)
                score = batch[(pos_end - pos) // 2] / (batch.mean() + 1e-8)
                if (score >= threshold) or (pos_end - pos == 1):
                    batch_index = index_and_len_list[pos:pos_end, 0].tolist()
                    batch_index_list_len += len(batch_index)
                    batch_index_list.append(batch_index)
                    pos = pos_end
                    break
                pos_end = pos_end - 1

        assert batch_index_list_len == len(data)

    else:
        for i in range(len(data)):
            if i % batch_size == 0:
                batch_index_list.append([])
            batch_index_list[-1].append(i)

    for batch_idx, index_list in enumerate(batch_index_list):
        item_list = [data[idx] for idx in index_list]
        phones_list = []
        phones_len_list = []
        # bert_features_list = []
        all_phones_list = []
        all_phones_len_list = []
        all_bert_features_list = []
        norm_text_batch = []
        all_bert_max_len = 0
        all_phones_max_len = 0
        for item in item_list:
            all_bert_features = torch.cat([bert_features, item["bert_features"]], 1).to(
                dtype=precision, device=device
            )
            all_phones = torch.LongTensor(prompt_phones + item["phones"]).to(device)
            phones = torch.LongTensor(item["phones"]).to(device)
            # norm_text = prompt_data["norm_text"]+item["norm_text"]

            all_bert_max_len = max(all_bert_max_len, all_bert_features.shape[-1])
            all_phones_max_len = max(all_phones_max_len, all_phones.shape[-1])

            phones_list.append(phones)
            phones_len_list.append(phones.shape[-1])
            all_phones_list.append(all_phones)
            all_phones_len_list.append(all_phones.shape[-1])
            all_bert_features_list.append(all_bert_features)
            norm_text_batch.append(item["norm_text"])

        phones_batch = phones_list
        all_phones_batch = all_phones_list
        all_bert_features_batch = all_bert_features_list

        max_len = max(all_bert_max_len, all_phones_max_len)
        # phones_batch = self.batch_sequences(phones_list, axis=0, pad_value=0, max_length=max_len)
        #### 直接对phones和bert_features进行pad。（padding策略会影响T2S模型生成的结果，但不直接影响复读概率。影响复读概率的主要因素是mask的策略）
        # all_phones_batch = self.batch_sequences(all_phones_list, axis=0, pad_value=0, max_length=max_len)
        # all_bert_features_batch = all_bert_features_list
        # all_bert_features_batch = torch.zeros((len(all_bert_features_list), 1024, max_len), dtype=precision, device=device)
        # for idx, item in enumerate(all_bert_features_list):
        #     all_bert_features_batch[idx, :, : item.shape[-1]] = item

        # #### 先对phones进行embedding、对bert_features进行project，再pad到相同长度，（padding策略会影响T2S模型生成的结果，但不直接影响复读概率。影响复读概率的主要因素是mask的策略）
        # all_phones_list = [self.t2s_model.model.ar_text_embedding(item.to(self.t2s_model.device)) for item in all_phones_list]
        # all_phones_list = [F.pad(item,(0,0,0,max_len-item.shape[0]),value=0) for item in all_phones_list]
        # all_phones_batch = torch.stack(all_phones_list, dim=0)

        # all_bert_features_list = [self.t2s_model.model.bert_proj(item.to(self.t2s_model.device).transpose(0, 1)) for item in all_bert_features_list]
        # all_bert_features_list = [F.pad(item,(0,0,0,max_len-item.shape[0]), value=0) for item in all_bert_features_list]
        # all_bert_features_batch = torch.stack(all_bert_features_list, dim=0)

        batch = {
            "phones": phones_batch,
            "phones_len": torch.LongTensor(phones_len_list).to(device),
            "all_phones": all_phones_batch,
            "all_phones_len": torch.LongTensor(all_phones_len_list).to(device),
            "all_bert_features": all_bert_features_batch,
            "norm_text": norm_text_batch,
            "max_len": max_len,
        }
        _data.append(batch)

    return _data, batch_index_list

mel_fn = lambda x: mel_spectrogram_torch(
    x,
    **{
        "n_fft": 1024,
        "win_size": 1024,
        "hop_size": 256,
        "num_mels": 100,
        "sampling_rate": 24000,
        "fmin": 0,
        "fmax": None,
        "center": False,
    },
)

mel_fn_v4 = lambda x: mel_spectrogram_torch(
    x,
    **{
        "n_fft": 1280,
        "win_size": 1280,
        "hop_size": 320,
        "num_mels": 100,
        "sampling_rate": 32000,
        "fmin": 0,
        "fmax": None,
        "center": False,
    },
)

spec_min = -12
spec_max = 2

def norm_spec(x):
    return (x - spec_min) / (spec_max - spec_min) * 2 - 1

def denorm_spec(x):
    return (x + 1) / 2 * (spec_max - spec_min) + spec_min

def cumulative_semantic_tokens(
    chunks: Iterable[tuple[torch.Tensor | None, bool]],
) -> Iterator[tuple[torch.Tensor, bool]]:
    """Convert semantic token deltas into prefixes, preserving the end marker."""
    prefix = None
    for delta, is_final in chunks:
        if delta is not None and delta.numel():
            prefix = delta if prefix is None else torch.cat((prefix, delta), dim=-1)
        if prefix is not None:
            yield prefix, is_final


def sola_algorithm(
        audio_fragments: List[torch.Tensor],
        overlap_len: int,
        search_len:int= 320
):
    # overlap_len-=search_len

    dtype = audio_fragments[0].dtype

    for i in range(len(audio_fragments) - 1):
        f1 = audio_fragments[i].float()
        f2 = audio_fragments[i + 1].float()
        w1 = f1[-overlap_len:]
        w2 = f2[:overlap_len+search_len]
        # w2 = w2[-w2.shape[-1]//2:]
        # assert w1.shape == w2.shape
        corr_norm = F.conv1d(w2.view(1, 1, -1), w1.view(1, 1, -1)).view(-1)

        corr_den = F.conv1d(w2.view(1, 1, -1)**2, torch.ones_like(w1).view(1, 1, -1)).view(-1)+ 1e-8
        idx = (corr_norm/corr_den.sqrt()).argmax()

        print(f"seg_idx: {idx}")

        # idx = corr.argmax()
        f1_ = f1[: -overlap_len]
        audio_fragments[i] = f1_

        f2_ = f2[idx:]
        window = torch.hann_window((overlap_len) * 2, device=f1.device, dtype=f1.dtype)
        f2_[: overlap_len] = (
                window[: overlap_len] * f2_[: overlap_len]
                + window[overlap_len :] * f1[-overlap_len :]
        )

        # window = torch.sin(torch.arange((overlap_len - idx), device=f1.device) * np.pi / (overlap_len - idx))
        # f2_[: (overlap_len - idx)] = (
        #     window * f2_[: (overlap_len - idx)]
        #     + (1-window) * f1[-(overlap_len - idx) :]
        # )

        audio_fragments[i + 1] = f2_

    return torch.cat(audio_fragments, 0).to(dtype)

class VocoderInferenceConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    device: str
    prompt_semantic: torch.Tensor
    phones: list
    refer_spec: list[tuple[torch.Tensor, torch.Tensor | None]]
    precision: torch.dtype
    vits_model: SynthesizerTrnV3
    vocoder_configs: dict
    model_version: Literal["v3", "v4", "v5dev", "v5turbo"]
    raw_audio: torch.Tensor
    raw_sr: Any
    vocoder: Any

def prepare_vocoder_reference(config: VocoderInferenceConfig):
    prompt_semantic_tokens = config.prompt_semantic.unsqueeze(0).unsqueeze(0).to(config.device)
    prompt_phones = torch.LongTensor(config.phones).unsqueeze(0).to(config.device)
    raw_entry = config.refer_spec[0]
    if isinstance(raw_entry, tuple):
        raw_entry = raw_entry[0]
    refer_audio_spec = raw_entry.to(dtype=config.precision, device=config.device)

    fea_ref, ge = config.vits_model.decode_encp(prompt_semantic_tokens, prompt_phones, refer_audio_spec)
    ref_audio: torch.Tensor = config.raw_audio
    ref_sr = config.raw_sr
    ref_audio = ref_audio.to(config.device).float()
    if ref_audio.shape[0] == 2:
        ref_audio = ref_audio.mean(0).unsqueeze(0)

    # tgt_sr = config.vocoder_configs["sr"]
    tgt_sr = 24000 if config.model_version == "v3" else 32000
    if ref_sr != tgt_sr:
        ref_audio = resample(ref_audio, ref_sr, tgt_sr, config.device)

    mel2 = mel_fn(ref_audio) if config.model_version == "v3" else mel_fn_v4(ref_audio)
    mel2 = norm_spec(mel2)
    T_min = min(mel2.shape[2], fea_ref.shape[2])
    return refer_audio_spec, fea_ref[..., :T_min], ge, mel2[..., :T_min]


def using_vocoder_synthesis(
    config: VocoderInferenceConfig,
    semantic_tokens: torch.Tensor,
    phones: torch.Tensor,
    speed: float = 1.0,
    sample_steps: int = 32,
    cfg_rate: float | None = None,
):
    refer_audio_spec, fea_ref, ge, mel2 = prepare_vocoder_reference(config)
    fea_todo, _ = config.vits_model.decode_encp(semantic_tokens, phones, refer_audio_spec, ge, speed)
    if config.model_version in V5_VERSIONS:
        mel = synthesize_v5_mel(
            config.vits_model, fea_ref, fea_todo, mel2.to(config.precision), sample_steps, cfg_rate,
        )
        return config.vocoder(denorm_spec(mel).to(config.precision))[0, 0]

    T_min = mel2.shape[-1]
    T_ref = config.vocoder_configs["T_ref"]
    T_chunk = config.vocoder_configs["T_chunk"]
    if T_min > T_ref:
        mel2 = mel2[:, :, -T_ref:]
        fea_ref = fea_ref[:, :, -T_ref:]
        T_min = T_ref
    chunk_len = T_chunk - T_min

    mel2 = mel2.to(config.precision)

    cfm_resss = []
    idx = 0
    while 1:
        fea_todo_chunk = fea_todo[:, :, idx : idx + chunk_len]
        if fea_todo_chunk.shape[-1] == 0:
            break
        idx += chunk_len
        fea = torch.cat([fea_ref, fea_todo_chunk], 2).transpose(2, 1)

        cfm_res = config.vits_model.cfm.inference(
            fea, torch.LongTensor([fea.size(1)]).to(fea.device), mel2, sample_steps, inference_cfg_rate=0
        )
        cfm_res = cfm_res[:, :, mel2.shape[2] :]

        mel2 = cfm_res[:, :, -T_min:]
        fea_ref = fea_todo_chunk[:, :, -T_min:]

        cfm_resss.append(cfm_res)
    cfm_res = torch.cat(cfm_resss, 2)
    cfm_res = denorm_spec(cfm_res)

    with torch.inference_mode():
        wav_gen = config.vocoder(cfm_res)
        audio = wav_gen[0][0]  # .cpu().detach().numpy()

    return audio

def using_vocoder_synthesis_batched_infer(
        config: VocoderInferenceConfig, 
        idx_list: List[int],
        semantic_tokens_list: List[torch.Tensor],
        batch_phones: List[torch.Tensor],
        speed: float = 1.0,
        sample_steps: int = 32,
) -> List[torch.Tensor]:
    prompt_semantic_tokens = config.prompt_semantic.unsqueeze(0).unsqueeze(0).to(config.device)
    prompt_phones = torch.LongTensor(config.phones).unsqueeze(0).to(config.device)
    raw_entry = config.refer_spec[0]
    if isinstance(raw_entry, tuple):
        raw_entry = raw_entry[0]
    refer_audio_spec = raw_entry.to(dtype=config.precision, device=config.device)

    fea_ref, ge = config.vits_model.decode_encp(prompt_semantic_tokens, prompt_phones, refer_audio_spec)
    ref_audio: torch.Tensor = config.raw_audio
    ref_sr = config.raw_sr
    ref_audio = ref_audio.to(config.device).float()
    if ref_audio.shape[0] == 2:
        ref_audio = ref_audio.mean(0).unsqueeze(0)

    # tgt_sr = config.vocoder_configs["sr"]
    tgt_sr = 24000 if config.model_version == "v3" else 32000
    if ref_sr != tgt_sr:
        ref_audio = resample(ref_audio, ref_sr, tgt_sr, config.device)

    mel2 = mel_fn(ref_audio) if config.model_version == "v3" else mel_fn_v4(ref_audio)
    mel2 = norm_spec(mel2)
    T_min = min(mel2.shape[2], fea_ref.shape[2])
    mel2 = mel2[:, :, :T_min]
    fea_ref = fea_ref[:, :, :T_min]
    T_ref = config.vocoder_configs["T_ref"]
    T_chunk = config.vocoder_configs["T_chunk"]
    if T_min > T_ref:
        mel2 = mel2[:, :, -T_ref:]
        fea_ref = fea_ref[:, :, -T_ref:]
        T_min = T_ref
    chunk_len = T_chunk - T_min

    mel2 = mel2.to(config.precision)

    # #### batched inference
    overlapped_len = config.vocoder_configs["overlapped_len"]
    feat_chunks = []
    feat_lens = []
    feat_list = []

    for i, idx in enumerate(idx_list):
        phones = batch_phones[i].unsqueeze(0).to(config.device)
        semantic_tokens = (
            semantic_tokens_list[i][-idx:].unsqueeze(0).unsqueeze(0)
        )  # .unsqueeze(0)#mq要多unsqueeze一次
        feat, _ = config.vits_model.decode_encp(semantic_tokens, phones, refer_audio_spec, ge, speed)
        feat_list.append(feat)
        feat_lens.append(feat.shape[2])

    feats = torch.cat(feat_list, 2)
    feats_padded = F.pad(feats, (overlapped_len, 0), "constant", 0)
    pos = 0
    padding_len = 0
    while True:
        if pos == 0:
            chunk = feats_padded[:, :, pos : pos + chunk_len]
        else:
            pos = pos - overlapped_len
            chunk = feats_padded[:, :, pos : pos + chunk_len]
        pos += chunk_len
        if chunk.shape[-1] == 0:
            break

        # padding for the last chunk
        padding_len = chunk_len - chunk.shape[2]
        if padding_len != 0:
            chunk = F.pad(chunk, (0, padding_len), "constant", 0)
        feat_chunks.append(chunk)

    feat_chunks = torch.cat(feat_chunks, 0)
    bs = feat_chunks.shape[0]
    fea_ref = fea_ref.repeat(bs, 1, 1)
    fea = torch.cat([fea_ref, feat_chunks], 2).transpose(2, 1)
    pred_spec = config.vits_model.cfm.inference(
        fea, torch.LongTensor([fea.size(1)]).to(fea.device), mel2, sample_steps, inference_cfg_rate=0
    )
    pred_spec = pred_spec[:, :, -chunk_len:]
    dd = pred_spec.shape[1]
    pred_spec = pred_spec.permute(1, 0, 2).contiguous().view(dd, -1).unsqueeze(0)
    # pred_spec = pred_spec[..., :-padding_len]

    pred_spec = denorm_spec(pred_spec)

    with torch.no_grad():
        wav_gen = config.vocoder(pred_spec)
        audio = wav_gen[0][0]  # .cpu().detach().numpy()

    audio_fragments = []
    upsample_rate = config.vocoder_configs["upsample_rate"]
    pos = 0

    while pos < audio.shape[-1]:
        audio_fragment = audio[pos : pos + chunk_len * upsample_rate]
        audio_fragments.append(audio_fragment)
        pos += chunk_len * upsample_rate

    audio = sola_algorithm(audio_fragments, overlapped_len * upsample_rate)
    if padding_len > 0:
        audio = audio[overlapped_len * upsample_rate : -padding_len * upsample_rate]
    else:
        audio = audio[overlapped_len * upsample_rate :]

    audio_fragments = []
    for feat_len in feat_lens:
        audio_fragment = audio[: feat_len * upsample_rate]
        audio_fragments.append(audio_fragment)
        audio = audio[feat_len * upsample_rate :]

    return audio_fragments

class PostProcessAudioConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    sampling_rate: int
    precision: torch.dtype
    device: str
    sr_model: Optional[AP_BWE]

def recovery_order(data: list, batch_index_list: list) -> list:
    """
    Recovery the order of the audio according to the batch_index_list.

    Args:
        data (List[list(torch.Tensor)]): the out of order audio .
        batch_index_list (List[list[int]]): the batch index list.

    Returns:
        list (List[torch.Tensor]): the data in the original order.
    """
    length = len(sum(batch_index_list, []))
    _data = [None] * length
    for i, index_list in enumerate(batch_index_list):
        for j, index in enumerate(index_list):
            _data[index] = data[i][j]
    return _data

def audio_postprocess(
        config: PostProcessAudioConfig,
        audio: List[torch.Tensor],
        sr: int,
        batch_index_list: list = None,
        speed_factor: float = 1.0,
        split_bucket: bool = True,
        fragment_interval: float = 0.3,
        super_sampling: bool = False,
) -> Tuple[int, np.ndarray]:
    if fragment_interval>0:
        zero_wav = torch.zeros(
            int(config.sampling_rate * fragment_interval), dtype=config.precision, device=config.device
        )

    for i, batch in enumerate(audio):
        for j, audio_fragment in enumerate(batch):
            max_audio = torch.abs(audio_fragment).max()  # 简单防止16bit爆音
            if max_audio > 1:
                audio_fragment /= max_audio
            audio_fragment: torch.Tensor = torch.cat([audio_fragment, zero_wav], dim=0) if fragment_interval>0 else audio_fragment
            audio[i][j] = audio_fragment

    if split_bucket:
        audio = recovery_order(audio, batch_index_list)
    else:
        # audio = [item for batch in audio for item in batch]
        audio = sum(audio, [])

    audio = torch.cat(audio, dim=0)

    if super_sampling:
        t1 = time.perf_counter()
        if config.sr_model is not None:
            audio, sr = config.sr_model(audio.unsqueeze(0), sr)
            max_audio = np.abs(audio).max()
            if max_audio > 1:
                audio /= max_audio
            audio = (audio * 32768).astype(np.int16)
        else:
            audio = audio.cpu().numpy()
            audio = (audio * 32768).astype(np.int16)
        t2 = time.perf_counter()
    else:
        audio = audio.cpu().numpy()
        audio = (audio * 32768).astype(np.int16)


    # try:
    #     if speed_factor != 1.0:
    #         audio = speed_change(audio, speed=speed_factor, sr=int(sr))
    # except Exception as e:
    #     print(f"Failed to change speed of audio: \n{e}")

    return sr, audio

class DictToAttrRecursive(dict):
    def __init__(self, input_dict):
        super().__init__(input_dict)
        for key, value in input_dict.items():
            if isinstance(value, dict):
                value = DictToAttrRecursive(value)
            self[key] = value
            setattr(self, key, value)

    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError:
            raise AttributeError(f"Attribute {item} not found")

    def __setattr__(self, key, value):
        if isinstance(value, dict):
            value = DictToAttrRecursive(value)
        super(DictToAttrRecursive, self).__setitem__(key, value)
        super().__setattr__(key, value)

    def __delattr__(self, item):
        try:
            del self[item]
        except KeyError:
            raise AttributeError(f"Attribute {item} not found")

def clear_cache(device: str):
    try:
        gc.collect()  # 触发gc的垃圾回收。避免内存一直增长。
        if "cuda" in str(device):
            torch.cuda.empty_cache()
        elif str(device) == "mps":
            torch.mps.empty_cache()
    except:
        pass
