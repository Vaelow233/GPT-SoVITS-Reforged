import asyncio
import math
import os
import random
import sys
import threading
import uuid
from asyncio import QueueFull
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import librosa
import numpy
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from starlette.datastructures import State
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForMaskedLM

from AR.models.t2s_lightning_module import Text2SemanticLightningModule
from BigVGAN.bigvgan import BigVGAN
from TTS_infer_pack.TextPreprocessor import TextPreprocessor
from TTS_infer_pack.streaming import stream_v5_windows
from feature_extractor.cnhubert import CNHubert
from module.models import SynthesizerTrnV3, SynthesizerTrn, Generator
from process_ckpt import get_sovits_version_from_path_fast
from sv import SV
from tools.api_v3.models import *
from tools.api_v3.utils import *


class Inference(BaseModel):
    request: InferenceRequest
    model: Model
    reference_audio: ReferenceAudio
    status: InferenceStatus
    finished_at: float | None = None
    paths: list[str] = []

inferences: dict[str, Inference] = {}

class InferenceResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    sr: int
    audio: numpy.ndarray

inference_result: dict[str, list[InferenceResult]] = {}

MAX_INFLIGHT = 20

executor = ThreadPoolExecutor(max_workers=1)
slots = threading.BoundedSemaphore(MAX_INFLIGHT)

lock = threading.Lock()
result_lock = threading.Lock()

now_dir = os.getcwd()
sys.path.append(now_dir)

RESULT_TTL = 30 * 60
TERMINAL_STATES = {"completed", "failed", "interrupted", "timeout"}

def failed_with_message(inference_id: str, message: str):
    with lock:
        inferences[inference_id].status.status = "failed"
        inferences[inference_id].status.error = message


def _append_audio(inference_id: str, sr: int, audio: np.ndarray):
    with lock, result_lock:
        inference_result[inference_id].append(InferenceResult(sr=sr, audio=audio))
        inferences[inference_id].status.chunks += 1


@torch.no_grad
def _infer_impl(state: State, inference_id: str):
    with lock:
        request = inferences[inference_id].request
        model = inferences[inference_id].model
        reference_audio = inferences[inference_id].reference_audio
        inferences[inference_id].status.status = "running"
    with result_lock:
        inference_result[inference_id] = []
    t2s_model = vits_model = None
    try:
        text = request.text
        text_lang = request.text_language
        ref_audio_path = reference_audio.source.content
        aux_ref_audio_paths = reference_audio.auxiliary
        prompt_text = reference_audio.text
        prompt_lang = reference_audio.language
        top_k = request.parameters.top_k
        top_p = request.parameters.top_p
        temperature = request.parameters.temperature
        text_split_method = request.parameters.text_split_method
        batch_size = request.parameters.batch_size
        batch_threshold = request.parameters.batch_threshold
        speed_factor = request.parameters.speed_factor
        split_bucket = request.parameters.split_bucket
        return_fragment = False
        fragment_interval = request.parameters.fragment_interval
        seed = request.parameters.seed if request.parameters.seed != -1 else random.randint(0, 2**32 - 1)
        parallel_infer = request.parameters.parallel_infer
        repetition_penalty = request.parameters.repetition_penalty
        sample_steps = request.parameters.sample_steps
        cfg_rate = request.parameters.cfg_rate
        super_sampling = request.parameters.super_sampling
        streaming_mode = request.streaming
        overlap_length = request.parameters.overlap_length
        min_chunk_length = request.parameters.min_chunk_length
        fixed_length_chunk = False
        chunk_split_threshold = 0.0
        is_v5 = model.version in V5_VERSIONS

        ######## 1. Check parameters [79-101] ########
        if streaming_mode and model.version in {"v3", "v4"}:
            failed_with_message(inference_id, "SoVITS model with version v3 or v4 doesn't support streaming mode")
            return

        if is_v5 and any(aux_ref_audio_paths):
            raise ValueError("V5 supports one reference audio; remove auxiliary references")

        if streaming_mode and parallel_infer:
            failed_with_message(inference_id, "Streaming mode cannot be enabled when inferring parallel")
            return

        if streaming_mode and batch_size != 1:
            failed_with_message(inference_id, "When using streaming mode, batch size can only be 1")
            return

        if return_fragment and streaming_mode:
            failed_with_message(inference_id, "Returning fragment cannot be enabled when using streaming mode")
            return

        if (return_fragment or streaming_mode) and split_bucket:
            failed_with_message(inference_id, "Returning fragment and streaming mode are BOTH not supported splitting bucket")
            return

        if split_bucket and speed_factor != 1:
            failed_with_message(inference_id, "Speaking speed cannot be changed when using splitting bucket")
            return

        if parallel_infer and model.version in vocoder_models and split_bucket:
            failed_with_message(inference_id, f"{model.version} does not support splitting buckets with parallel inference")
            return

        if not os.path.exists(ref_audio_path):
            raise ValueError(f"{ref_audio_path} not exists")

        ######## 2. Initialize models [105-276] ########

        precision: torch.dtype = torch.float16 if state.use_half_precision else torch.float32

        ######## 2.1. Initialize SR weights ########
        sr_model: Optional[AP_BWE] = None
        if super_sampling and model.version == "v3":
            try:
                sr_model: AP_BWE = AP_BWE(state.device, DictToAttrRecursive)
            except:
                failed_with_message(inference_id, "Super sampling doesn't support when SR weights doesn't exist!")
                return
        elif super_sampling:
            failed_with_message(inference_id, "Super sampling only supports model version v3!")
            return

        ######## 2.1. Initialize Text2Semantic weights [105-122] ########
        # print(f"Loading Text2Semantic weights from {weights_path}")
        # self.configs.t2s_weights_path = weights_path
        # self.configs.save_configs()
        # self.configs.hz = 50
        dict_s1 = torch.load(model.t2s_weights_path, map_location=state.device, weights_only=False)
        config = dict_s1["config"]
        max_sec = config["data"]["max_sec"]
        t2s_model = Text2SemanticLightningModule(config, "****", is_train=False)
        t2s_model.load_state_dict(dict_s1["weight"])
        t2s_model = t2s_model.to(state.device)
        t2s_model = t2s_model.eval()
        if state.use_half_precision:
            t2s_model = t2s_model.half()
        codebook = t2s_model.model.ar_audio_embedding.weight.clone()
        mute_emb = codebook[mute_tokens[model.version]].unsqueeze(0)
        sim_matrix = F.cosine_similarity(mute_emb.float(), codebook.float(), dim=-1)
        mute_emb_sim_matrix = sim_matrix

        ######## 2.2 Initialize VITS weights [125-261] ########
        # self.configs.vits_weights_path = weights_path
        version, model_version, if_lora_v3 = get_sovits_version_from_path_fast(model.vits_weights_path)
        is_v2pro = model_version in {"v2Pro", "v2ProPlus"}

        if model.version != model_version:
            failed_with_message(inference_id, "Unmatched VITS model version: expected = " + model.version + ", actual = " + model_version)
            return

        if is_v2pro:
            # Initialize SV model
            sv_model = SV(state.device, state.use_half_precision)
        path_sovits = default_configs[model_version]["vits_weights_path"]

        if if_lora_v3 == True and os.path.exists(path_sovits) == False:
            failed_with_message(inference_id, "Missing SoVITS " + model.version + " pretrained models in " + path_sovits)
            return

        # dict_s2 = torch.load(weights_path, map_location=state.device,weights_only=False)
        dict_s2 = load_sovits_new(model.vits_weights_path)
        hps = dict_s2["config"]
        hps["model"]["semantic_frame_rate"] = "25hz"
        if "enc_p.text_embedding.weight" not in dict_s2["weight"]:
            hps["model"]["version"] = "v2"  # v3model,v2sybomls
        elif dict_s2["weight"]["enc_p.text_embedding.weight"].shape[0] == 322:
            hps["model"]["version"] = "v1"
        else:
            hps["model"]["version"] = "v2"
        version = hps["model"]["version"]
        if model_version not in vocoder_models:
            if "Pro" not in model_version:
                model_version = version
            else:
                hps["model"]["version"] = model_version
        else:
            hps["model"]["version"] = model_version

        filter_length = hps["data"]["filter_length"]
        segment_size = hps["train"]["segment_size"]
        sampling_rate = hps["data"]["sampling_rate"]
        hop_length = hps["data"]["hop_length"]
        win_length = hps["data"]["win_length"]
        n_speakers = hps["data"]["n_speakers"]
        semantic_frame_rate = hps["model"]["semantic_frame_rate"]
        kwargs = hps["model"]
        # print(f"self.configs.sampling_rate:{self.configs.sampling_rate}")

        # print(f"model_version:{model_version}")
        # print(f'hps["model"]["version"]:{hps["model"]["version"]}')
        if model_version not in vocoder_models:
            vits_model = SynthesizerTrn(
                filter_length // 2 + 1,
                segment_size // hop_length,
                n_speakers=n_speakers,
                **kwargs,
                )
        else:
            kwargs["version"] = model_version
            vits_model = SynthesizerTrnV3(
                filter_length // 2 + 1,
                segment_size // hop_length,
                n_speakers=n_speakers,
                **kwargs,
                )

            # Init vocoder
            vocoder_configs = {}
            vocoder = None
            if model_version == "v3":
                vocoder = BigVGAN.from_pretrained(
                    "%s/GPT_SoVITS/pretrained_models/models--nvidia--bigvgan_v2_24khz_100band_256x" % (now_dir,),
                    )
                # remove weight norm in the model and set to eval mode
                vocoder.remove_weight_norm()

                vocoder_configs["sr"] = 24000
                vocoder_configs["T_ref"] = 468
                vocoder_configs["T_chunk"] = 934
                vocoder_configs["upsample_rate"] = 256
                vocoder_configs["overlapped_len"] = 12

            elif model_version == "v4" or is_v5:
                vocoder = Generator(
                    initial_channel=100,
                    resblock="1",
                    resblock_kernel_sizes=[3, 7, 11],
                    resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
                    upsample_rates=[10, 6, 2, 2, 2],
                    upsample_initial_channel=512,
                    upsample_kernel_sizes=[20, 12, 4, 4, 4],
                    gin_channels=0,
                    is_bias=True,
                )
                vocoder.remove_weight_norm()
                vocoder_version = "v5" if is_v5 else "v4"
                vocoder_path = f"{now_dir}/GPT_SoVITS/pretrained_models/gsv-{vocoder_version}-pretrained/vocoder.pth"
                if not os.path.isfile(vocoder_path):
                    raise FileNotFoundError(f"Missing {model_version} vocoder weights: {vocoder_path}")
                state_dict_g = torch.load(
                    vocoder_path,
                    map_location="cpu",
                    weights_only=False,
                    )
                print("loading vocoder", vocoder.load_state_dict(state_dict_g))

                vocoder_configs["sr"] = 48000
                vocoder_configs["T_ref"] = 500
                vocoder_configs["T_chunk"] = 1000
                vocoder_configs["upsample_rate"] = 480
                vocoder_configs["overlapped_len"] = 12

            vocoder = vocoder.eval()
            if state.use_half_precision:
                vocoder = vocoder.half().to(state.device)
            else:
                vocoder = vocoder.to(state.device)
            if "pretrained" not in model.vits_weights_path and hasattr(vits_model, "enc_q"):
                del vits_model.enc_q

        if if_lora_v3 == False:
            print(
                f"Loading VITS weights from {model.vits_weights_path}. {vits_model.load_state_dict(dict_s2['weight'], strict=False)}"
            )
        else:
            print(
                f"Loading VITS pretrained weights from {model.vits_weights_path}. {vits_model.load_state_dict(load_sovits_new(path_sovits)['weight'], strict=False)}"
            )
            lora_rank = dict_s2["lora_rank"]
            lora_config = LoraConfig(
                target_modules=["to_k", "to_q", "to_v", "to_out.0"],
                r=lora_rank,
                lora_alpha=lora_rank,
                init_lora_weights=True,
            )
            vits_model.cfm = get_peft_model(vits_model.cfm, lora_config)
            print(
                f"Loading LoRA weights from {model.vits_weights_path}. {vits_model.load_state_dict(dict_s2['weight'], strict=False)}"
            )

            vits_model.cfm = vits_model.cfm.merge_and_unload()

        vits_model = vits_model.to(state.device)
        vits_model = vits_model.eval()

        if state.use_half_precision:
            vits_model = vits_model.half()

        ######## 2.3 Load BERT weights [264-269] ########
        bert_tokenizer = AutoTokenizer.from_pretrained(model.bert_base_path)
        bert_model = AutoModelForMaskedLM.from_pretrained(model.bert_base_path)
        bert_model = bert_model.eval()
        bert_model = bert_model.to(state.device)
        if state.use_half_precision:
            bert_model = bert_model.half()

        ######## 2.4 Load CNHuBERT weights [272-276] ########
        cnhuhbert_model = CNHubert(model.cnhuhbert_base_path)
        cnhuhbert_model = cnhuhbert_model.eval()
        cnhuhbert_model = cnhuhbert_model.to(state.device)
        if state.use_half_precision:
            cnhuhbert_model = cnhuhbert_model.half()

        ######## 2.5 Load Text Pre-Processor ########
        text_preprocessor = TextPreprocessor(
            bert_model, bert_tokenizer, state.device
        )

        ######## 3. Apply seed [279-290] ########
        os.environ["PYTHONHASHSEED"] = str(seed)
        random.seed(seed)
        numpy.random.seed(seed)
        torch.manual_seed(seed)
        try:
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
        except:
            pass

        use_vocoder = model_version in vocoder_models

        ######## 4. Infer ########
        if parallel_infer and not streaming_mode:
            t2s_model.model.infer_panel = t2s_model.model.infer_panel_batch_infer
        elif streaming_mode:
            t2s_model.model.infer_panel = t2s_model.model.infer_panel_naive
        else:
            t2s_model.model.infer_panel = t2s_model.model.infer_panel_naive_batched


        # if split_bucket and speed_factor == 1.0 and not (use_vocoder and parallel_infer):
        #     print(i18n("分桶处理模式已开启"))
        # else:
        #     print(i18n("分桶处理模式已关闭"))

        # if fragment_interval < 0.01:
        #     fragment_interval = 0.01
        #     print(i18n("分段间隔过小，已自动设置为0.01"))

        ######## 4.1 Set reference audio and prepare for pre-processing reference text #########
        t0 = time.perf_counter()
        zero_wav = np.zeros(
            int(sampling_rate * 0.3),
            dtype=np.float16 if state.use_half_precision else np.float32,
        )
        with torch.no_grad():
            wav16k, sr = librosa.load(ref_audio_path, sr=16000)
            if wav16k.shape[0] > 160000 or wav16k.shape[0] < 48000:
                failed_with_message(inference_id, "The duration of the reference audio should be within 3 to 10 seconds")
                return
            wav16k = torch.from_numpy(wav16k)
            zero_wav_torch = torch.from_numpy(zero_wav)
            wav16k = wav16k.to(state.device)
            zero_wav_torch = zero_wav_torch.to(state.device)
            if state.use_half_precision:
                wav16k = wav16k.half()
                zero_wav_torch = zero_wav_torch.half()

            wav16k = torch.cat([wav16k, zero_wav_torch])
            hubert_feature = cnhuhbert_model.model(wav16k.unsqueeze(0))["last_hidden_state"].transpose(
                1, 2
            )  # .float()
            codes = vits_model.extract_latent(hubert_feature)

            prompt_semantic = codes[0, 0].to(state.device)
            # self.prompt_cache["prompt_semantic"] = prompt_semantic

        config = ReferenceSpecConfig(sampling_rate=sampling_rate, filter_length=filter_length, hop_length=hop_length, win_length=win_length, is_v2pro=is_v2pro)

        raw_audio, raw_sr, spec, audio = get_ref_spec(config, state, ref_audio_path)
        refer_spec = [[spec, audio]]

        refer_spec = [refer_spec[0]]
        for path in aux_ref_audio_paths:
            if path in [None, ""]:
                continue
            if not os.path.exists(path):
                failed_with_message(inference_id, "One of the auxiliary reference audio paths isn't exists: " + path)
                return
            aux_raw_audio, aux_raw_sr, aux_spec, aux_audio = get_ref_spec(config, state, path)
            refer_spec.append([aux_spec, aux_audio])

        prompt_text = prompt_text.strip("\n")
        if prompt_text[-1] not in splits:
            prompt_text += "。" if prompt_lang != "en" else "."
        # print(i18n("实际输入的参考文本:"), prompt_text)
        reference_phones, reference_bert_features, norm_text = text_preprocessor.segment_and_extract_feature_for_text(
            prompt_text, prompt_lang, model.version
        )

        vocoder_config = None
        if use_vocoder:
            vocoder_config = VocoderInferenceConfig(
                device=state.device,
                prompt_semantic=prompt_semantic,
                phones=reference_phones,
                refer_spec=refer_spec,
                precision=precision,
                vits_model=vits_model,
                vocoder_configs=vocoder_configs,
                model_version=model_version,
                raw_audio=raw_audio,
                raw_sr=raw_sr,
                vocoder=vocoder,
            )

        if is_v5 and streaming_mode:
            spec, features, style, mel = prepare_vocoder_reference(vocoder_config)
            # The upstream window decoder reads the prepared reference from slots 3–6.
            v5_reference = (None, None, None, spec, features, style, mel.to(precision))
            v5_stream_options = {
                "streaming_chunk_seconds": request.parameters.streaming_chunk_seconds,
                "streaming_lookahead_seconds": 0.12,
                "streaming_overlap_seconds": 0.04,
                "gpt_streaming_lookahead_seconds": 0.5,
                "speed_factor": speed_factor,
                "sample_steps": sample_steps,
                "cfg_rate": cfg_rate if cfg_rate is not None else (1.3 if model_version == "v5dev" else 0.0),
            }

        ######## 4.2 Pre-process text ########
        t1 = time.perf_counter()
        data: list = None
        if not (return_fragment or streaming_mode):
            data = text_preprocessor.preprocess(text, text_lang, text_split_method, model.version)
            if not data:
                raise ValueError("No synthesizable text remains after preprocessing")

            batch_index_list: list = None
            data, batch_index_list = to_batch(
                data,
                prompt_phones=reference_phones,
                bert_features=reference_bert_features,
                batch_size=batch_size,
                threshold=batch_threshold,
                split_bucket=split_bucket,
                device=state.device,
                precision=precision,
            )
        else:
            # print(f"############ {i18n('切分文本')} ############")
            texts = text_preprocessor.pre_seg_text(text, text_lang, text_split_method)
            if not texts:
                raise ValueError("No synthesizable text remains after preprocessing")
            data = []
            for i in range(len(texts)):
                if i % batch_size == 0:
                    data.append([])
                data[-1].append(texts[i])

            def make_batch(batch_texts):
                batch_data = []
                # print(f"############ {i18n('提取文本Bert特征')} ############")
                for text in tqdm(batch_texts):
                    phones, bert_features, norm_text = text_preprocessor.segment_and_extract_feature_for_text(
                        text, text_lang, model.version
                    )
                    if phones is None:
                        continue
                    res = {
                        "phones": phones,
                        "bert_features": bert_features,
                        "norm_text": norm_text,
                    }
                    batch_data.append(res)
                if len(batch_data) == 0:
                    return None
                batch, _ = to_batch(
                    batch_data,
                    prompt_phones=reference_phones,
                    bert_features=reference_bert_features,
                    batch_size=batch_size,
                    threshold=batch_threshold,
                    split_bucket=False,
                    device=state.device,
                    precision=precision,
                )
                return batch[0]

        t2 = time.perf_counter()
        ######## 4.3 Infer ########
        t_34 = 0.0
        t_45 = 0.0
        audio = []
        is_first_package = True
        output_sr = sampling_rate if not use_vocoder else vocoder_configs["sr"]
        for item in data:
            t3 = time.perf_counter()
            if return_fragment or streaming_mode:
                item = make_batch(item)
                if item is None:
                    continue

            batch_phones: List[torch.LongTensor] = item["phones"]
            # batch_phones:torch.LongTensor = item["phones"]
            batch_phones_len: torch.LongTensor = item["phones_len"]
            all_phoneme_ids: torch.LongTensor = item["all_phones"]
            all_phoneme_lens: torch.LongTensor = item["all_phones_len"]
            all_bert_features: torch.LongTensor = item["all_bert_features"]
            norm_text: str = item["norm_text"]
            max_len = item["max_len"]

            prompt = (prompt_semantic.expand(len(all_phoneme_ids), -1).to(state.device))

            refer_audio_spec = []

            sv_emb = [] if is_v2pro else None
            for spec, audio_tensor in refer_spec:
                spec = spec.to(dtype=precision, device=state.device)
                refer_audio_spec.append(spec)
                if is_v2pro:
                    sv_emb.append(sv_model.compute_embedding3(audio_tensor))

            if not streaming_mode:
                ########## Branch 4.3.1: Not using streaming mode ###########
                pred_semantic_list, idx_list = t2s_model.model.infer_panel(
                    all_phoneme_ids,
                    all_phoneme_lens,
                    prompt,
                    all_bert_features,
                    # prompt_phone_len=ph_offset,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                    early_stop_num=50 * max_sec,
                    max_len=max_len,
                    repetition_penalty=repetition_penalty,
                )
                t4 = time.perf_counter()
                t_34 += t4 - t3


                batch_audio_fragment = []

                # ## vits并行推理 method 1
                # pred_semantic_list = [item[-idx:] for item, idx in zip(pred_semantic_list, idx_list)]
                # pred_semantic_len = torch.LongTensor([item.shape[0] for item in pred_semantic_list]).to(state.device)
                # pred_semantic = self.batch_sequences(pred_semantic_list, axis=0, pad_value=0).unsqueeze(0)
                # max_len = 0
                # for i in range(0, len(batch_phones)):
                #     max_len = max(max_len, batch_phones[i].shape[-1])
                # batch_phones = self.batch_sequences(batch_phones, axis=0, pad_value=0, max_length=max_len)
                # batch_phones = batch_phones.to(state.device)
                # batch_audio_fragment = (self.vits_model.batched_decode(
                #         pred_semantic, pred_semantic_len, batch_phones, batch_phones_len,refer_audio_spec
                #     ))
                # print(f"############ {i18n('合成音频')} ############")
                if not use_vocoder:
                    ########## Branch 4.3.1.1: Decode audio directly ##########
                    if speed_factor == 1.0:
                        ########## Branch 4.3.1.1.1: The speaking speed keeps unchanged (1.0) ##########
                        # print(f"{i18n('并行合成中')}...")
                        # ## vits并行推理 method 2
                        pred_semantic_list = [item[-idx:] for item, idx in zip(pred_semantic_list, idx_list)]
                        upsample_rate = math.prod(vits_model.upsample_rates)
                        audio_frag_idx = [
                            pred_semantic_list[i].shape[0] * 2 * upsample_rate
                            for i in range(0, len(pred_semantic_list))
                        ]
                        audio_frag_end_idx = [sum(audio_frag_idx[: i + 1]) for i in range(0, len(audio_frag_idx))]
                        all_pred_semantic = (
                            torch.cat(pred_semantic_list).unsqueeze(0).unsqueeze(0).to(state.device)
                        )
                        _batch_phones = torch.cat(batch_phones).unsqueeze(0).to(state.device)

                        _batch_audio_fragment = vits_model.decode(
                            all_pred_semantic, _batch_phones, refer_audio_spec, speed=speed_factor, sv_emb=sv_emb
                        ).detach()[0, 0, :]

                        audio_frag_end_idx.insert(0, 0)
                        batch_audio_fragment = [
                            _batch_audio_fragment[audio_frag_end_idx[i - 1] : audio_frag_end_idx[i]]
                            for i in range(1, len(audio_frag_end_idx))
                        ]
                    else:
                        ########## Branch 4.3.1.1.2: The speaking speed changed ##########
                        # ## vits串行推理
                        for i, idx in enumerate(tqdm(idx_list)):
                            phones = batch_phones[i].unsqueeze(0).to(state.device)
                            _pred_semantic = (
                                pred_semantic_list[i][-idx:].unsqueeze(0).unsqueeze(0)
                            )  # .unsqueeze(0)#mq要多unsqueeze一次
                            audio_fragment = vits_model.decode(
                                _pred_semantic, phones, refer_audio_spec, speed=speed_factor, sv_emb=sv_emb
                            ).detach()[0, 0, :]
                            batch_audio_fragment.append(audio_fragment)  ###试试重建不带上prompt部分
                else:
                    ########## Branch 4.3.1.2: Decode mel features and synthesize with the vocoder ##########
                    if parallel_infer and not is_v5:
                        ########## Branch 4.3.1.2.1 Infer parallel ##########
                        # print(f"{i18n('并行合成中')}...")
                        audio_fragments = using_vocoder_synthesis_batched_infer(
                            vocoder_config, idx_list, pred_semantic_list, batch_phones,
                            speed=speed_factor, sample_steps=sample_steps,
                        )
                        batch_audio_fragment.extend(audio_fragments)
                    else:
                        ########## Branch 4.3.1.2.2 Not parallel inference ########
                        for i, idx in enumerate(tqdm(idx_list)):
                            phones = batch_phones[i].unsqueeze(0).to(state.device)
                            _pred_semantic = (
                                pred_semantic_list[i][-idx:].unsqueeze(0).unsqueeze(0)
                            )  # .unsqueeze(0)#mq要多unsqueeze一次
                            audio_fragment = using_vocoder_synthesis(
                                vocoder_config, _pred_semantic, phones, speed=speed_factor,
                                sample_steps=sample_steps, cfg_rate=cfg_rate,
                            )
                            batch_audio_fragment.append(audio_fragment)

            else:
                # refer_audio_spec: torch.Tensor = [
                #     item.to(dtype=self.precision, device=state.device)
                #     for item in self.prompt_cache["refer_spec"]
                # ]
                semantic_token_generator =t2s_model.model.infer_panel(
                    all_phoneme_ids[0].unsqueeze(0),
                    all_phoneme_lens,
                    prompt,
                    all_bert_features[0].unsqueeze(0),
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                    early_stop_num=50 * max_sec,
                    max_len=max_len,
                    repetition_penalty=repetition_penalty,
                    streaming_mode=True,
                    chunk_length=min_chunk_length,
                    mute_emb_sim_matrix=None if is_v5 or fixed_length_chunk else mute_emb_sim_matrix,
                    chunk_split_thershold=chunk_split_threshold,
                )
                t4 = time.perf_counter()
                t_34 += t4 - t3
                if is_v5:
                    has_audio = False
                    with closing(semantic_token_generator), closing(
                        stream_v5_windows(
                            vits_model, vocoder, denorm_spec, state.device,
                            cumulative_semantic_tokens(semantic_token_generator),
                            batch_phones[0].tolist(), v5_reference, v5_stream_options, threading.Event(),
                        )
                    ) as chunks:
                        for pcm in chunks:
                            if pcm.size:
                                _append_audio(inference_id, output_sr, pcm)
                                has_audio = True
                    if not has_audio:
                        raise ValueError("V5 streaming produced no audio for a text segment")
                    pause_samples = int(output_sr * fragment_interval)
                    if pause_samples:
                        _append_audio(inference_id, output_sr, np.zeros(pause_samples, dtype=np.int16))
                    continue

                phones = batch_phones[0].unsqueeze(0).to(state.device)
                is_first_chunk = True

                if not use_vocoder:
                    # if speed_factor == 1.0:
                    #     upsample_rate = math.prod(self.vits_model.upsample_rates)*(2 if self.vits_model.semantic_frame_rate == "25hz" else 1)
                    # else:
                    upsample_rate = math.prod(vits_model.upsample_rates)*((2 if vits_model.semantic_frame_rate == "25hz" else 1)/speed_factor)
                else:
                    # if speed_factor == 1.0:
                    #     upsample_rate = self.vocoder_configs["upsample_rate"]*(3.875 if self.configs.version == "v3" else 4)
                    # else:
                    upsample_rate = vocoder_configs["upsample_rate"]*((3.875 if model.version == "v3" else 4)/speed_factor)

                last_audio_chunk = None
                # last_tokens = None
                last_latent = None
                previous_tokens = []
                overlap_len = overlap_length
                overlap_size = math.ceil(overlap_length*upsample_rate)
                config = PostProcessAudioConfig(
                    sampling_rate=sampling_rate,
                    precision=precision,
                    device=state.device,
                    sr_model=sr_model
                )
                for semantic_tokens, is_final in semantic_token_generator:
                    if semantic_tokens is None and last_audio_chunk is not None:
                        sr, audio = audio_postprocess(
                            config,
                            [[last_audio_chunk[-overlap_size:]]],
                            output_sr,
                            None,
                            speed_factor,
                            False,
                            0.0,
                            super_sampling if model.version == "v3" else False,
                        )
                        with result_lock:
                            inference_result[inference_id].append(InferenceResult(sr=sr, audio=audio))
                        with lock:
                            inferences[inference_id].status.chunks += 1
                        break

                    _semantic_tokens = semantic_tokens
                    print(f"semantic_tokens shape:{semantic_tokens.shape}")

                    previous_tokens.append(semantic_tokens)

                    _semantic_tokens = torch.cat(previous_tokens, dim=-1)

                    if not is_first_chunk and semantic_tokens.shape[-1] < 10:
                        overlap_len = overlap_length+(10-semantic_tokens.shape[-1])
                    else:
                        overlap_len = overlap_length


                    if not use_vocoder:
                        token_padding_length = 0
                        # token_padding_length = int(phones.shape[-1]*2)-_semantic_tokens.shape[-1]
                        # if token_padding_length>0:
                        #     _semantic_tokens = F.pad(_semantic_tokens, (0, token_padding_length), "constant", 486)
                        # else:
                        #     token_padding_length = 0

                        audio_chunk, latent, latent_mask = vits_model.decode_streaming(
                            _semantic_tokens.unsqueeze(0),
                            phones, refer_audio_spec,
                            speed=speed_factor,
                            sv_emb=sv_emb,
                            result_length=semantic_tokens.shape[-1]+overlap_len if not is_first_chunk else None,
                            overlap_frames=last_latent[:,:,-overlap_len*(2 if vits_model.semantic_frame_rate == "25hz" else 1):] \
                                if last_latent is not None else None,
                            padding_length=token_padding_length
                        )
                        audio_chunk=audio_chunk.detach()[0, 0, :]
                    else:
                        failed_with_message(inference_id, "SoVITS model with version v3 or v4 doesn't support streaming mode")
                        return

                    if overlap_len>overlap_length:
                        audio_chunk=audio_chunk[-int((overlap_length+semantic_tokens.shape[-1])*upsample_rate):]

                    audio_chunk_ = audio_chunk
                    if is_first_chunk and not is_final:
                        is_first_chunk = False
                        audio_chunk_ = audio_chunk_[:-overlap_size]
                    elif is_first_chunk and is_final:
                        is_first_chunk = False
                    elif not is_first_chunk and not is_final:
                        audio_chunk_ = sola_algorithm([last_audio_chunk, audio_chunk_], overlap_size)
                        audio_chunk_ = (
                            audio_chunk_[last_audio_chunk.shape[0]-overlap_size:-overlap_size] if not is_final \
                                else audio_chunk_[last_audio_chunk.shape[0]-overlap_size:]
                        )

                    last_latent = latent
                    last_audio_chunk = audio_chunk
                    sr, audio = audio_postprocess(
                        config,
                        [[audio_chunk_]],
                        output_sr,
                        None,
                        speed_factor,
                        False,
                        0.0,
                        super_sampling if model.version == "v3" else False,
                    )
                    with result_lock:
                        inference_result[inference_id].append(InferenceResult(sr=sr, audio=audio))
                    with lock:
                        inferences[inference_id].status.chunks += 1

                    if is_first_package:
                        print(f"first_package_delay: {time.perf_counter()-t0:.3f}")
                        is_first_package = False

                with result_lock:
                    inference_result[inference_id].append(InferenceResult(sr=output_sr, audio=np.zeros(int(output_sr*fragment_interval), dtype=np.int16)))
                with lock:
                    inferences[inference_id].status.chunks += 1

            t5 = time.perf_counter()
            t_45 += t5 - t4
            if return_fragment:
                print("%.3f\t%.3f\t%.3f\t%.3f" % (t1 - t0, t2 - t1, t4 - t3, t5 - t4))
                sr, audio = audio_postprocess(
                    config,
                    [batch_audio_fragment],
                    output_sr,
                    None,
                    speed_factor,
                    False,
                    fragment_interval,
                    super_sampling if model.version == "v3" else False,
                )
                with result_lock:
                    inference_result[inference_id].append(InferenceResult(sr=sr, audio=audio))
                with lock:
                    inferences[inference_id].status.chunks += 1
            elif streaming_mode:...
            else:
                audio.append(batch_audio_fragment)

            # with lock:
            #     if time.time() > inferences[inference_id].status.timeout:
            #         with result_lock:
            #             inference_result[inference_id].append(InferenceResult(sr=output_sr, audio=np.zeros(int(output_sr), dtype=np.int16)))
            #         inferences[inference_id].status.status = "timeout"
            #         inferences[inference_id].status.chunks += 1
            #         return


        if not (return_fragment or streaming_mode):
            print("%.3f\t%.3f\t%.3f\t%.3f" % (t1 - t0, t2 - t1, t_34, t_45))
            if not audio:
                raise ValueError("No audio was generated")
            config = PostProcessAudioConfig(
                sampling_rate=sampling_rate,
                precision=precision,
                device=state.device,
                sr_model=sr_model
            )
            sr, audio = audio_postprocess(
                config,
                audio,
                output_sr,
                batch_index_list,
                speed_factor,
                split_bucket,
                fragment_interval,
                super_sampling if model.version == "v3" else False,
            )
            _append_audio(inference_id, sr, audio)

        with result_lock:
            has_audio = any(chunk.audio.size > 0 for chunk in inference_result[inference_id])

        if not has_audio:
            raise ValueError("No audio was generated")
        with lock:
            inferences[inference_id].status.status = "completed"
    except InterruptedError as ie:
        with lock:
            inferences[inference_id].status.status = "interrupted"
            inferences[inference_id].status.error = str(ie)
        del t2s_model
        del vits_model
    except Exception as e:
        with lock:
            inferences[inference_id].status.status = "failed"
            inferences[inference_id].status.error = str(e)
        # 必须返回一个空音频, 否则会导致显存不释放。
        # yield 16000, np.zeros(int(16000), dtype=np.int16)
        # 重置模型, 否则会导致显存释放不完全。
        del t2s_model
        del vits_model

def infer(state: State, inference_id: str):
    try:
        _infer_impl(state, inference_id)
    except Exception as exc:
        with lock:
            status = inferences[inference_id].status
            status.status = "failed"
            status.error = str(exc)
    finally:
        try:
            clear_cache(state.device)
        finally:
            with lock:
                inferences[inference_id].finished_at = time.monotonic()

def purge_expired():
    now = time.monotonic()
    with lock, result_lock:
        expired_ids = [
            inference_id
            for inference_id, task in inferences.items()
            if task.status.status in TERMINAL_STATES
               and task.finished_at is not None
               and now - task.finished_at >= RESULT_TTL
        ]
        for inference_id in expired_ids:
            inference_result.pop(inference_id, None)
            inferences.pop(inference_id, None)

async def cleanup_loop():
    while True:
        purge_expired()
        await asyncio.sleep(30)

def release_queue(_future):
    slots.release()

async def submit(state: State, request: InferenceRequest, model: Model, audio: ReferenceAudio) -> str:
    if not slots.acquire(blocking=False):
        raise QueueFull
    if model.version == "v5turbo" and "sample_steps" not in request.parameters.model_fields_set:
        parameters = request.parameters.model_copy(update={"sample_steps": 4})
        request = request.model_copy(update={"parameters": parameters})
    inference = Inference(request=request, status=InferenceStatus(exists=True, status="pending", chunks=0, error=None), model=model, reference_audio=audio)
    inference_id = uuid.uuid4().__str__()
    with lock:
        inferences[inference_id] = inference
    future = executor.submit(infer, state, inference_id)
    future.add_done_callback(release_queue)
    return inference_id
