# API (v3)

> [!WARNING]
> The new API (version 3) is under development. This document is a preview of it. It may change.

This document defines the new API (version 3).

## Run

From the repository root, set the variables described below and run:

```bash
uv run --locked --extra "$device" python api_v3.py \
    --host "$host" \
    --port "$port" \
    --device "$device" \
    --use-half-precision "$half" \
    --token "$token"
```

Parameters:

- `$host`: The address to bind. `0.0.0.0` listens on all IPv4 interfaces; `127.0.0.1` accepts local connections only.
- `$port`: The port of the API server. Should be between 1 and 65535.
- `$device`: The dependency backend: `cu128`, `cu126` or `cpu`. CUDA backends use `cuda:0`. `cpu` uses the CPU.
- `$token`: A required, non-empty bearer token for all API requests.
- `$half`: `true` or `false`. CPU always uses `false`.

## Interfaces

Request headers:
- `Content-Type: application/json` is required only for requests with a JSON body.
- `Authorization: Bearer $token` (Replace the `$token` with the token you are using in the startup arguments)

Successful responses use HTTP 200 unless specified otherwise. JSON responses use the following format; audio and HTTP 204 responses do not use this wrapper:

```json
{
  "success": true,
  "message": "success",
  "data": {}
}
```

| Parameters | Type               | Description                                                                             |
|------------|--------------------|-----------------------------------------------------------------------------------------|
| *`success` | `bool`             | Whether the request is handled successfully                                             |
| `message`  | `string`           | The response message (When a request isn't successful, the error message will in there) |
| `data`     | `object` or `null` | The data of the response. Every request has its own different `data`                    |

`*` marks required fields. In the following passage, `Parameters` are query parameters, `Response Data` shows only the wrapper's `data` value. Unknown JSON fields and invalid parameter values return HTTP 422.

Errors use the same wrapper with `success: false`, an explanatory message, and `data: null`. Missing or invalid authentication returns HTTP 401. Missing or expired inference tasks return HTTP 404. Duplicate configuration names return HTTP 409. Invalid input, including unknown model or reference names during submission or deletion, returns HTTP 422. A full inference queue returns HTTP 503. Unexpected server errors return HTTP 500.

Model and reference-audio configurations are stored persistently. Adding a configuration does not check whether its paths exist, are readable, or contain valid model or audio data. These problems may cause a task to fail during execution. Paths refer to files on the API server. Relative paths are resolved from the server's working directory. Deleting a configuration never deletes files.

Model and reference-audio lists are sorted by name in ascending, case-sensitive order. Inference tasks are listed in submission order, oldest first. offset defaults to 0 and must be non-negative. `limit` defaults to 20 and must be positive or -1. A limit of -1 returns all remaining results starting at offset. An offset at or beyond the total count returns an empty list. total always reports the full count before pagination.

### Status

```text
GET /api/v3/status
```

Check the status.

Parameters: *none*

Body: *none*

Response Data:

```json
{
  "running": true,
  "device": "cpu",
  "use_half_precision": false
}
```
| Parameters in body    | Type     | Description                                |
|-----------------------|----------|--------------------------------------------|
| *`running`            | `bool`   | Whether the server is operational          |
| *`device`             | `string` | Actual execution device: `cpu` or `cuda:0` |
| *`use_half_precision` | `bool`   | Whether the half precision is used         |

### Models

```text
POST /api/v3/model/add
```

Add a model configuration.

Parameters: *none*

Body:

```json
{
  "name": "test-model",
  "bert_base_path": "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
  "cnhuhbert_base_path": "GPT_SoVITS/pretrained_models/chinese-hubert-base",
  "t2s_weights_path": "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt",
  "vits_weights_path": "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth",
  "version": "v2"
}
```

| Parameters in body     | Type            | Description                                                         |
|------------------------|-----------------|---------------------------------------------------------------------|
| *`name`                | `string`        | The name of the model (should be unique)                            |
| *`bert_base_path`      | `string` / path | BERT model directory                                                |
| *`cnhuhbert_base_path` | `string` / path | CNHuBERT model directory                                            |
| *`t2s_weights_path`    | `string` / path | GPT weights file                                                    |
| *`vits_weights_path`   | `string` / path | SoVITS weights file                                                 |
| *`version`             | `string`        | `v1`, `v2`, `v2Pro`, `v2ProPlus`, `v3`, `v4`, `v5dev`, or `v5turbo` |

Response Data: *null*

---

```text
DELETE /api/v3/model/delete
```

Delete a model configuration.

Parameters:
- `name` (`string`, required): The name of the model

Body: *none*

Response Data: *null*

---

```text
GET /api/v3/model/list
```

Get all the models.

Parameters:
- `limit` (`int`): The limit of the model results
- `offset` (`int`): The offset of the model results

Body: *none*

Response Data:

```json
{
  "total": 36,
  "limit": 1,
  "offset": 1,
  "list": [
    {
      "name": "test-model",
      "bert_base_path": "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
      "cnhuhbert_base_path": "GPT_SoVITS/pretrained_models/chinese-hubert-base",
      "t2s_weights_path": "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt",
      "vits_weights_path": "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth",
      "version": "v2"
    }
  ]
}
```

| Parameters in `data` | Type           | Description                                             |
|----------------------|----------------|---------------------------------------------------------|
| *`total`             | `int`          | The total number of models (not only the results count) |
| *`limit`             | `int`          | The limit in the request                                |
| *`offset`            | `int`          | The offset in the request                               |
| *`list`              | `list[object]` | The list that contains the query results of model       |

### Reference Audios

```text
POST /api/v3/reference/add
```

Add reference audio configuration.

Parameters: *none*

Body:

```json
{
  "name": "test-audio",
  "source": {
    "type": "file",
    "content": "archive_jingyuan_1.wav"
  },
  "text": "Hello, I'm the model you've trained.",
  "language": "en",
  "auxiliary": []
}
```

| Parameters in body | Type            | Description                                                                  |
|--------------------|-----------------|------------------------------------------------------------------------------|
| *`name`            | `string`        | The name of the audio (should be unique)                                     |
| *`source.type`     | `string`        | The type of source of the audio. Only "file" is supported currently          |
| *`source.content`  | `string` / path | The content of source of the audio. You can only use the file path currently |
| *`text`            | `string`        | The speaking text of the audio                                               |
| *`language`        | `string`        | The language used to speak in the audio                                      |
| *`auxiliary`       | `list[string]`  | Auxiliary reference audio paths for multi-speaker tone fusion                |

Response Data: *null*

---

```text
DELETE /api/v3/reference/delete
```

Delete a reference audio configuration.

Parameters:
- `name` (`string`, required): The name of the reference audio

Body: *none*

Response Data: *null*

---

```text
GET /api/v3/reference/list
```

Get all the reference audios.

Parameters:
- `limit` (`int`): The limit of the audio results
- `offset` (`int`): The offset of the audio results

Body: *none*

Response Data:

```json
{
  "total": 36,
  "limit": 1,
  "offset": 1,
  "list": [
    {
      "name": "test-audio",
      "source": {
        "type": "file",
        "content": "archive_jingyuan_1.wav"
      },
      "text": "Hello, I'm the model you've trained.",
      "language": "en",
      "auxiliary": []
    }
  ]
}
```

| Parameters in `data` | Type           | Description                                                       |
|----------------------|----------------|-------------------------------------------------------------------|
| *`total`             | `int`          | The total number of reference audios (not only the results count) |
| *`limit`             | `int`          | The limit in the request                                          |
| *`offset`            | `int`          | The offset in the request                                         |
| *`list`              | `list[object]` | The list that contains the query results of audio                 |

### Infer

```text
POST /api/v3/infer
```

Submit an inference task. After validation and queue admission, return HTTP 202 with an `inference_id`; this means the task was accepted. Tasks run one at a time in submission order, including model loading. The server accepts at most 20 unfinished tasks in total, including the running task and queued tasks. A full queue returns HTTP 503 without creating a task.

`parameters` is optional. Omitted parameter fields use the defaults below, including the model-specific v5 sampling defaults. `text` must contain non-whitespace characters, and `model` and `reference` must name existing configurations. `streaming` controls whether audio becomes available in chunks during inference or as one complete result after success; submission is asynchronous in both cases.

Supported language values are `auto`, `en`, `zh`, `ja`, `all_zh` and `all_ja` for v1. Other model versions also support `auto_yue`, `yue`, `ko`, `all_yue` and `all_ko`. Both `text_language` and the reference configuration's `language` must be supported by the selected model, otherwise submission returns HTTP 422.

The following combinations are checked when the task executes. Unsupported combinations cause the task to become `failed`, with an explanation in `error`:

- Streaming supports `v1`, `v2`, `v2Pro`, `v2ProPlus`, `v5dev`, and `v5turbo`. It requires `parallel_infer: false`, `batch_size: 1`, and `split_bucket: false`.
- When `split_bucket` is true, `speed_factor` must be 1.0.
- Parallel inference with v3, v4, or v5 requires `split_bucket: false`.
- `super_sampling: true` is supported only by v3.
- v5 requires a single reference audio with its transcript. Set `auxiliary` to `[]` in the reference configuration.

Because `parallel_infer` defaults to true, enabling streaming also requires explicitly setting `parameters.parallel_infer` to false.

If preprocessing leaves no synthesizable text, or inference produces no audio samples, the task becomes failed.

The main reference audio must be between 3 and 10 seconds long. Its duration is checked during task execution. Reference text must contain non-whitespace characters; invalid reference text is rejected when adding the configuration.

Some model versions require additional local weights beyond the paths in the model configuration. 

For v5, point the model configuration at the matching `s2Gv5dev.pth` or `s2Gv5turbo.pth` checkpoint and put the shared v5 `vocoder.pth` in `GPT_SoVITS/pretrained_models/gsv-v5-pretrained`. Both v5 variants return 48 kHz WAV. With streaming enabled, acoustic windows become available as semantic tokens are generated within each text segment. Smaller `streaming_chunk_seconds` values request shorter acoustic windows. The window, reference, and lookahead must fit the v5 model's 1,000-frame context. See the [v5 pretrained files](https://huggingface.co/lj1995/GPT-SoVITS/tree/main/gsv-v5-pretrained).

Parameters: *none*

Body:

```json
{
  "model": "test-model",
  "text": "Hello, World!",
  "text_language": "en",
  "reference": "test-audio",
  "parameters": {
    "top_k": 15,
    "top_p": 1.0,
    "temperature": 1,
    "text_split_method": "cut5",
    "batch_size": 1,
    "batch_threshold": 0.75,
    "split_bucket": false,
    "speed_factor": 1.0,
    "fragment_interval": 0.3,
    "seed": -1,
    "parallel_infer": true,
    "repetition_penalty": 1.35,
    "sample_steps": 32,
    "cfg_rate": null,
    "super_sampling": false,
    "overlap_length": 2,
    "min_chunk_length": 16,
    "streaming_chunk_seconds": 2.0
  },
  "streaming": false
}
```

| Parameters in body                   | Type              | Description                                                                                                      |
|--------------------------------------|-------------------|------------------------------------------------------------------------------------------------------------------|
| *`model`                             | `string`          | The name of the model to use                                                                                     |
| *`text`                              | `string`          | The text to be synthesized                                                                                       |
| *`text_language`                     | `string`          | The language of the text to be synthesized                                                                       |
| *`reference`                         | `string`          | The name of the reference audio to use                                                                           |
| `parameters.top_k`                   | `int`             | Sampling candidate count; at least 1                                                                             |
| `parameters.top_p`                   | `float`           | Nucleus sampling probability; greater than 0 and at most 1                                                       |
| `parameters.temperature`             | `float`           | Sampling temperature; greater than 0 and at most 1                                                               |
| `parameters.text_split_method`       | `string`          | `cut0`, `cut1`, `cut2`, `cut3`, `cut4` or `cut5`                                                                 |
| `parameters.batch_size`              | `int`             | Inference batch size; at least 1                                                                                 |
| `parameters.batch_threshold`         | `float`           | Batch grouping threshold; greater than 0 and at most 1                                                           |
| `parameters.split_bucket`            | `bool`            | Enable grouping text segments into batches                                                                       |
| `parameters.speed_factor`            | `float`           | Speech speed multiplier; greater than 0                                                                          |
| `parameters.fragment_interval`       | `float`           | Silence between fragments in seconds; at least 0                                                                 |
| `parameters.seed`                    | `int`             | `-1` for a random seed, or 0 through 4294967295                                                                  |
| `parameters.parallel_infer`          | `bool`            | Parallel processing within a task; does not enable concurrent tasks                                              |
| `parameters.repetition_penalty`      | `float`           | Repetition penalty; greater than 0                                                                               |
| `parameters.sample_steps`            | `int`             | Sampling steps for v3, v4 and v5. At least 1. Defaults to 4 for `v5turbo` and 32 for v3, v4 and `v5dev`          |
| `parameters.cfg_rate`                | `float` or `null` | v5 classifier-free guidance. A non-negative number overrides the default of 1.3 for `v5dev` or 0 for `v5turbo`   |
| `parameters.super_sampling`          | `bool`            | Enable v3 audio super-resolution; Enabling this for other versions fails the task                                |
| `parameters.overlap_length`          | `int`             | Semantic-token overlap for v1/v2-family streaming. v5 uses a 40 ms acoustic overlap                              |
| `parameters.min_chunk_length`        | `int`             | Interval for semantic-token updates during streaming. At least 1 and greater than `overlap_length` for streaming |
| `parameters.streaming_chunk_seconds` | `float`           | Target v5 acoustic window from 0.2 to 5.0 seconds. Defaults to 2.0                                               |
| *`streaming`                         | `bool`            | Whether to stream the audio generated                                                                            |

All floating-point parameters must be finite. `overlap_length` and `min_chunk_length` must each be at least 1, even when streaming is disabled. Their values do not affect non-streaming synthesis. When streaming is enabled, `min_chunk_length` must be greater than `overlap_length`; otherwise submission returns HTTP 422.

Response Data: 

```json
{
  "inference_id": "9a5c24ff-3d04-437e-8dd8-508aaf884e3e"
}
```

| Parameters in `data` | Type     | Description                                                                                                |
|----------------------|----------|------------------------------------------------------------------------------------------------------------|
| *`inference_id`      | `string` | The id of the inference. You can obtain the information about the inference from the following interfaces. |

---

```text
GET /api/v3/infer/audio
```

Get one audio chunk. Successful reads return HTTP 200 with `Content-Type: audio/wav` and a binary WAV body. The same chunk can be downloaded repeatedly until the task expires.

Missing or expired tasks return HTTP 404. A missing, noninteger or non-positive `chunk` returns HTTP 422. For an existing task, `chunk > chunks` returns HTTP 204 with no body. Check task status to determine whether to wait for more chunks or stop polling.

Parameters: 
- `inference_id` (`string`, required): The id of the inference.
- `chunk` (`int`, required): The chunk index, starting at 1.

Body: *none*

Response Data: *binary audio*

> [!TIP]
> Without streaming, chunk 1 becomes available only after successful completion. With streaming, chunks become available in order during inference.
> Every chunk is a complete, independently decodable WAV file.

---

```text
GET /api/v3/infer/status
```

Check task status. Task metadata, the stored request, and all generated audio chunks are retained in memory. Terminal tasks become eligible for deletion 30 minutes after execution and cleanup finish. Queued and running tasks are not removed by this retention policy. Reads do not extend retention. Restarting the server clears all tasks and generated audio.

For an existing task, the query returns HTTP 200 with `success: true`, including when inference failed. This means the status query succeeded; inspect `data.status` and `data.error` to determine the inference outcome.

Missing or expired tasks return HTTP 404 with `success: false` and `data: null`. They do not return an `InferenceStatus` object with `exists: false`.

Parameters:
- `inference_id` (`string`, required): The id of the inference.

Body: *none*

Response Data:

```json
{
  "exists": true,
  "status": "running",
  "chunks": 18,
  "error": null
}
```

| Parameters in `data` | Type               | Description                                                                                                                  |
|----------------------|--------------------|------------------------------------------------------------------------------------------------------------------------------|
| *`exists`            | `bool`             | Always true in a successful status response. Missing or expired tasks return HTTP 404.                                       |
| *`status`            | `string`           | The status of the inference task. It can be `pending`, `running`, `completed`, `interrupted`, `timeout`, `failed`, `unknown` |
| *`chunks`            | `int`              | Number of generated chunks retained for this task; initially 0.                                                              |
| *`error`             | `string` or `null` | Failure reason when `status` is `failed`; otherwise null                                                                     |

| Task state         | `exists` | `status`    | `chunks`                                        |
|--------------------|----------|-------------|-------------------------------------------------|
| Queued             | true     | `pending`   | 0                                               |
| Executing          | true     | `running`   | Currently available count                       |
| Succeeded          | true     | `completed` | Final count, at least 1                         |
| Failed             | true     | `failed`    | Count of completed chunks retained until expiry |

> [!TIP]
> `timeout` and `unknown` are reserved and are not currently assigned by the worker.
> A successful non-streaming task only contains one chunk.

---

```text
GET /api/v3/infer/request
```

Return the validated request stored for the task, including parameter defaults filled in by the server. Missing or expired tasks return HTTP 404.

Parameters:
- `inference_id` (`string`, required): The id of the inference.

Body: *none*

Response Data: The stored inference request, with all defaulted parameter fields included.

---

```text
GET /api/v3/infer/list
```

Return retained inference task IDs in submission order, oldest first, including queued, running, and terminal tasks that have not yet been removed.

Parameters:
- `limit` (`int`): The limit of the inference tasks
- `offset` (`int`): The offset of the inference tasks

Body: *none*

Response Data:

```json
{
  "total": 36,
  "limit": 2,
  "offset": 0,
  "list": [
    "9a5c24ff-3d04-437e-8dd8-508aaf884e3e",
    "1ff0b25e-806a-4a89-aa8b-d71b5b41ba5c"
  ]
}
```

| Parameters in `data` | Type           | Description                                                      |
|----------------------|----------------|------------------------------------------------------------------|
| *`total`             | `int`          | The total number of inference tasks (not only the results count) |
| *`limit`             | `int`          | The limit in the request                                         |
| *`offset`            | `int`          | The offset in the request                                        |
| *`list`              | `list[string]` | The list that contains the query results of inference tasks      |
