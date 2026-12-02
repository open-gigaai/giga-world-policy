# Third-party notices

This project preserves the GigaWorld-Policy model and training implementation.
The bundled giga-train, giga-datasets and giga-models libraries retain their
original LICENSE files in their respective directories.

The Wan VAE, T5 and tokenizer implementations are retained in `wan/` with
the [upstream license](https://github.com/Wan-Video/Wan2.2/blob/main/LICENSE.txt).
Transformer components adapted from Hugging Face Diffusers retain their
copyright and Apache-2.0 source headers.

`world_action_model/models/mot_ops.py` and `world_action_model/models/flow.py` implement
the OpenWAM reference equations using GWP-owned modules. The OpenWAM Apache-2.0 license
is retained in `OpenWAM-LICENSE`.

Bundled normalization and action-contract helpers originate from the GWP06
pretraining pipeline. Benchmark scene descriptions are from [Bench2Dex](https://github.com/Bench2Dex/Bench2Dex),
under the MIT license retained in `Bench2Dex-LICENSE`.
