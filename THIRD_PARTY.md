# Bundled components
All third-party files are in assets/encoder. No model fine-tuning was performed.

- Sentence Transformers all-MiniLM-L6-v2, Apache 2.0. Files from https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41 include onnx/model_quint8_avx2.onnx (split byte-for-byte into model.onnx.part00, part01 and part02), tokenizer.json and tokenizer_config.json. See APACHE-LICENSE.txt. Truncate at 256 tokens, take the mean over unpadded tokens and L2 normalize to 384 dimensions.
- Hugging Face tokenizers.js 0.3.0, Apache 2.0. https://www.npmjs.com/package/@huggingface/tokenizers. See APACHE-LICENSE.txt.
- ONNX Runtime Web 1.22.0, Microsoft Corporation, MIT. https://www.npmjs.com/package/onnxruntime-web/v/1.22.0. See ORT-LICENSE.txt and ORT-NOTICES.txt.
