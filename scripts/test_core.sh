#!/usr/bin/env bash
# Explicit scope for this source snapshot. Does not change pytest collection.
set -eu
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q -rs tests/test_{v15,v14,v13,v12,v11,v10,v9_wires,av_match,order,hades_v8,hades_v7,atg,hades_v5,hades_v4,hades,causal_v2,art_architecture,audio_processor,dataset,encoders_joint,encoders_real_data,manifest,real_media,slicing,stage19b_metrics,stage19d_metrics,stage3_jepa,stage5_training,subtitle_parser,text_encoder,text_tokenizer,video_encoder,video_position_encoding,video_processor}.py
