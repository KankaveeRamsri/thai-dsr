# extract_embedding.py
#
# Purpose:
#   Extract content/phonetic embeddings from Thai speech audio using the
#   pretrained wav2vec2 XLSR-53 model fine-tuned on Thai
#   (airesearch/wav2vec2-large-xlsr-53-th), saving the selected hidden state
#   for training or all transformer layers for explicit layer experiments.
#
# Expected responsibilities:
#   - Load audio from a given .wav path and resample to 16 kHz
#   - Run the audio through the pretrained wav2vec2 model with
#     output_hidden_states=True
#   - Save the layer selected in configs/train.yaml by default
#   - Optionally save all layers for layer-selection experiments

import argparse
import glob
import os

import numpy as np
import soundfile as sf
import torch
import torchaudio
from tqdm import tqdm
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

from src.utils.config import (
    DEFAULT_MODEL_CONFIG_PATH,
    DEFAULT_TRAIN_CONFIG_PATH,
    get_selected_layer,
    load_yaml_config,
)

# Target sample rate expected by the model.
TARGET_SAMPLE_RATE = 16000
NUM_HIDDEN_STATE_LAYERS = 25

# Where per-layer embeddings get written.
DEFAULT_OUTPUT_DIR = os.path.join("data", "embeddings")


def load_model(device):
    """Load the pretrained feature extractor and wav2vec2 model onto `device`."""
    model_name = load_yaml_config(DEFAULT_MODEL_CONFIG_PATH)["encoder"]["content_model"]
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
    model = Wav2Vec2Model.from_pretrained(model_name)
    model.to(device)
    model.eval()  # inference mode: disables dropout, etc.
    return feature_extractor, model


def load_audio(wav_path):
    """Load a .wav file and resample it to TARGET_SAMPLE_RATE if needed."""
    audio_data, sample_rate = sf.read(wav_path, dtype="float32", always_2d=True)
    waveform = torch.from_numpy(audio_data.T)

    # Collapse to mono by averaging channels, if the file is stereo.
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if sample_rate != TARGET_SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(
            orig_freq=sample_rate, new_freq=TARGET_SAMPLE_RATE
        )
        waveform = resampler(waveform)

    # Return a 1-D numpy array as expected by the HuggingFace feature extractor.
    return waveform.squeeze(0).numpy()


def registered_hidden_states(outputs):
    """The 25 hidden states with index 24 taken after the encoder's final LayerNorm.

    transformers 4.x puts the post-LayerNorm output in ``hidden_states[24]``, 5.x
    the output of block 24 before it. ``last_hidden_state`` is post-LayerNorm in
    both, which is the definition of layer 24 in docs/ablation_plan.md
    (Deviation 3, Amendment 4).
    """
    return (*outputs.hidden_states[:-1], outputs.last_hidden_state)


def extract_all_hidden_states(wav_path, feature_extractor, model, device):
    """Run inference and return a tuple of hidden states, one per layer.

    Each element has shape (batch=1, time_steps, hidden_dim). Layer 0 is the
    output of the CNN feature encoder (before any transformer block), and
    the remaining layers are the outputs of each transformer block.
    """
    audio_array = load_audio(wav_path)

    inputs = feature_extractor(
        audio_array, sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt"
    )
    input_values = inputs.input_values.to(device)

    # No gradients needed since we are only doing feature extraction.
    with torch.no_grad():
        outputs = model(input_values, output_hidden_states=True)

    # outputs.hidden_states is a tuple: (embeddings, layer_1, layer_2, ..., layer_N)
    return registered_hidden_states(outputs)


def _layer_indices(layer, count=NUM_HIDDEN_STATE_LAYERS):
    """None -> every layer; an int -> that layer; a list/tuple -> those layers."""
    if layer is None:
        return range(count)
    if isinstance(layer, (list, tuple)):
        return tuple(layer)
    return (layer,)


def save_hidden_states(hidden_states, wav_path, output_dir, layer=None, verbose=True):
    """Save one selected layer, several layers, or every layer for layer-selection research.

    ``layer`` is an index into ``outputs.hidden_states`` (0 = feature projection
    + positional embedding, k = output of transformer block k; 24 also has the
    encoder's final LayerNorm), or a list of them, or None for all 25.
    """
    os.makedirs(output_dir, exist_ok=True)

    utterance_id = os.path.splitext(os.path.basename(wav_path))[0]
    for layer_idx in _layer_indices(layer, len(hidden_states)):
        layer_output = hidden_states[layer_idx]
        # Move to CPU and drop the batch dimension before saving.
        layer_array = layer_output.squeeze(0).cpu().numpy()

        if verbose:
            print(f"Layer {layer_idx:02d} shape: {layer_array.shape}")

        out_path = os.path.join(
            output_dir, f"{utterance_id}_layer{layer_idx:02d}.npy"
        )
        np.save(out_path, layer_array)


def cache_exists(wav_path, output_dir, layer=None):
    """Return whether the requested cache format is already complete."""
    utterance_id = os.path.splitext(os.path.basename(wav_path))[0]
    layer_indices = _layer_indices(layer)
    return all(
        os.path.isfile(
            os.path.join(output_dir, f"{utterance_id}_layer{layer_idx:02d}.npy")
        )
        for layer_idx in layer_indices
    )


def main():
    parser = argparse.ArgumentParser(
        description="Extract per-layer wav2vec2 (Thai XLSR-53) embeddings from a .wav file."
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--input",
        type=str,
        help="Path to the input .wav file, e.g. path/to/audio.wav",
    )
    input_group.add_argument(
        "--input_dir",
        type=str,
        help="Process every .wav file in this directory with one model load.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save .npy embeddings (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--layer",
        type=int,
        default=None,
        help="Layer to save (default: configs/train.yaml data.layer).",
    )
    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=None,
        help="Save several layers (e.g. --layers 3 6 12 18 24) from one forward pass per file.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="One progress bar only; no per-file / per-layer lines.",
    )
    parser.add_argument(
        "--all-layers",
        action="store_true",
        help="Save all 25 layers for layer-selection experiments (uses much more disk).",
    )
    args = parser.parse_args()

    if sum(bool(x) for x in (args.layer is not None, args.layers, args.all_layers)) > 1:
        parser.error("use only one of --layer, --layers, --all-layers")
    selected_layer = get_selected_layer(DEFAULT_TRAIN_CONFIG_PATH) if args.layer is None else args.layer
    requested = args.layers or [selected_layer]
    for value in requested:
        if not 0 <= value <= 24:
            parser.error(f"layers must be between 0 and 24, got {value}")

    if args.all_layers:
        layer_to_save = None
    elif args.layers:
        layer_to_save = sorted(set(args.layers))
    else:
        layer_to_save = selected_layer
    if args.input_dir:
        wav_paths = sorted(glob.glob(os.path.join(args.input_dir, "*.wav")))
        if not wav_paths:
            parser.error(f"No .wav files found in {args.input_dir}")
    else:
        wav_paths = [args.input]

    pending_paths = [
        path for path in wav_paths
        if not cache_exists(path, args.output_dir, layer=layer_to_save)
    ]
    skipped = len(wav_paths) - len(pending_paths)
    print(f"Found {len(wav_paths)} input file(s); skipping {skipped} cached file(s)")
    if not pending_paths:
        print("All requested embeddings are already cached.")
        return

    # Use CUDA automatically when available, otherwise fall back to CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model_name = load_yaml_config(DEFAULT_MODEL_CONFIG_PATH)["encoder"]["content_model"]
    print(f"Loading model: {model_name}")
    feature_extractor, model = load_model(device)

    print(f"Extracting embeddings from {len(pending_paths)} uncached file(s)")
    progress_bar = tqdm(pending_paths, desc="Extracting embeddings", mininterval=10 if args.quiet else 0.1)
    for index, wav_path in enumerate(progress_bar, start=1):
        if not args.quiet:
            print(f"[{index}/{len(pending_paths)}] {wav_path}")
            progress_bar.set_postfix(file=os.path.basename(wav_path))
        hidden_states = extract_all_hidden_states(
            wav_path, feature_extractor, model, device
        )
        save_hidden_states(hidden_states, wav_path, args.output_dir, layer=layer_to_save,
                           verbose=not args.quiet)

    if args.all_layers:
        print(f"Saved all layer embeddings to: {args.output_dir}")
    elif args.layers:
        print(f"Saved layers {layer_to_save} to: {args.output_dir}")
    else:
        print(f"Saved selected layer {selected_layer} embedding to: {args.output_dir}")


if __name__ == "__main__":
    main()
