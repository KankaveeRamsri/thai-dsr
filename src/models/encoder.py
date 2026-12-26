# encoder.py
#
# Purpose:
#   Define the encoder(s) that turn raw/distorted audio into feature
#   representations used downstream: an ECAPA-TDNN speaker encoder
#   (via speechbrain) and/or a content encoder (e.g. HuBERT/Wav2Vec2 via
#   transformers).
#
# Expected responsibilities:
#   - Wrap pretrained speechbrain/transformers models behind a simple
#     encode(audio) -> embedding interface
#   - Handle freezing/fine-tuning options
#   - Be importable by extract_embedding.py and mapper.py

import soundfile as sf
import torch
import torchaudio
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

from src.preprocessing.extract_embedding import registered_hidden_states
from src.utils.config import (
    DEFAULT_MODEL_CONFIG_PATH,
    DEFAULT_TRAIN_CONFIG_PATH,
    get_selected_layer,
    layer_tuple,
    load_yaml_config,
    normalize_layer,
)


TARGET_SAMPLE_RATE = 16000


class Wav2Vec2ContentEncoder:
    """Wraps the pretrained Thai wav2vec2 model to extract one layer's hidden
    state as a content embedding.

    Reuses the model-loading/inference logic from
    src/preprocessing/extract_embedding.py, packaged as a class so
    src/models/mapper.py and src/inference/run.py can encode audio directly
    instead of shelling out to the standalone extraction script.
    """

    def __init__(
        self,
        device=None,
        train_config_path=DEFAULT_TRAIN_CONFIG_PATH,
        model_config_path=DEFAULT_MODEL_CONFIG_PATH,
        layer=None,
    ):
        train_layer = get_selected_layer(train_config_path) if layer is None else normalize_layer(layer)
        model_config = load_yaml_config(model_config_path)["encoder"]
        model_name = model_config["content_model"]
        freeze = bool(model_config["freeze"])

        self.layer = train_layer
        if device is None:
            if torch.cuda.is_available():
                device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                device = torch.device("mps")
            else:
                device = torch.device("cpu")
        self.device = device

        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
        self.model = Wav2Vec2Model.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False

    def _load_audio(self, wav_path):
        """Load a .wav file and resample it to TARGET_SAMPLE_RATE if needed.

        Uses soundfile rather than torchaudio.load, since torchaudio>=2.9
        needs the optional torchcodec backend for file I/O that isn't
        installed in this project's environment.
        """
        audio_data, sample_rate = sf.read(wav_path, dtype="float32", always_2d=True)
        waveform = torch.from_numpy(audio_data.T)  # (channels, time)

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        if sample_rate != TARGET_SAMPLE_RATE:
            resampler = torchaudio.transforms.Resample(
                orig_freq=sample_rate, new_freq=TARGET_SAMPLE_RATE
            )
            waveform = resampler(waveform)

        return waveform.squeeze(0).numpy()

    def encode(self, wav_path):
        """Run wav2vec2 inference on a .wav file and return the configured hidden state(s).

        Returns:
            np.ndarray of shape (T, 1024), or (T, 1024 * n) for n layers (concatenated in order).
        """
        audio_array = self._load_audio(wav_path)

        inputs = self.feature_extractor(
            audio_array, sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt"
        )
        input_values = inputs.input_values.to(self.device)

        with torch.no_grad():
            outputs = self.model(input_values, output_hidden_states=True)

        states = registered_hidden_states(outputs)
        hidden_state = torch.cat([states[layer] for layer in layer_tuple(self.layer)], dim=-1)  # (1, T, 1024 * n)
        return hidden_state.squeeze(0).cpu().numpy()

    def encode_all_layers(self, wav_path):
        """Run wav2vec2 inference once and return every layer's hidden state.

        Returns:
            tuple of 25 np.ndarray, each shaped (T, 1024) -- layer 0 is the
            CNN feature-encoder output, layers 1-24 are the transformer blocks.
        """
        audio_array = self._load_audio(wav_path)

        inputs = self.feature_extractor(
            audio_array, sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt"
        )
        input_values = inputs.input_values.to(self.device)

        with torch.no_grad():
            outputs = self.model(input_values, output_hidden_states=True)

        return tuple(h.squeeze(0).cpu().numpy() for h in registered_hidden_states(outputs))
