# HiFi-GAN UNIVERSAL_V1 files used in Stage 2

The files are not in the repo. Source: the Google Drive folder linked in the README of
[jik876/hifi-gan](https://github.com/jik876/hifi-gan) (commit `4769534d45265d52a904b850da5a622601885777`):
<https://drive.google.com/drive/folders/1-eEYTB5Av9jNql0WGBlRoi-WH2J7bp5Y>, subfolder `UNIVERSAL_V1`
(`1YuOoV3lO2-Hhn1F2HJ2aQ4S0LC1JdKLd`).

| file | bytes | sha256 |
|---|---|---|
| `config.json` | 799 | `c1bd98e99062ddbced38729a5252dc2aa772328d16d70097ac139dab2f269dc9` |
| `g_02500000` | 55788858 | `771eaf4876485a35e25577563d390c262e23c2421e4a8c929eacfde34a5b7a60` |
| `do_02500000` | 960411640 | `9418cde901d2faed35376f1841e07ddbad6dc760abb4292d795e02df05f7b5cd` |

`do_02500000` was downloaded on 2026-12-26 from
<https://drive.google.com/file/d/1O63eHZR9t1haCdRHQcEgMfMNxiOciSru/view>. Its CRC32C (`SUd8QA==`) equals the
one Google Drive reports. It loads with `torch.load(weights_only=True)`, and its `mpd` and `msd` weights load
strictly into the official discriminators. Only those weights are used; `optim_g` and `optim_d` are not.
