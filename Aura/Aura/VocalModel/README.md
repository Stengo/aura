# Vocal model

Finds the lead vocals of a song, for karaoke (`Services/VocalSplitter.swift`).

- **Model:** karaoke BS-RoFormer by [anvuew](https://huggingface.co/anvuew/karaoke_bs_roformer), trained on a dataset by [becruily](https://huggingface.co/becruily). Licensed GPL-3.0, like Aura.
- **Architecture:** [BS-RoFormer](https://arxiv.org/abs/2309.02612) (Lu et al., 2023), after [lucidrains' implementation](https://github.com/lucidrains/BS-RoFormer) (MIT).
- **Changes:** converted to Core ML by `scripts/vocal-model/convert.py`: laid out for the Neural Engine, cut into four parts, fixed at 4.5 seconds, weights in 8 bits. Nothing was trained further.
