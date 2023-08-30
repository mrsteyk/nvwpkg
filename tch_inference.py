import torch


class Denoiser(torch.nn.Module):
    def __init__(self, mel_bins=320, num_past_discard_frames=6, dense_w=961):
        super().__init__()
        self.num_past_discard_frames = num_past_discard_frames

        # conv blocks
        self.conv2d_out1_1 = torch.nn.Conv2d(
            in_channels=1, out_channels=16, kernel_size=(3, 5), padding=(0, 2)
        )
        self.batch_normalization_1 = torch.nn.BatchNorm2d(16)
        self.conv2d_out2_1 = torch.nn.Conv2d(
            in_channels=16, out_channels=24, kernel_size=(3, 5), padding=(0, 2)
        )
        self.batch_normalization_2 = torch.nn.BatchNorm2d(24)
        self.conv2d_out3_1 = torch.nn.Conv2d(
            in_channels=24, out_channels=32, kernel_size=(3, 5), padding=(0, 2)
        )
        self.batch_normalization_3 = torch.nn.BatchNorm2d(32)

        # GRU parallel
        self.noise_gru_1 = torch.nn.GRU(mel_bins, 256, batch_first=True)

        # GRU blocks
        self.noise_denoise_gru_1 = torch.nn.GRU(
            (32 * mel_bins) + 256, 256, batch_first=True
        )
        self.noise_denoise_gru_2 = torch.nn.GRU(256, 512, batch_first=True)
        self.noise_denoise_gru_3 = torch.nn.GRU(512, 1024, batch_first=True)

        # Dense out
        self.noise_denoise_filter_1 = torch.nn.Linear(1024, dense_w)

    def forward_single(self, x_input, h0, h1, h2, h3):
        B = x_input.shape[0]
        x = self.batch_normalization_1(self.conv2d_out1_1(x_input.unsqueeze(1)))
        x = self.batch_normalization_2(self.conv2d_out2_1(x))
        x = self.batch_normalization_3(self.conv2d_out3_1(x))
        # x_conv = x.transpose(1,3).reshape((1, 1, -1, self.mel_bins))
        x_conv = x.reshape((B, 1, -1))

        x_gru, h0 = self.noise_gru_1(x_input[:, self.num_past_discard_frames :], h0)

        x = torch.concat([x_gru, x_conv], dim=-1)
        # x = torch.concat([x_conv, x_gru], dim=-1)
        x, h1 = self.noise_denoise_gru_1(x, h1)
        x, h2 = self.noise_denoise_gru_2(x, h2)
        x, h3 = self.noise_denoise_gru_3(x, h3)

        return torch.sigmoid(self.noise_denoise_filter_1(x)), h0, h1, h2, h3


if __name__ == "__main__":
    import wave
    import librosa
    # import torchaudio
    import numpy as np
    from safetensors.torch import load_file
    from tqdm import tqdm

    model = Denoiser()
    sd = load_file("./denoiser.safetensors")
    # sd["noise_denoise_filter_1.weight"] = (
    #     sd["noise_denoise_filter_1.weight"]
    #     .flatten()
    #     .reshape(sd["noise_denoise_filter_1.weight"].shape[::-1])
    #     .T
    # )
    model.load_state_dict(sd)
    del sd

    BIT16 = 32767
    sr = 48_000
    n_fft = 1920
    n_mels = 320
    hop_length = 480
    mel = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels)

    print("Memes")
    audio = librosa.load(
        "/home/mrsteyk/Documents/riot_rich_vocals.wav", sr=sr, mono=True
    )
    print(len(audio))
    if len(audio) <= 4:
        # use only first channel
        audio = audio[0]
    fft = librosa.stft(audio[: sr * 1], n_fft=n_fft, hop_length=hop_length)
    # print(np.abs(librosa.stft(np.zeros(hop_length), n_fft=n_fft, hop_length=hop_length)))
    print("fft", fft.shape, fft.dtype)
    # Will output (961, X) tensor!
    fft = np.abs(fft)
    # print(fft[:, 0])
    print("fft mag", fft.shape, fft.dtype)
    print('mel shape', mel.shape, mel.dtype, mel.dot(fft[:, 0]).shape)

    tensor = torch.zeros((1, 7, 320), dtype=torch.float32)
    # mel2f = lambda x: mel.dot(x**2)
    # tensor[0][0] = torch.tensor(mel2f(fft[:, 0]), dtype=torch.float32)
    # tensor[0][1] = torch.tensor(mel2f(fft[:, 1]), dtype=torch.float32)
    # tensor[0][2] = torch.tensor(mel2f(fft[:, 2]), dtype=torch.float32)
    # tensor[0][3] = torch.tensor(mel2f(fft[:, 3]), dtype=torch.float32)
    # tensor[0][4] = torch.tensor(mel2f(fft[:, 4]), dtype=torch.float32)
    # tensor[0][5] = torch.tensor(mel2f(fft[:, 5]), dtype=torch.float32)
    # tensor[0][6] = torch.tensor(mel2f(fft[:, 6]), dtype=torch.float32)
    h0, h1, h2, h3 = [None] * 4
    # prev_fft = np.zeros((fft.shape[0], 1), dtype=np.float32)
    prev_fft = fft[:, :1].copy()
    total_audio = np.array([], dtype=np.int16)
    # for i in tqdm(range(0, sr*1, hop_length)):
    for i in tqdm(range(fft.shape[1])):
        # fft = np.abs(librosa.stft(audio[i:i+hop_length], n_fft=n_fft, hop_length=hop_length))

        feat = mel.dot(fft[:, i]**2)
        # feat = mel.dot(fft[:, 1]**2)
        tensor[:, :-1, :] = tensor[:, 1:, :].clone()
        tensor[0][-1] = torch.tensor(feat, dtype=torch.float32)

        r, h0, h1, h2, h3 = model.forward_single(tensor, h0, h1, h2, h3)
        print(r, fft[:, i]**2)
        break

        meme = r.squeeze(0).T.cpu().detach().numpy()
        prev_fft, r = meme, np.concatenate([prev_fft, meme], axis=-1)
        # r = np.concatenate([fft[:, i-1:i], meme], axis=-1)
        # r = np.concatenate([fft[:, :1], meme], axis=-1)
        # r = meme.flatten()
        # print(r.shape, r.dtype)
        r = librosa.griffinlim(r, n_fft=n_fft, hop_length=hop_length)
        # r = librosa.istft(r, n_fft=n_fft, hop_length=hop_length)
        # print(r.shape, r.dtype)
        r = ((r * BIT16)).astype(np.int16)
        # print(r.shape)
        total_audio = np.concatenate([total_audio, r])
        # break
    print("Total", len(total_audio))
    with wave.open("out.wav", "wb") as k0k:
        k0k.setnchannels(1)
        k0k.setsampwidth(2)
        k0k.setcomptype("NONE", "not compressed")
        k0k.setframerate(sr)
        # k0k.setnframes(len(frames))
        k0k.writeframes(np.array(total_audio, dtype=np.int16).tobytes())
