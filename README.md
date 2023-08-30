# Noise Supression

Architecture is loosely as follows:

```rs
// for 48k
/*
*(_DWORD *)(a1 + 16) = 480;
*(_DWORD *)(a1 + 20) = 1920;
*(_DWORD *)(a1 + 24) = 961;
*(_DWORD *)(a1 + 32) = 480;
*(_DWORD *)(a1 + 44) = 1920;
*(_DWORD *)(a1 + 48) = 6727;
*(_DWORD *)(a1 + 56) = 4805;
*(_DWORD *)(a1 + 28) = 320;

// shared
*(_DWORD *)(a1 + 52) = 2;
*(_DWORD *)(a1 + 40) = 3;
*(_DWORD *)(a1 + 36) = 7;

*/
HPARAM1 = 7
HPARAM2 = 320
DENSE_W = 961

// Conv2d block
conv2d_out1_1 = Conv2d(in_channels=1, out_channels=16, kernel_size=(3, 5), padding=(0, 2))
batch_normalization_1
conv2d_out2_1 = Conv2d(in_channels=16, out_channels=24, kernel_size=(3, 5), padding=(0, 2))
batch_normalization_2
conv2d_out3_1 = Conv2d(in_channels=24, out_channels=32, kernel_size=(3, 5), padding=(0, 2))
batch_normalization_3

// GRU block
noise_gru_1 = GRU(HPARAM2, 256)
noise_denoise_gru_1 = GRU(10496, 256)
noise_denoise_gru_2 = GRU(256, 512)
noise_denoise_gru_3 = GRU(512, 1024)

noise_denoise_filter_1 = Dense(1024, DENSE_W, WITH_BIAS, SIGMOID)

// input of shape (1, 1, HPARAM1, HPARAM2)?
x_input = x

// Conv2d's
x = batch_normalization_1(conv2d_out1_1(x))
x = batch_normalization_2(conv2d_out2_1(x))
x = batch_normalization_3(conv2d_out3_1(x))

// [1, 32, 1, 320]?
// transpose from NCHW to NWHC?
x_conv = x.transpose(1, 3).reshape((1, 1, -1))

// GRU's
// reshape to [1, 1, -1, 320]???
// cut first 12*HPARAM2 bytes?
x = x_input[0][:, 3:]
x = noise_gru_1(x)

// something happens and we have 41*x.shape[-1]
// this?
x = concat([x, x_conv], axis=-1)
x = noise_denoise_gru_1(x)
x = noise_denoise_gru_2(x)
x = noise_denoise_gru_3(x)
// Dense
x = noise_denoise_filter_1(x)
x
```
