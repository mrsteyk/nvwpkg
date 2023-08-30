import numpy as np
import tch_inference

m = {
    "batch_normalization_2_gamma": (0, 0),
    "batch_normalization_2_mean": (96, 24),
    "batch_normalization_3_beta": (192, 48),
    "noise_denoise_gru_2_1_rweights": (320, 80),
    "conv2d_out3_1_weights": (3146048, 786512),
    "noise_denoise_gru_2_1_weights": (3192128, 798032),
    "conv2d_out2_1_bias": (4764992, 1191248),
    "batch_normalization_1_gamma": (4765088, 1191272),
    "noise_denoise_filter_1_weights": (4765152, 1191288),
    "noise_denoise_gru_3_1_rweights": (8701408, 2175352),
    "batch_normalization_1_var": (21284320, 5321080),
    "noise_denoise_gru_3_1_bias": (21284384, 5321096),
    "noise_gru_1_weights": (21308960, 5327240),
    "noise_denoise_filter_1_bias": (22292000, 5573000),
    "batch_normalization_2_beta": (22295844, 5573961),
    "batch_normalization_1_mean": (22295940, 5573985),
    "batch_normalization_1_beta": (22296004, 5574001),
    "batch_normalization_2_var": (22296068, 5574017),
    "conv2d_out3_1_bias": (22296164, 5574041),
    "batch_normalization_3_mean": (22296292, 5574073),
    "noise_denoise_gru_1_1_weights": (22296420, 5574105),
    "batch_normalization_3_gamma": (54540132, 13635033),
    "conv2d_out1_1_weights": (54540260, 13635065),
    "noise_gru_1_rweights": (54541220, 13635305),
    "noise_denoise_gru_1_1_bias": (55327652, 13831913),
    "noise_denoise_gru_2_1_bias": (55333796, 13833449),
    "batch_normalization_3_var": (55346084, 13836521),
    "conv2d_out1_1_bias": (55346212, 13836553),
    "noise_gru_1_bias": (55346276, 13836569),
    "noise_denoise_gru_1_1_rweights": (55352420, 13838105),
    "conv2d_out2_1_weights": (56138852, 14034713),
    "noise_denoise_gru_3_1_weights": (56161892, 14040473),
}

# sd_sizes = {
#     "conv2d_out1_1.weight": torch.Size([16, 1, 3, 5]),
#     "conv2d_out1_1.bias": torch.Size([16]),
#     "batch_normalization_1.weight": torch.Size([16]),
#     "batch_normalization_1.bias": torch.Size([16]),
#     "batch_normalization_1.running_mean": torch.Size([16]),
#     "batch_normalization_1.running_var": torch.Size([16]),
#     "batch_normalization_1.num_batches_tracked": torch.Size([]),
#     "conv2d_out2_1.weight": torch.Size([24, 16, 3, 5]),
#     "conv2d_out2_1.bias": torch.Size([24]),
#     "batch_normalization_2.weight": torch.Size([24]),
#     "batch_normalization_2.bias": torch.Size([24]),
#     "batch_normalization_2.running_mean": torch.Size([24]),
#     "batch_normalization_2.running_var": torch.Size([24]),
#     "batch_normalization_2.num_batches_tracked": torch.Size([]),
#     "conv2d_out3_1.weight": torch.Size([32, 24, 3, 5]),
#     "conv2d_out3_1.bias": torch.Size([32]),
#     "batch_normalization_3.weight": torch.Size([32]),
#     "batch_normalization_3.bias": torch.Size([32]),
#     "batch_normalization_3.running_mean": torch.Size([32]),
#     "batch_normalization_3.running_var": torch.Size([32]),
#     "batch_normalization_3.num_batches_tracked": torch.Size([]),
#     "noise_gru_1.weight_ih_l0": torch.Size([768, 320]),
#     "noise_gru_1.weight_hh_l0": torch.Size([768, 256]),
#     "noise_gru_1.bias_ih_l0": torch.Size([768]),
#     "noise_gru_1.bias_hh_l0": torch.Size([768]),
#     "noise_denoise_gru_1.weight_ih_l0": torch.Size([768, 10496]),
#     "noise_denoise_gru_1.weight_hh_l0": torch.Size([768, 256]),
#     "noise_denoise_gru_1.bias_ih_l0": torch.Size([768]),
#     "noise_denoise_gru_1.bias_hh_l0": torch.Size([768]),
#     "noise_denoise_gru_2.weight_ih_l0": torch.Size([1536, 256]),
#     "noise_denoise_gru_2.weight_hh_l0": torch.Size([1536, 512]),
#     "noise_denoise_gru_2.bias_ih_l0": torch.Size([1536]),
#     "noise_denoise_gru_2.bias_hh_l0": torch.Size([1536]),
#     "noise_denoise_gru_3.weight_ih_l0": torch.Size([3072, 512]),
#     "noise_denoise_gru_3.weight_hh_l0": torch.Size([3072, 1024]),
#     "noise_denoise_gru_3.bias_ih_l0": torch.Size([3072]),
#     "noise_denoise_gru_3.bias_hh_l0": torch.Size([3072]),
#     "noise_denoise_filter_1.weight": torch.Size([961, 1024]),
#     "noise_denoise_filter_1.bias": torch.Size([961]),
# }

kek = np.memmap("./parse/weights.raw", dtype=np.float32)

sd = {}

for k in m.keys():
    start_id = m[k][-1]
    if k.startswith("batch_normalization_"):
        # BatchNorm2d logic...
        # "batch_normalization_1.weight": torch.Size([16]),
        # "batch_normalization_1.bias": torch.Size([16]),
        # "batch_normalization_1.running_mean": torch.Size([16]),
        # "batch_normalization_1.running_var": torch.Size([16]),
        # "batch_normalization_1.num_batches_tracked": torch.Size([]),
        k = (
            k.replace("_gamma", ".weight")
            .replace("_mean", ".running_mean")
            .replace("_var", ".running_var")
            .replace("_beta", ".bias")
        )
        if k.startswith("batch_normalization_1"):
            ln = 16
        elif k.startswith("batch_normalization_2"):
            ln = 24
        elif k.startswith("batch_normalization_3"):
            ln = 32
        sd[k] = kek[start_id : start_id + ln]
    elif k.startswith("noise_gru_1") or k.startswith("noise_denoise_gru"):
        # "noise_gru_1.weight_ih_l0": torch.Size([768, 320]), # 245760
        # "noise_gru_1.weight_hh_l0": torch.Size([768, 256]), # 196608
        # "noise_gru_1.bias_ih_l0": torch.Size([768]),
        # "noise_gru_1.bias_hh_l0": torch.Size([768]),
        # "noise_denoise_gru_1.weight_ih_l0": torch.Size([768, 10496]),
        # "noise_denoise_gru_1.weight_hh_l0": torch.Size([768, 256]),
        # "noise_denoise_gru_1.bias_ih_l0": torch.Size([768]),
        # "noise_denoise_gru_1.bias_hh_l0": torch.Size([768]),
        # "noise_denoise_gru_2.weight_ih_l0": torch.Size([1536, 256]),
        # "noise_denoise_gru_2.weight_hh_l0": torch.Size([1536, 512]),
        # "noise_denoise_gru_2.bias_ih_l0": torch.Size([1536]),
        # "noise_denoise_gru_2.bias_hh_l0": torch.Size([1536]),
        # "noise_denoise_gru_3.weight_ih_l0": torch.Size([3072, 512]),
        # "noise_denoise_gru_3.weight_hh_l0": torch.Size([3072, 1024]),
        # "noise_denoise_gru_3.bias_ih_l0": torch.Size([3072]),
        # "noise_denoise_gru_3.bias_hh_l0": torch.Size([3072]),
        # ---
        # Name: "noise_gru_1_weights"|245760 = noise_gru_1.weight_ih_l0
        # Name: "noise_gru_1_rweights"|196608 = noise_gru_1.weight_hh_l0
        # Name: "noise_gru_1_bias"|1536 = 768*2
        if k.startswith("noise_gru_1"):
            wih = 768 * 320
            wihs = (768, 320)
            rih = 768 * 256
            rihs = (768, 256)
            bias = 768
        else:
            n = k[len("noise_denoise_gru_")]
            k = k.replace("_1_1", "_1")
            k = k.replace("_2_1", "_2")
            k = k.replace("_3_1", "_3")
            if n == "1":
                wih = 8060928
                wihs = (768, 10496)
                rih = 196608
                rihs = (768, 256)
                bias = 768
            elif n == "2":
                wih = 393216
                wihs = (1536, 256)
                rih = 786432
                rihs = (1536, 512)
                bias = 1536
            elif n == "3":
                wih = 1572864
                wihs = (3072, 512)
                rih = 3145728
                rihs = (3072, 1024)
                bias = 3072
            else:
                raise
        if k.endswith("_bias"):
            # TODO: figure out the sequence
            bk = k.replace("_bias", "")
            sd[bk + ".bias_ih_l0"] = kek[start_id : start_id + bias]
            sd[bk + ".bias_hh_l0"] = kek[start_id + bias : start_id + bias + bias]
        else:
            # weight or rweight
            rweight = k.endswith("_rweights")
            k = k.replace("_weights", ".weight_ih_l0").replace(
                "_rweights", ".weight_hh_l0"
            )
            sd[k] = (
                kek[start_id : start_id + rih].reshape(rihs)
                if rweight
                else kek[start_id : start_id + wih].reshape(wihs)
            )
    elif k.startswith("conv2d"):
        # "conv2d_out1_1.weight": torch.Size([16, 1, 3, 5]), = 16*15 = 240
        # "conv2d_out1_1.bias": torch.Size([16]),
        # ---
        # Name: "conv2d_out1_1_weights"|240
        # Name: "conv2d_out1_1_bias"|16
        k = k.replace("_weights", ".weight").replace("_bias", ".bias")
        isb = k.endswith("bias")
        if k.startswith("conv2d_out1_1"):
            s = 240
            cs = (16, 1, 3, 5)
            b = 16
        elif k.startswith("conv2d_out2_1"):
            s = 5760
            cs = (24, 16, 3, 5)
            b = 24
        elif k.startswith("conv2d_out3_1"):
            s = 11520
            cs = (32, 24, 3, 5)
            b = 32
        else:
            raise
        sd[k] = (
            np.transpose(kek[start_id : start_id + s].reshape(cs[::-1]))
            if not isb
            else kek[start_id : start_id + b]
        )
    elif k.startswith("noise_denoise_filter_1"):
        # TODO: figure out if it's transposed or not
        # "noise_denoise_filter_1.weight": torch.Size([961, 1024]),
        # "noise_denoise_filter_1.bias": torch.Size([961]),
        w = 984064
        ws = (961, 1024)
        b = 961
        k = k.replace("_weights", ".weight").replace("_bias", ".bias")
        isb = k.endswith("bias")
        sd[k] = (
            kek[start_id : start_id + w].reshape(ws)
            if not isb
            else kek[start_id : start_id + b]
        )
    else:
        print(k)
        raise

import torch  # noqa

sd = {k: torch.tensor(sd[k]).contiguous() for k in sd.keys()}

print(sd.keys())

import tch_inference  # noqa

model = tch_inference.Denoiser()
r = model.load_state_dict(sd, strict=False)
print(r)

from safetensors.torch import save_file  # noqa

save_file(sd, "denoiser.safetensors")
