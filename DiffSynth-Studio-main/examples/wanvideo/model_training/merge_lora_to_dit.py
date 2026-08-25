import argparse
import os

import torch
from safetensors.torch import save_file

from diffsynth.diffusion.training_module import DiffusionTrainingModule
from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "True"



def main():
   
    pipe = WanVideoPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    redirect_common_files=False,
    model_configs=[
        ModelConfig(
            model_id="LOCAL",
            origin_file_pattern="/cache/yunfeng/Wan2.2/models_t5_umt5-xxl-enc-bf16.pth",
        ),
        ModelConfig(
            model_id="LOCAL",
            origin_file_pattern="/cache/yunfeng/Wan2.2/diffusion_pytorch_model*.safetensors",
        ),
        ModelConfig(
            model_id="LOCAL",
            origin_file_pattern="/cache/yunfeng/Wan2.2/Wan2.2_VAE.pth",
        ),
    ],
    tokenizer_config=ModelConfig(
        model_id="LOCAL",
        origin_file_pattern="/cache/yunfeng/Wan2.2/google/umt5-xxl/",
    ),
)

    if pipe.dit is None:
        raise ValueError("No DIT model was loaded. Please check --model_paths or --model_id_with_origin_paths.")

    _pre_l1 = sum(p.detach().float().abs().sum().item() for p in pipe.dit.parameters())
    pipe.load_lora(pipe.dit, "/cache/yunfeng/eccv/lora1_gaussion/step-1000.safetensors", alpha=1.0, hotload=False)
    print("LoRA fuse 后相对 fuse 前是否有参数变化:", _pre_l1 != sum(p.detach().float().abs().sum().item() for p in pipe.dit.parameters()))
    state_dict = {name: weight.detach().cpu() for name, weight in pipe.dit.state_dict().items()}

    print(f"Saving merged DIT weights")
    os.makedirs(os.path.dirname(os.path.abspath("/cache/yunfeng/eccv/lora1_gaussion/final.pth")), exist_ok=True)
    torch.save(state_dict, "/cache/yunfeng/eccv/lora1_gaussion/final.pth")
    print(f"Merged DIT weights saved")

if __name__ == "__main__":
    main()
