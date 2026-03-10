import torch
from diffusers import AnimateDiffPipeline, LCMScheduler, MotionAdapter
from diffusers.utils import export_to_gif
import imageio

# Load the motion adapter and pipeline
adapter = MotionAdapter.from_pretrained("wangfuyun/AnimateLCM", torch_dtype=torch.float16)
pipe = AnimateDiffPipeline.from_pretrained("emilianJR/epiCRealism", motion_adapter=adapter, torch_dtype=torch.float16)
pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config, beta_schedule="linear")

# Load LoRA weights
pipe.load_lora_weights("wangfuyun/AnimateLCM", weight_name="AnimateLCM_sd15_t2v_lora.safetensors", adapter_name="lcm-lora")
pipe.set_adapters(["lcm-lora"], [0.8])

# Enable VAE slicing and model CPU offload
pipe.enable_vae_slicing()
pipe.enable_model_cpu_offload()

# Generate animation
output = pipe(
    prompt="A modern city skyline with tall skyscrapers and colorful lights, 4k, high resolution",
    negative_prompt="bad quality, worse quality, low resolution",
    num_frames=20,
    guidance_scale=1.5,
    num_inference_steps=10,
    generator=torch.Generator("cpu").manual_seed(0),
)

# Save the model weights
torch.save(pipe.state_dict(), "model_weights.pth")

# Export the frames to various formats
frames = output.frames[0]

# Save as GIF
export_to_gif(frames, "animation.gif")

# Save as MP4
with imageio.get_writer('animation.mp4', fps=10) as writer:
    for frame in frames:
        writer.append_data(frame)

# Save as AVI
with imageio.get_writer('animation.avi', fps=10, codec='avi') as writer:
    for frame in frames:
        writer.append_data(frame)

# Save as MOV
with imageio.get_writer('animation.mov', fps=10, codec='mov') as writer:
    for frame in frames:
        writer.append_data(frame)
