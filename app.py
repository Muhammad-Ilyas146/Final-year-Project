import streamlit as st
import torch
from diffusers import AnimateDiffPipeline, LCMScheduler, MotionAdapter
from diffusers.utils import export_to_gif
import imageio
import numpy as np
from PIL import Image

# Function to generate animation
def generate_animation(prompt, negative_prompt, num_frames, guidance_scale, num_inference_steps, seed):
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
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_frames=num_frames,
        guidance_scale=guidance_scale,
        num_inference_steps=num_inference_steps,
        generator=torch.Generator("cpu").manual_seed(seed),
    )
    
    frames_pil = output.frames
    return frames_pil

# Streamlit interface
st.title("Animation Generation with AnimateDiffPipeline")

prompt = st.text_input("Enter the prompt:", "A cozy cabin nestled in a dense forest with sunlight filtering through the trees, 4k, high resolution")
negative_prompt = st.text_input("Enter the negative prompt:", "bad quality, worse quality, low resolution")
num_frames = st.slider("Number of frames:", min_value=10, max_value=50, value=20)
guidance_scale = st.slider("Guidance scale:", min_value=1.0, max_value=2.0, value=1.5)
num_inference_steps = st.slider("Number of inference steps:", min_value=5, max_value=20, value=10)
seed = st.number_input("Seed for random generation:", value=0)

if st.button("Generate Animation"):
    with st.spinner("Generating animation..."):
        frames_pil = generate_animation(prompt, negative_prompt, num_frames, guidance_scale, num_inference_steps, seed)
        
        # Display the generated frames as an animation
        st.image(frames_pil, caption="Generated Frames", use_column_width=True)

        # Save as GIF and MP4
        gif_path = "generated_animation.gif"
        mp4_path = "generated_animation.mp4"
        export_to_gif(frames_pil, gif_path)

        frames_np = [np.array(frame) for frame in frames_pil]
        with imageio.get_writer(mp4_path, fps=5) as writer:
            for frame in frames_np:
                writer.append_data(frame)
        
        st.success("Animation generated and saved successfully!")
        st.markdown(f"[Download GIF](./{gif_path})")
        st.markdown(f"[Download MP4](./{mp4_path})")
