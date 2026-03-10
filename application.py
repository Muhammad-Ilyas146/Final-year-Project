import streamlit as st
import torch
from diffusers import AnimateDiffPipeline, LCMScheduler, MotionAdapter
from diffusers.utils import export_to_gif
import imageio
import numpy as np
from PIL import Image
import io

# Function to generate animation based on the prompt
def generate_animation(prompt, negative_prompt, num_frames, guidance_scale, num_inference_steps, seed):
    adapter = MotionAdapter.from_pretrained("wangfuyun/AnimateLCM", torch_dtype=torch.float16)
    pipe = AnimateDiffPipeline.from_pretrained("emilianJR/epiCRealism", motion_adapter=adapter, torch_dtype=torch.float16)
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config, beta_schedule="linear")

    pipe.load_lora_weights("wangfuyun/AnimateLCM", weight_name="AnimateLCM_sd15_t2v_lora.safetensors", adapter_name="lcm-lora")
    pipe.set_adapters(["lcm-lora"], [0.8])
    
    pipe.enable_vae_slicing()
    pipe.enable_model_cpu_offload()
    
    generator = torch.Generator("cpu").manual_seed(seed)
    output = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_frames=num_frames,
        guidance_scale=guidance_scale,
        num_inference_steps=num_inference_steps,
        generator=generator,
    )
    
    
    frames_pil = output.frames[0]
    return frames_pil

# Function to save frames as GIF
def save_gif(frames_pil):
    with io.BytesIO() as output:
        export_to_gif(frames_pil, output)
        return output.getvalue()

# Function to save frames as MP4
def save_mp4(frames_pil):
    frames_np = [np.array(frame) for frame in frames_pil]
    with io.BytesIO() as output:
        with imageio.get_writer(output, format='mp4', fps=10) as writer:
            for frame in frames_np:
                writer.append_data(frame)
        return output.getvalue()

# Streamlit App
st.title("Animation Generator")

st.sidebar.header("Configuration")
prompt = st.sidebar.text_area("Prompt", value="A beautiful hijabi girl smiling, 4k, high resolution")
negative_prompt = st.sidebar.text_area("Negative Prompt", value="bad quality, worse quality, low resolution")
num_frames = st.sidebar.number_input("Number of Frames", value=20, min_value=1)
guidance_scale = st.sidebar.slider("Guidance Scale", min_value=0.0, max_value=10.0, value=1.5, step=0.1)
num_inference_steps = st.sidebar.number_input("Number of Inference Steps", value=10, min_value=1)
seed = st.sidebar.number_input("Seed", value=0, min_value=0)

if st.sidebar.button("Generate Animation"):
    with st.spinner("Generating animation..."):
        frames_pil = generate_animation(prompt, negative_prompt, num_frames, guidance_scale, num_inference_steps, seed)
        gif = save_gif(frames_pil)
        mp4 = save_mp4(frames_pil)
        
        st.success("Animation generated successfully!")
        
        st.subheader("Generated Animation (GIF)")
        st.image(gif, format="gif")
        
        st.subheader("Download Animation")
        st.download_button("Download GIF", data=gif, file_name="animation.gif", mime="image/gif")
        st.download_button("Download MP4", data=mp4, file_name="animation.mp4", mime="video/mp4")

# Sample prompts
st.sidebar.header("Sample Prompts")
sample_prompts = [
    "A beautiful hijabi girl smiling, 4k, high resolution",
    "A futuristic cityscape, night time, neon lights",
    "A serene mountain landscape, sunrise, high resolution",
]

for i, sample_prompt in enumerate(sample_prompts):
    if st.sidebar.button(f"Use Sample Prompt {i+1}"):
        st.sidebar.text_area("Prompt", value=sample_prompt, key=f"prompt_{i+1}")

st.sidebar.markdown("---")
st.sidebar.write("Created by OpenAI's GPT-4")
