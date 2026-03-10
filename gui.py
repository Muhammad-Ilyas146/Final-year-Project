# pip install streamlit diffusers peft transformers imageio

import streamlit as st
import torch
from diffusers import AnimateDiffPipeline, LCMScheduler, MotionAdapter
from diffusers.utils import export_to_gif
import imageio
import os

# Load the model weights
@st.cache(allow_output_mutation=True)
def load_model():
    adapter = MotionAdapter.from_pretrained("wangfuyun/AnimateLCM", torch_dtype=torch.float16)
    pipe = AnimateDiffPipeline.from_pretrained("emilianJR/epiCRealism", motion_adapter=adapter, torch_dtype=torch.float16)
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config, beta_schedule="linear")
    pipe.load_lora_weights("wangfuyun/AnimateLCM", weight_name="AnimateLCM_sd15_t2v_lora.safetensors", adapter_name="lcm-lora")
    pipe.set_adapters(["lcm-lora"], [0.8])
    pipe.enable_vae_slicing()
    pipe.enable_model_cpu_offload()
    return pipe

pipe = load_model()

# App layout
st.title("Animation Generator")
st.write("Create animations using the saved model weights and export them in various formats.")

# Sample prompts
sample_prompts = [
    "A modern city skyline with tall skyscrapers and colorful lights, 4k, high resolution",
    "A serene beach with palm trees and a beautiful sunset, 4k, high resolution",
    "A dense forest with sunlight filtering through the trees, 4k, high resolution",
]

prompt = st.selectbox("Choose a prompt", sample_prompts)
custom_prompt = st.text_input("Or enter your own prompt", "")
prompt = custom_prompt if custom_prompt else prompt

num_frames = st.slider("Number of frames", min_value=10, max_value=100, value=20)
guidance_scale = st.slider("Guidance scale", min_value=1.0, max_value=5.0, value=1.5)
num_inference_steps = st.slider("Number of inference steps", min_value=10, max_value=50, value=10)

if st.button("Generate Animation"):
    with st.spinner("Generating animation..."):
        output = pipe(
            prompt=prompt,
            negative_prompt="bad quality, worse quality, low resolution",
            num_frames=num_frames,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps,
            generator=torch.Generator("cpu").manual_seed(0),
        )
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
        
        st.success("Animation generated successfully!")
        
        st.write("### Download your animation")
        st.video('animation.mp4')
        
        st.write("**GIF:**")
        st.download_button(
            label="Download GIF",
            data=open("animation.gif", "rb").read(),
            file_name="animation.gif",
            mime="image/gif"
        )
        
        st.write("**MP4:**")
        st.download_button(
            label="Download MP4",
            data=open("animation.mp4", "rb").read(),
            file_name="animation.mp4",
            mime="video/mp4"
        )
        
        st.write("**AVI:**")
        st.download_button(
            label="Download AVI",
            data=open("animation.avi", "rb").read(),
            file_name="animation.avi",
            mime="video/x-msvideo"
        )
        
        st.write("**MOV:**")
        st.download_button(
            label="Download MOV",
            data=open("animation.mov", "rb").read(),
            file_name="animation.mov",
            mime="video/quicktime"
        )
