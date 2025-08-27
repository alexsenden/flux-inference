import argparse
import os
import torch

from deepspeed.utils.zero_to_fp32 import (
    _get_fp32_state_dict_from_zero_checkpoint,
    to_torch_tensor,
)
from diffusers import FluxPipeline
from safetensors.torch import save_file, load_file

MODEL_TYPE = {"LORA": "lora", "DEEPSPEED": "deepspeed", "SAFETENSORS": "safetensors"}

LORA_WEIGHTS_NAME = "pytorch_lora_weights.safetensors"
DEEPSPEED_WEIGHTS_NAME = "pytorch_model"

DEFAULT_PROMPT = "A canola field with rows of soybeans interspersed. Grassy weeds near the top of the image."


def parse_args():
    parser = argparse.ArgumentParser(
        description="Load LoRA, DeepSpeed, or .safetensor weights for Flux and perform inference."
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        required=True,
        help="The directory of the model checkpoint.",
    )
    parser.add_argument(
        "--num_images",
        type=int,
        required=False,
        default=1,
        help="The number of images to generate per caption.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=False,
        default="./output",
        help="The directory to save the generated images to.",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        required=False,
        default="./cache",
        help="The directory to save rebuilt DeepSpeed models to.",
    )
    parser.add_argument(
        "--prompt_file",
        type=str,
        required=False,
        default=None,
        help="The path of a file containing prompts to use for inference.",
    )
    return parser.parse_args()


def get_model_type(model_dir: str):
    model_dir_files = os.listdir(model_dir)

    if LORA_WEIGHTS_NAME in model_dir_files:
        return MODEL_TYPE["LORA"]
    elif DEEPSPEED_WEIGHTS_NAME in model_dir_files:
        return MODEL_TYPE["DEEPSPEED"]
    elif any(file.endswith(".safetensors") for file in model_dir_files):
        return MODEL_TYPE["SAFETENSORS"]
    else:
        raise ValueError(f"Could not locate model in directory {model_dir}.")


# TODO: Shard the rebuilt model based on command line arg.
def rebuild_deepspeed_model(model_dir: str, cache_dir: str):
    model_name = os.path.normpath(model_dir)
    cache_path = os.path.join(cache_dir, model_name)

    if os.path.exists(cache_path):
        print(
            f"INFO: Found cached DeepSpeed model at {cache_path}. Using cached model.",
            flush=True,
        )
        return load_file(os.path.join(cache_path, "flux_model.safetensors"))
    else:
        print(
            f"INFO: Rebuilding DeepSpeed model from checkpoint at {model_dir}.",
            flush=True,
        )
        os.makedirs(cache_path, exist_ok=True)
        state_dict = to_torch_tensor(
            _get_fp32_state_dict_from_zero_checkpoint(
                model_dir, exclude_frozen_parameters=False
            )
        )
        save_file(state_dict, os.path.join(cache_path, "flux_model.safetensors"))
        print(f"INFO: Saved rebuilt model to {cache_path}.", flush=True)
        return state_dict


def load_states(model_type: str, model_dir: str, cache_dir: str = None):
    # If DeepSpeed, check cache for model. Otherwise, rebuild from checkpoint.
    if model_type == MODEL_TYPE["DEEPSPEED"]:
        return rebuild_deepspeed_model(model_dir, cache_dir)
    if model_type == MODEL_TYPE["LORA"]:
        return os.path.join(model_dir, LORA_WEIGHTS_NAME)
    if model_type == MODEL_TYPE["SAFETENSORS"]:
        return load_file(
            os.path.join(
                model_dir,
                next(
                    file
                    for file in os.listdir(model_dir)
                    if file.endswith(".safetensors")
                ),
            )
        )


def load_prompts(prompt_file: str):
    if prompt_file is None:
        return [DEFAULT_PROMPT]
    else:
        with open(prompt_file, "r") as f:
            prompts = [line.strip() for line in f if line.strip()]
        return prompts if prompts else [DEFAULT_PROMPT]


def load_pipeline():
    return FluxPipeline.from_pretrained(
        "black-forest-labs/FLUX.1-dev",
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )


def run_inference(
    pipeline, num_images: int, output_dir: str, prompt: str, prompt_index: int
):
    os.makedirs(output_dir, exist_ok=True)
    generator = torch.Generator("cpu").manual_seed(42)

    print(f"INFO: Generating {num_images} images for prompt: '{prompt}'", flush=True)
    for i in range(num_images):
        image = pipeline(
            prompt,
            height=512,
            width=512,
            guidance_scale=3.5,
            num_inference_steps=28,
            max_sequence_length=512,
            generator=generator,
        ).images[0]

        image_filename = f"prompt-{prompt_index}_{i}.png"
        image.save(os.path.join(output_dir, image_filename))
        print(f"INFO: Saved {image_filename} to {output_dir}", flush=True)


def main():
    args = parse_args()

    model_type = get_model_type(args.model_dir)
    print(f"INFO: Detected model type: {model_type}", flush=True)

    pipeline = load_pipeline()
    states = load_states(model_type, args.model_dir, args.cache_dir)

    if model_type in [MODEL_TYPE["DEEPSPEED"], MODEL_TYPE["SAFETENSORS"]]:
        pipeline.transformer.load_state_dict(states)
    elif model_type == MODEL_TYPE["LORA"]:
        pipeline.load_lora_weights(states)

    prompts = load_prompts(args.prompt_file)

    for index, prompt in enumerate(prompts):
        run_inference(
            pipeline,
            args.num_images,
            args.output_dir,
            prompt=prompt,
            prompt_index=index,
        )


main()
