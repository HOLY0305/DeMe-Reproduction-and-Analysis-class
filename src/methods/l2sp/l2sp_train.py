import argparse
import copy
import hashlib
import inspect
import json
import logging
import math
import os
from pathlib import Path
from typing import Optional
import random
import time
import accelerate
import datasets
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from datasets import load_dataset
from huggingface_hub import HfFolder, Repository, create_repo, whoami
from packaging import version
from torchvision import transforms
from tqdm.auto import tqdm

#from diffusers import *

#import unconditional_image_generation.diffusers as diffusers
import diffusers
from diffusers import DDPMPipeline, DDPMScheduler, UNet2DModel
from diffusers.optimization import get_scheduler
from diffusers.training_utils import EMAModel
from diffusers.utils import check_min_version, is_accelerate_version, is_tensorboard_available, is_wandb_available
from diffusers.utils.import_utils import is_xformers_available
from deme_contracts import (
    checkpoint_step_from_path,
    epochs_for_optimizer_updates,
    optimizer_updates_per_epoch,
    OptimizerStepLimit,
    teacher_forward_no_grad,
    trainable_gradient_report,
    snapshot_trainable_parameters,
    trainable_parameter_update_report,
)



def relation_kd_loss(s_feat, t_feat, reweight=None):
    # b x c x w x h
    (b, c, w, h) = s_feat.shape
    s_feat = s_feat.reshape(b, c, -1)
    s_feat_t = s_feat.permute(0, 2, 1)
    (b, c, w, h) = t_feat.shape
    t_feat = t_feat.reshape(b, c, -1)
    t_feat_t = t_feat.permute(0, 2, 1)
    
    s_relation = torch.bmm(s_feat_t, s_feat)
    t_relation = torch.bmm(t_feat_t, t_feat)
    s_relation = torch.nn.functional.normalize(s_relation, 2)
    t_relation = torch.nn.functional.normalize(t_relation, 2)
    if reweight is not None:
        # relation - > batchsize x patch_len x patch_len
        reweight = reweight.unsqueeze(-1).unsqueeze(-1)
        #print(reweight.shape, s_relation.shape)
        loss = (s_relation - t_relation) ** 2 * reweight
        loss = loss.sum() ** 0.5
        return loss
    return torch.dist(s_relation, t_relation)


# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.15.0.dev0")

logger = get_logger(__name__, log_level="INFO")


def _extract_into_tensor(arr, timesteps, broadcast_shape):
    """
    Extract values from a 1-D numpy array for a batch of indices.

    :param arr: the 1-D numpy array.
    :param timesteps: a tensor of indices into the array to extract.
    :param broadcast_shape: a larger shape of K dimensions with the batch
                            dimension equal to the length of timesteps.
    :return: a tensor of shape [batch_size, 1, ...] where the shape has K dims.
    """
    if not isinstance(arr, torch.Tensor):
        arr = torch.from_numpy(arr)
    res = arr[timesteps].float().to(timesteps.device)
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res.expand(broadcast_shape)


def parse_args():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
        help=(
            "The name of the Dataset (from the HuggingFace hub) to train on (could be your own, possibly private,"
            " dataset). It can also be a path pointing to a local copy of a dataset in your filesystem,"
            " or to a folder containing files that HF Datasets can understand."
        ),
    )
    parser.add_argument(
        "--dataset_config_name",
        type=str,
        default=None,
        help="The config of the Dataset, leave as None if there's only one config.",
    )
    parser.add_argument(
        "--init",
        type=str,
        default=None,
        help="initialization from baseline model",
    )
    parser.add_argument(
        "--model_config_name_or_path",
        type=str,
        default=None,
        help="The config of the UNet model to train, leave as None to use standard DDPM configuration.",
    )
    parser.add_argument(
        "--teacher_config_name_or_path",
        type=str,
        default=None,
        help="The config of the teacher UNet Model.",
    )
    parser.add_argument(
        "--train_data_dir",
        type=str,
        default=None,
        help=(
            "A folder containing the training data. Folder contents must follow the structure described in"
            " https://huggingface.co/docs/datasets/image_dataset#imagefolder. In particular, a `metadata.jsonl` file"
            " must exist to provide the captions for the images. Ignored if `dataset_name` is specified."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="ddpm-model-64",
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument("--overwrite_output_dir", action="store_true")
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="The directory where the downloaded models and datasets will be stored.",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=64,
        help=(
            "The resolution for input images, all the images in the train/validation dataset will be resized to this"
            " resolution"
        ),
    )
    parser.add_argument(
        "--kd_low",
        type=int,
        help=(
            "The lowest step for this model in knowledge distillation"
        ),
    )
    parser.add_argument(
        "--kd_high",
        type=int,
        help=(
            "The highest step for this model in knowledge distillation"
        ),
    )
    parser.add_argument(
        "--kd_global_ratio",
        type=float,
        help=(
            "the ratio of global knowledge distillation, instead of sampling steps from [kd_low, kd_high]"
        ),
        default=0.5,
    )
    parser.add_argument(
        "--center_crop",
        default=False,
        action="store_true",
        help=(
            "Whether to center crop the input images to the resolution. If not set, the images will be randomly"
            " cropped. The images will be resized to the resolution first before cropping."
        ),
    )
    parser.add_argument(
        "--random_flip",
        default=False,
        action="store_true",
        help="whether to randomly flip images horizontally",
    )
    parser.add_argument(
        "--train_batch_size", type=int, default=16, help="Batch size (per device) for the training dataloader."
    )
    parser.add_argument(
        "--eval_batch_size", type=int, default=8, help="The number of images to generate for evaluation."
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=0,
        help=(
            "The number of subprocesses to use for data loading. 0 means that the data will be loaded in the main"
            " process."
        ),
    )
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--save_images_epochs", type=int, default=1, help="How often to save images during training.")
    parser.add_argument("--smoke_test", action="store_true", help="Skip generated image previews during a minimal smoke test.")
    parser.add_argument(
        "--save_model_epochs", type=int, default=10, help="How often to save the model during training."
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--mid_channel_num",
        type=int,
        default=512,
        help="the channel number of the middle layers in the Unet, default as 256 for ddpm models",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="cosine",
        help=(
            'The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial",'
            ' "constant", "constant_with_warmup"]'
        ),
    )
    parser.add_argument(
        "--lr_warmup_steps", type=int, default=500, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument(
        "--lr_total_steps",
        type=int,
        default=None,
        help="Optional scheduler horizon; used only to keep an interrupted preflight's scheduler identical on resume.",
    )
    parser.add_argument("--adam_beta1", type=float, default=0.95, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--adam_beta2", type=float, default=0.999, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument(
        "--adam_weight_decay", type=float, default=1e-6, help="Weight decay magnitude for the Adam optimizer."
    )
    parser.add_argument("--adam_epsilon", type=float, default=1e-08, help="Epsilon value for the Adam optimizer.")
    parser.add_argument(
        "--use_ema",
        action="store_true",
        help="Whether to use Exponential Moving Average for the final model weights.",
    )
    parser.add_argument("--ema_inv_gamma", type=float, default=1.0, help="The inverse gamma value for the EMA decay.")
    parser.add_argument("--ema_power", type=float, default=3 / 4, help="The power value for the EMA decay.")
    parser.add_argument("--ema_max_decay", type=float, default=0.9999, help="The maximum decay magnitude for EMA.")
    parser.add_argument("--push_to_hub", action="store_true", help="Whether or not to push the model to the Hub.")
    parser.add_argument("--hub_token", type=str, default=None, help="The token to use to push to the Model Hub.")
    parser.add_argument(
        "--hub_model_id",
        type=str,
        default=None,
        help="The name of the repository to keep in sync with the local `output_dir`.",
    )
    parser.add_argument(
        "--hub_private_repo", action="store_true", help="Whether or not to create a private repository."
    )
    parser.add_argument(
        "--logger",
        type=str,
        default="tensorboard",
        choices=["tensorboard", "wandb", "none"],
        help=(
            "Whether to use [tensorboard](https://www.tensorflow.org/tensorboard) or [wandb](https://www.wandb.ai)"
            " for experiment tracking and logging of model metrics and model checkpoints"
        ),
    )
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help=(
            "[TensorBoard](https://www.tensorflow.org/tensorboard) log directory. Will default to"
            " *output_dir/runs/**CURRENT_DATETIME_HOSTNAME***."
        ),
    )
    parser.add_argument("--local_rank", type=int, default=-1, help="For distributed training: local_rank")
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default="no",
        choices=["no", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose"
            "between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >= 1.10."
            "and an Nvidia Ampere GPU."
        ),
    )
    parser.add_argument(
        "--prediction_type",
        type=str,
        default="epsilon",
        choices=["epsilon", "sample"],
        help="Whether the model should predict the 'epsilon'/noise error or directly the reconstructed image 'x0'.",
    )
    parser.add_argument("--ddpm_num_steps", type=int, default=1000)
    parser.add_argument("--ddpm_num_inference_steps", type=int, default=100)
    parser.add_argument("--ddpm_beta_schedule", type=str, default="linear")
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=500,
        help=(
            "Save a checkpoint of the training state every X updates. These checkpoints are only suitable for resuming"
            " training using `--resume_from_checkpoint`."
        ),
    )
    parser.add_argument(
        "--checkpoints_total_limit",
        type=int,
        default=None,
        help=(
            "Max number of checkpoints to store. Passed as `total_limit` to the `Accelerator` `ProjectConfiguration`."
            " See Accelerator::save_state https://huggingface.co/docs/accelerate/package_reference/accelerator#accelerate.Accelerator.save_state"
            " for more docs"
        ),
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help=(
            "Whether training should be resumed from a previous checkpoint. Use a path saved by"
            ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
        ),
    )
    parser.add_argument(
        "--enable_xformers_memory_efficient_attention", action="store_true", help="Whether or not to use xformers."
    )

    parser.add_argument(
        "--fid_num_images", type=int, default=2000)
    parser.add_argument("--num_iters", type=int, default=10000)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed Python, NumPy, Torch and the shuffled training DataLoader.",
    )

    parser.add_argument(
        "--kd_mid_layer",
        action="store_true",
        help="Whether to use kd mid layer to adapt kd loss",
    )

    parser.add_argument(
        "--add_lora_layer",
        action="store_true",
        help="Whether to use kd mid layer to adapt kd loss",
    )
    parser.add_argument(
        "--full_unet_finetune",
        action="store_true",
        help="Train the complete U-Net together with the identity-initialized DeMe channel-wise projections.",
    )
    parser.add_argument(
        "--anchor_lambda",
        type=float,
        default=1e-6,
        help="L2-SP coefficient: add 0.5 * lambda * sum((student_parameter - initial_student_parameter)^2).",
    )

    args = parser.parse_args()
    if args.num_iters < 1:
        raise ValueError("--num_iters must be at least 1")
    if args.gradient_accumulation_steps < 1:
        raise ValueError("--gradient_accumulation_steps must be at least 1")
    if args.checkpointing_steps < 1:
        raise ValueError("--checkpointing_steps must be at least 1")
    if args.anchor_lambda <= 0:
        raise ValueError("This L2-SP trainer requires a strictly positive --anchor_lambda")
    if args.lr_total_steps is not None and args.lr_total_steps < 1:
        raise ValueError("--lr_total_steps must be positive when provided")
    if args.full_unet_finetune and not args.add_lora_layer:
        raise ValueError("--full_unet_finetune requires --add_lora_layer to preserve DeMe channel-wise projections")
    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank

    if args.dataset_name is None and args.train_data_dir is None:
        raise ValueError("You must specify either a dataset name from the hub or a train data directory.")

    return args


def get_full_repo_name(model_id: str, organization: Optional[str] = None, token: Optional[str] = None):
    if token is None:
        token = HfFolder.get_token()
    if organization is None:
        username = whoami(token)["name"]
        return f"{username}/{model_id}"
    else:
        return f"{organization}/{model_id}"


def anchor_state_sha256(anchor_state):
    digest = hashlib.sha256()
    for name in sorted(anchor_state):
        value = anchor_state[name].detach().to(device="cpu").contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def load_or_create_anchor_reference(model, args, accelerator):
    """Persist the initial Student trainable parameters, including new projections.

    This file lives beside the Accelerate checkpoints so a resumed run never
    anchors to the resumed Student or to the frozen Teacher/EMA shadow model.
    """
    named_parameters = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    if not named_parameters:
        raise RuntimeError("L2-SP requires at least one trainable Student parameter")
    anchor_path = Path(args.output_dir) / "anchor_reference.pt"
    metadata_path = Path(args.output_dir) / "anchor_reference.json"
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        if anchor_path.exists():
            anchor_state = torch.load(str(anchor_path), map_location="cpu")
        else:
            if args.resume_from_checkpoint:
                raise FileNotFoundError(
                    f"Cannot resume L2-SP training without its original anchor reference: {anchor_path}"
                )
            anchor_state = {
                name: parameter.detach().to(device="cpu").clone()
                for name, parameter in named_parameters.items()
            }
            temporary_path = anchor_path.with_suffix(".pt.tmp")
            torch.save(anchor_state, str(temporary_path))
            os.replace(str(temporary_path), str(anchor_path))
            initial_squared_distance = 0.0
            if metadata_path.exists():
                raise FileExistsError(f"Unexpected stale L2-SP metadata at {metadata_path}")
            metadata = {
                "anchor_parameter_count": sum(value.numel() for value in anchor_state.values()),
                "anchor_tensor_count": len(anchor_state),
                "anchor_lambda": args.anchor_lambda,
                "initial_squared_distance": initial_squared_distance,
                "initial_anchor_loss": 0.5 * args.anchor_lambda * initial_squared_distance,
                "scope": "trainable Student parameters only; full U-Net plus inserted projections",
                "excludes": ["Teacher", "EMA shadow parameters", "optimizer state"],
                "logical_anchor_sha256": anchor_state_sha256(anchor_state),
            }
            metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    accelerator.wait_for_everyone()
    if not accelerator.is_main_process:
        anchor_state = torch.load(str(anchor_path), map_location="cpu")

    if not metadata_path.exists():
        raise FileNotFoundError(f"L2-SP anchor metadata is missing: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if float(metadata.get("anchor_lambda", -1.0)) != args.anchor_lambda:
        raise RuntimeError("L2-SP lambda differs from the saved anchor reference metadata")
    if metadata.get("logical_anchor_sha256") != anchor_state_sha256(anchor_state):
        raise RuntimeError("L2-SP anchor reference content hash does not match its metadata")

    if set(anchor_state) != set(named_parameters):
        missing = sorted(set(named_parameters) - set(anchor_state))
        unexpected = sorted(set(anchor_state) - set(named_parameters))
        raise RuntimeError(f"L2-SP anchor parameter names differ; missing={missing[:8]}, unexpected={unexpected[:8]}")
    for name, parameter in named_parameters.items():
        reference = anchor_state[name]
        if tuple(reference.shape) != tuple(parameter.shape) or reference.dtype != parameter.dtype:
            raise RuntimeError(
                f"L2-SP anchor shape/dtype mismatch for {name}: "
                f"{tuple(reference.shape)}/{reference.dtype} != {tuple(parameter.shape)}/{parameter.dtype}"
            )
    return anchor_state, anchor_path, metadata_path


def main(args):
    if args.seed is not None:
        set_seed(args.seed)

    logging_dir = os.path.join(args.output_dir, args.logging_dir)

    accelerator_project_config = ProjectConfiguration(total_limit=args.checkpoints_total_limit)

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=None if args.logger == "none" else args.logger,
        project_dir=logging_dir,
        project_config=accelerator_project_config,
    )

    if args.logger == "tensorboard":
        if not is_tensorboard_available():
            raise ImportError("Make sure to install tensorboard if you want to use it for logging during training.")

    elif args.logger == "wandb":
        if not is_wandb_available():
            raise ImportError("Make sure to install wandb if you want to use it for logging during training.")
        import wandb

    # `accelerate` 0.16.0 will have better support for customized saving
    if version.parse(accelerate.__version__) >= version.parse("0.16.0"):
        # create custom saving & loading hooks so that `accelerator.save_state(...)` serializes in a nice format
        def save_model_hook(models, weights, output_dir):
            return 
            if args.use_ema:
                ema_model.save_pretrained(os.path.join(output_dir, "unet_ema"))

                # do not save teacher and student, only save ema
                return

            for i, model in enumerate(models):
                if hasattr(model, 'mid_adapt_layer'):
                    model_name = "student_unet"
                else:
                    model_name = "teacher_unet"

                model.save_pretrained(os.path.join(output_dir, model_name))
                # model.save_pretrained(os.path.join(output_dir, "unet"))

                # make sure to pop weight so that corresponding model is not saved again
                weights.pop()

        def load_model_hook(models, input_dir):
            return 
            if args.use_ema:
                load_model = EMAModel.from_pretrained(os.path.join(input_dir, "unet_ema"), UNet2DModel)
                ema_model.load_state_dict(load_model.state_dict())
                ema_model.to(accelerator.device)
                del load_model
                # do not save teacher and student, only save ema
                return 

            for i in range(len(models)):
                # pop models so that they are not loaded again
                model = models.pop()

                if hasattr(model, 'mid_adapt_layer'):
                    model_name = "student_unet"
                else:
                    model_name = "teacher_unet"

                # load diffusers style into model
                load_model = UNet2DModel.from_pretrained(input_dir, subfolder=model_name)
                # load_model = UNet2DModel.from_pretrained(input_dir, subfolder="unet")
                model.register_to_config(**load_model.config)

                model.load_state_dict(load_model.state_dict())
                del load_model

        accelerator.register_save_state_pre_hook(save_model_hook)
        accelerator.register_load_state_pre_hook(load_model_hook)

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    logger.info(
        "TRAIN_SEED=%s; dataloader_shuffle=True; dataloader_workers=%d",
        args.seed,
        args.dataloader_num_workers,
    )
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.push_to_hub:
            if args.hub_model_id is None:
                repo_name = get_full_repo_name(Path(args.output_dir).name, token=args.hub_token)
            else:
                repo_name = args.hub_model_id
            create_repo(repo_name, exist_ok=True, token=args.hub_token)
            repo = Repository(args.output_dir, clone_from=repo_name, token=args.hub_token)

            with open(os.path.join(args.output_dir, ".gitignore"), "w+") as gitignore:
                if "step_*" not in gitignore:
                    gitignore.write("step_*\n")
                if "epoch_*" not in gitignore:
                    gitignore.write("epoch_*\n")
        elif args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)

    # Initialize the model
    if args.model_config_name_or_path is None:
        model = UNet2DModel(
            sample_size=args.resolution,
            in_channels=3,
            out_channels=3,
            layers_per_block=2,
            block_out_channels=(128, 128, 256, 256, 512, 512),
            down_block_types=(
                "DownBlock2D",
                "DownBlock2D",
                "DownBlock2D",
                "DownBlock2D",
                "AttnDownBlock2D",
                "DownBlock2D",
            ),
            up_block_types=(
                "UpBlock2D",
                "AttnUpBlock2D",
                "UpBlock2D",
                "UpBlock2D",
                "UpBlock2D",
                "UpBlock2D",
            ),
        )
        teacher = copy.deepcopy(model)
    else:
        print('loading pretrain models from ', args.model_config_name_or_path)
        config = UNet2DModel.load_config(args.model_config_name_or_path)
        model = UNet2DModel.from_config(config)
        pretrained_pipe = DDPMPipeline.from_pretrained(
            args.model_config_name_or_path,
        )

        model = pretrained_pipe.unet

        if args.add_lora_layer and not args.full_unet_finetune:
            for param in model.parameters():
                param.requires_grad_(False)

        if args.kd_mid_layer:
            model_channels = model.config.block_out_channels[-1]
            if args.mid_channel_num != model_channels:
                raise ValueError(
                    f"--mid_channel_num={args.mid_channel_num} does not match UNet mid channels={model_channels}"
                )
            model.mid_adapt_layer = torch.nn.Conv2d(model_channels, model_channels, 1)
        

        # logic of adding adapter
        if args.add_lora_layer:
            model.add_adapters()
            for param in model.adapter_list.parameters():
                param.requires_grad_(True)


        teacher = UNet2DModel.from_config(config)
        teacher_pretrained_pipe = DDPMPipeline.from_pretrained(
            args.model_config_name_or_path,
        )
        teacher = teacher_pretrained_pipe.unet
    teacher.requires_grad_(False)
    teacher.eval()
    noise_scheduler_pretrained = None
            
    # Create EMA for the model.
    if args.use_ema:
        ema_model = EMAModel(
            model.parameters(),
            decay=args.ema_max_decay,
            use_ema_warmup=True,
            inv_gamma=args.ema_inv_gamma,
            power=args.ema_power,
            model_cls=UNet2DModel,
            model_config=model.config,
        )
        accelerator.register_for_checkpointing(ema_model)

    if args.enable_xformers_memory_efficient_attention:
        if is_xformers_available():
            import xformers

            xformers_version = version.parse(xformers.__version__)
            if xformers_version == version.parse("0.0.16"):
                logger.warn(
                    "xFormers 0.0.16 cannot be used for training in some GPUs. If you observe problems during training, please update xFormers to at least 0.0.17. See https://huggingface.co/docs/diffusers/main/en/optimization/xformers for more details."
                )
            model.enable_xformers_memory_efficient_attention()
        else:
            raise ValueError("xformers is not available. Make sure it is installed correctly")

    # Initialize the scheduler
    accepts_prediction_type = "prediction_type" in set(inspect.signature(DDPMScheduler.__init__).parameters.keys())
    if accepts_prediction_type:
        noise_scheduler = DDPMScheduler(
            num_train_timesteps=args.ddpm_num_steps,
            beta_schedule=args.ddpm_beta_schedule,
            prediction_type=args.prediction_type,
        )
    else:
        noise_scheduler = DDPMScheduler(num_train_timesteps=args.ddpm_num_steps, beta_schedule=args.ddpm_beta_schedule)
    if noise_scheduler_pretrained is not None:
        print('using scheduler from pretrained models')
        noise_scheduler = noise_scheduler_pretrained
        
    
    # Initialize the optimizer
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable_parameters:
        raise ValueError("the student model has no trainable parameters")
    trainable_parameter_count = sum(parameter.numel() for parameter in trainable_parameters)
    logger.info(f"Trainable parameter count = {trainable_parameter_count}")
    anchor_reference_cpu, anchor_reference_path, anchor_metadata_path = load_or_create_anchor_reference(
        model, args, accelerator
    )
    anchor_logical_hash = anchor_state_sha256(anchor_reference_cpu)
    logger.info(
        "L2SP_ANCHOR_REFERENCE lambda=%.9g tensors=%d parameters=%d path=%s logical_sha256=%s",
        args.anchor_lambda,
        len(anchor_reference_cpu),
        sum(value.numel() for value in anchor_reference_cpu.values()),
        anchor_reference_path,
        anchor_logical_hash,
    )
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    # Get the datasets: you can either provide your own training and evaluation files (see below)
    # or specify a Dataset from the hub (the dataset will be downloaded automatically from the datasets Hub).

    # In distributed training, the load_dataset function guarantees that only one local process can concurrently
    # download the dataset.
    if args.dataset_name is not None:
        dataset = load_dataset(
            args.dataset_name,
            args.dataset_config_name,
            cache_dir=args.cache_dir,
            split="train",
        )
    else:
        dataset = load_dataset("imagefolder", data_dir=args.train_data_dir, cache_dir=args.cache_dir, split="train")
        # See more about loading custom images at
        # https://huggingface.co/docs/datasets/v2.4.0/en/image_load#imagefolder

    # Preprocessing the datasets and DataLoaders creation.
    augmentations = transforms.Compose(
        [
            transforms.Resize(args.resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(args.resolution) if args.center_crop else transforms.RandomCrop(args.resolution),
            transforms.RandomHorizontalFlip() if args.random_flip else transforms.Lambda(lambda x: x),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )

    def transform_images(examples):
        images = [augmentations(image.convert("RGB")) for image in examples["image"]]
        return {"input": images}

    logger.info(f"Dataset size: {len(dataset)}")

    dataset.set_transform(transform_images)
    data_generator = None
    if args.seed is not None:
        data_generator = torch.Generator()
        data_generator.manual_seed(args.seed)
    train_dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=args.dataloader_num_workers,
        generator=data_generator,
    )


    # Initialize the learning rate scheduler
    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps,
        num_training_steps=args.lr_total_steps or args.num_iters,
    )



    # Prepare everything with our `accelerator`.
    model, optimizer, train_dataloader, lr_scheduler, teacher = accelerator.prepare(
        model, optimizer, train_dataloader, lr_scheduler, teacher
    )

    if args.use_ema:
        ema_model.to(accelerator.device)

    unwrapped_model = accelerator.unwrap_model(model)
    named_trainable_parameters = [
        (name, parameter)
        for name, parameter in unwrapped_model.named_parameters()
        if parameter.requires_grad
    ]
    if {name for name, _ in named_trainable_parameters} != set(anchor_reference_cpu):
        raise RuntimeError("L2-SP trainable Student names changed after Accelerator preparation")
    for name, parameter in named_trainable_parameters:
        if tuple(anchor_reference_cpu[name].shape) != tuple(parameter.shape):
            raise RuntimeError(f"L2-SP anchor shape changed after Accelerator preparation: {name}")
    anchor_reference_vector = torch.cat(
        [anchor_reference_cpu[name].to(device=parameter.device, dtype=parameter.dtype).reshape(-1)
         for name, parameter in named_trainable_parameters]
    )
    initial_student_vector = torch.cat([parameter.detach().reshape(-1) for _, parameter in named_trainable_parameters])
    initial_anchor_squared_distance = torch.sum((initial_student_vector - anchor_reference_vector) ** 2).item()
    if not args.resume_from_checkpoint and initial_anchor_squared_distance != 0.0:
        raise RuntimeError(f"L2-SP anchor did not match initial Student parameters: {initial_anchor_squared_distance}")
    logger.info(
        "L2SP_INITIAL_CHECK lambda=%.9g initial_squared_distance=%.9g initial_anchor_loss=%.9g "
        "anchor_grad_norm=0.0 resumed=%s metadata=%s",
        args.anchor_lambda,
        initial_anchor_squared_distance,
        0.5 * args.anchor_lambda * initial_anchor_squared_distance,
        bool(args.resume_from_checkpoint),
        anchor_metadata_path,
    )
    if accelerator.is_main_process:
        trainable_names = [
            (name, parameter.numel())
            for name, parameter in unwrapped_model.named_parameters()
            if parameter.requires_grad
        ]
        with open(os.path.join(args.output_dir, "trainable_parameters.txt"), "w") as parameter_file:
            for name, count in trainable_names:
                parameter_file.write(f"{name}\t{count}\n")

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        run = os.path.split(__file__)[-1].split(".")[0]
        accelerator.init_trackers(run)

    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps
    num_update_steps_per_epoch = optimizer_updates_per_epoch(
        len(train_dataloader), args.gradient_accumulation_steps
    )
    num_epochs = epochs_for_optimizer_updates(
        args.num_iters, len(train_dataloader), args.gradient_accumulation_steps
    )
    max_train_steps = args.num_iters

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(dataset)}")
    logger.info(f"  Num Epochs = {num_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {max_train_steps}")

    global_step = 0
    first_epoch = 0
    fid_val = 0.0


    # Potentially load in the weights and states from a previous save
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint != "latest":
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            # Get the most recent checkpoint
            dirs = os.listdir(args.output_dir)
            dirs = [d for d in dirs if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=checkpoint_step_from_path)
            path = dirs[-1] if len(dirs) > 0 else None

        if path is None:
            accelerator.print(
                f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting a new training run."
            )
            args.resume_from_checkpoint = None
        else:
            accelerator.print(f"Resuming from checkpoint {path}")
            accelerator.load_state(os.path.join(args.output_dir, path))
            # Accelerate may restore registered custom state (including EMA
            # shadow parameters) on CPU. Keep it colocated with the model
            # before the next EMA update.
            if args.use_ema:
                ema_model.to(accelerator.device)
            global_step = checkpoint_step_from_path(path)

            resume_global_step = global_step * args.gradient_accumulation_steps
            first_epoch = global_step // num_update_steps_per_epoch
            resume_step = resume_global_step % (num_update_steps_per_epoch * args.gradient_accumulation_steps)
            
    # Train!
    update_counter = OptimizerStepLimit(max_train_steps, initial_step=global_step)
    stop_training = update_counter.reached
    # Leave one possible extra epoch per requested update so AMP overflow skips
    # cannot silently shorten the run. The loop fails clearly if the target is
    # still not reached after this bounded retry window.
    last_epoch = max(num_epochs, first_epoch) + max_train_steps
    first_update_snapshot = None
    optimizer_update_started = None
    if accelerator.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(accelerator.device)
    for epoch in range(first_epoch, last_epoch):
        if stop_training:
            break
        
        # Generate sample images for visual inspection
        if accelerator.is_main_process:

            if not args.smoke_test and (epoch % args.save_images_epochs == 0 or epoch == num_epochs - 1):

                # for the teacher
                unet = accelerator.unwrap_model(teacher)

                pipeline = DDPMPipeline(
                    unet=unet,
                    scheduler=noise_scheduler,
                )

                generator = torch.Generator(device=pipeline.device).manual_seed(0)
                # run pipeline in inference (sample random noise and denoise)
                images = pipeline(
                    generator=generator,
                    batch_size=args.eval_batch_size,
                    num_inference_steps=args.ddpm_num_inference_steps,
                    output_type="numpy",
                ).images
                images_processed = (images * 255).round().astype("uint8")

                if args.logger == "tensorboard":
                    if is_accelerate_version(">=", "0.17.0.dev0"):
                        tracker = accelerator.get_tracker("tensorboard", unwrap=True)
                    else:
                        tracker = accelerator.get_tracker("tensorboard")
                    tracker.add_images("teacher_test_samples", images_processed.transpose(0, 3, 1, 2), epoch)


                unet = accelerator.unwrap_model(model)

                if args.use_ema:
                    ema_model.store(unet.parameters())
                    ema_model.copy_to(unet.parameters())

                pipeline = DDPMPipeline(
                    unet=unet,
                    scheduler=noise_scheduler,
                )

                generator = torch.Generator(device=pipeline.device).manual_seed(0)
                # run pipeline in inference (sample random noise and denoise)
                images = pipeline(
                    generator=generator,
                    batch_size=args.eval_batch_size,
                    num_inference_steps=args.ddpm_num_inference_steps,
                    output_type="numpy",
                ).images

                if args.use_ema:
                    ema_model.restore(unet.parameters())

                # denormalize the images and save to tensorboard
                images_processed = (images * 255).round().astype("uint8")

                if args.logger == "tensorboard":
                    if is_accelerate_version(">=", "0.17.0.dev0"):
                        tracker = accelerator.get_tracker("tensorboard", unwrap=True)
                    else:
                        tracker = accelerator.get_tracker("tensorboard")
                    tracker.add_images("test_samples", images_processed.transpose(0, 3, 1, 2), epoch)

                elif args.logger == "wandb":
                    # Upcoming `log_images` helper coming in https://github.com/huggingface/accelerate/pull/962/files
                    accelerator.get_tracker("wandb").log(
                        {"test_samples": [wandb.Image(img) for img in images_processed], "epoch": epoch},
                        step=global_step,
                    )

            if epoch % args.save_model_epochs == 0 or epoch == num_epochs - 1:
                # save the model
                unet = accelerator.unwrap_model(model)

                if args.use_ema:
                    ema_model.store(unet.parameters())
                    ema_model.copy_to(unet.parameters())
                
                # if args.add_lora_layer:
                #     torch.save(unet, os.path.join(args.output_dir, f'checkpoint-{global_step}', 'unet_ema_lora.pth'))

                pipeline = DDPMPipeline(
                    unet=unet,
                    scheduler=noise_scheduler,
                )

                pipeline.save_pretrained(args.output_dir)

                if args.use_ema:
                    ema_model.restore(unet.parameters())

                if args.push_to_hub:
                    repo.push_to_hub(commit_message=f"Epoch {epoch}", blocking=False)

        

        model.train()
        progress_bar = tqdm(total=num_update_steps_per_epoch, disable=not accelerator.is_local_main_process)
        progress_bar.set_description(f"Epoch {epoch}")
        for step, batch in enumerate(train_dataloader):
            # Skip steps until we reach the resumed step
            if args.resume_from_checkpoint and epoch == first_epoch and step < resume_step:
                if step % args.gradient_accumulation_steps == 0:
                    progress_bar.update(1)
                continue

            if step % args.gradient_accumulation_steps == 0:
                optimizer_update_started = time.perf_counter()

            clean_images = batch["input"]
            # Sample noise that we'll add to the images
            noise = torch.randn(clean_images.shape).to(clean_images.device)
            bsz = clean_images.shape[0]
 
            '''
            # Sample a random timestep for each image
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps, (bsz,), device=clean_images.device
            ).long()
            '''
            if random.random() < args.kd_global_ratio:
                timesteps = torch.randint(
                    low=0, high=noise_scheduler.config.num_train_timesteps, size=(bsz // 2 + 1,)
                ).to(clean_images.device)
                timesteps = torch.cat([timesteps, noise_scheduler.config.num_train_timesteps - timesteps - 1], dim=0)[:bsz]
            else:
                timesteps = torch.randint(
                    low=args.kd_low, high=args.kd_high, size=(bsz // 2 + 1,)
                ).to(clean_images.device)
                timesteps = torch.cat([timesteps, args.kd_high + args.kd_low - timesteps - 1], dim=0)[:bsz]


            # Add noise to the clean images according to the noise magnitude at each timestep
            # (this is the forward diffusion process)
            noisy_images = noise_scheduler.add_noise(clean_images, noise, timesteps)

            with accelerator.accumulate(model):
                # Predict the noise residual
                model_output_dict = model(noisy_images, timesteps)
                model_output = model_output_dict.sample
                model_mid_features = model_output_dict.mid_feat
                model_final_features = model_output_dict.sample


                teacher_out_dict = teacher_forward_no_grad(teacher, noisy_images, timesteps)
                teacher_output = teacher_out_dict.sample
                teacher_mid_features = teacher_out_dict.mid_feat
                teacher_final_features = teacher_out_dict.sample


                if args.kd_mid_layer:
                    actual_model = model.module if hasattr(model, 'module') else model
                    kd_loss = F.mse_loss(
                        model_mid_features, actual_model.mid_adapt_layer(teacher_mid_features)
                    )
                else:
                    # kd_loss = relation_kd_loss(model_final_features, teacher_final_features)
                    kd_loss = F.mse_loss(model_final_features, teacher_final_features)


                if args.prediction_type == "epsilon":
                    loss = F.mse_loss(model_output, noise)  # this could have different weights!
                elif args.prediction_type == "sample":
                    alpha_t = _extract_into_tensor(
                        noise_scheduler.alphas_cumprod, timesteps, (clean_images.shape[0], 1, 1, 1)
                    )
                    snr_weights = alpha_t / (1 - alpha_t)
                    loss = snr_weights * F.mse_loss(
                        model_output, clean_images, reduction="none"
                    )  # use SNR weighting from distillation paper
                    loss = loss.mean()
                else:
                    raise ValueError(f"Unsupported prediction type: {args.prediction_type}")

                student_vector = torch.cat(
                    [parameter.reshape(-1) for _, parameter in named_trainable_parameters]
                )
                anchor_difference = student_vector - anchor_reference_vector
                anchor_squared_distance = torch.sum(anchor_difference.square())
                anchor_loss = 0.5 * args.anchor_lambda * anchor_squared_distance
                anchor_gradient_l2 = args.anchor_lambda * torch.sqrt(anchor_squared_distance.detach())
                total_loss = loss + kd_loss + anchor_loss
                accelerator.backward(total_loss)

                if accelerator.sync_gradients:
                    if global_step == 0:
                        gradient_count, trainable_names, gradient_names = trainable_gradient_report(
                            accelerator.unwrap_model(model)
                        )
                        if not gradient_names:
                            raise RuntimeError("student backward pass produced no nonzero trainable gradients")
                        logger.info(
                            "First optimizer update gradient check: trainable=%d nonzero_grad=%d names=%s",
                            gradient_count,
                            len(gradient_names),
                            gradient_names,
                        )
                        if first_update_snapshot is None:
                            first_update_snapshot = snapshot_trainable_parameters(
                                accelerator.unwrap_model(model)
                            )
                    accelerator.clip_grad_norm_(trainable_parameters, 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients and accelerator.optimizer_step_was_skipped:
                logger.warning("Mixed-precision optimizer step skipped due to gradient overflow; global_step unchanged")
            elif accelerator.sync_gradients:
                if global_step == 0 and first_update_snapshot is not None:
                    changed_parameter_names = trainable_parameter_update_report(
                        accelerator.unwrap_model(model), first_update_snapshot
                    )
                    logger.info(
                        "First successful optimizer update changed %d/%d trainable tensors: %s",
                        len(changed_parameter_names),
                        len(first_update_snapshot),
                        changed_parameter_names,
                    )
                    first_update_snapshot = None
                if args.use_ema:
                    ema_model.step(model.parameters())
                progress_bar.update(1)
                global_step = update_counter.complete_optimizer_update()
                stop_training = update_counter.reached
                update_elapsed = time.perf_counter() - optimizer_update_started
                logger.info(
                    "OPTIMIZER_UPDATE step=%d elapsed_seconds=%.6f noise_loss=%.8f consistency_loss=%.8f "
                    "anchor_squared_distance=%.9g anchor_loss=%.9g anchor_grad_l2=%.9g total_loss=%.8f",
                    global_step,
                    update_elapsed,
                    float(loss.detach().item()),
                    float(kd_loss.detach().item()),
                    float(anchor_squared_distance.detach().item()),
                    float(anchor_loss.detach().item()),
                    float(anchor_gradient_l2.detach().item()),
                    float(total_loss.detach().item()),
                )

                if global_step % args.checkpointing_steps == 0 or stop_training:
                    save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                    accelerator.wait_for_everyone()
                    accelerator.save_state(save_path)
                    if accelerator.is_main_process:
                        logger.info(f"Saved state to {save_path}")
                        unet = accelerator.unwrap_model(model)
                        if args.add_lora_layer:
                            if args.use_ema:
                                ema_model.store(unet.parameters())
                                ema_model.copy_to(unet.parameters())
                            lora_unet_path = f"{save_path}/unet_ema_lora/diffusion_pytorch_model.bin"
                            os.makedirs(os.path.dirname(lora_unet_path), exist_ok=True)
                            torch.save(unet.state_dict(), lora_unet_path)
                            logger.info(f"Saved lora checkpoint to {lora_unet_path}")
            
                            if args.use_ema:
                                ema_model.restore(unet.parameters())
                        else:
                            if args.use_ema:
                                ema_model.store(unet.parameters())
                                ema_model.copy_to(unet.parameters())
                            lora_unet_path = f"{save_path}/unet_ema_nolora/diffusion_pytorch_model.bin"
                            os.makedirs(os.path.dirname(lora_unet_path), exist_ok=True)
                            torch.save(unet.state_dict(), lora_unet_path)
                            logger.info(f"Saved no lora checkpoint to {lora_unet_path}")
            
                            if args.use_ema:
                                ema_model.restore(unet.parameters())
                    accelerator.wait_for_everyone()

            logs = {
                "loss": loss.detach().item(),
                "kd_loss": kd_loss.detach().item(),
                "anchor_loss": anchor_loss.detach().item(),
                "anchor_grad_l2": anchor_gradient_l2.detach().item(),
                "lr": lr_scheduler.get_last_lr()[0],
                "step": global_step,
            }
            if args.use_ema:
                logs["ema_decay"] = ema_model.cur_decay_value
            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)
            if stop_training:
                progress_bar.close()
                break
        
        progress_bar.close()

        if stop_training:
            break

    accelerator.wait_for_everyone()

    if not update_counter.reached:
        raise RuntimeError(
            f"training dataloader exhausted at optimizer update {update_counter.step}; "
            f"target was {update_counter.max_optimizer_updates}"
        )

    if accelerator.device.type == "cuda":
        torch.cuda.synchronize(accelerator.device)
        logger.info(
            "CUDA_PEAK_MEMORY allocated_bytes=%d reserved_bytes=%d",
            torch.cuda.max_memory_allocated(accelerator.device),
            torch.cuda.max_memory_reserved(accelerator.device),
        )
        
    accelerator.end_training()


if __name__ == "__main__":
    args = parse_args()
    main(args)
