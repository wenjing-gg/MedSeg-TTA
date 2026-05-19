__license__ = """Copyright 2023 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License."""

from typing import List, Optional, Tuple, Union
from tqdm import tqdm
import torch

from diffusers.utils import randn_tensor
from diffusers.pipelines.pipeline_utils import DiffusionPipeline, ImagePipelineOutput


class DDPMControlNetPipeline(DiffusionPipeline):

    def __init__(self, contronet, unet, scheduler, use_bar=True):
        super().__init__()
        self.register_modules(controlnet=contronet, unet=unet, scheduler=scheduler)
        self.use_bar = use_bar

    @torch.no_grad()
    def __call__(
        self,
        condition,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        num_inference_steps: int = 1000,
        output_type: Optional[str] = "pil",
        return_dict: bool = False,
    ) -> Union[ImagePipelineOutput, Tuple]:
        image_shape = condition.shape
        
        if self.device.type == "mps":
            image = randn_tensor(image_shape, generator=generator)
            image = image.to(self.device)
        else:
            image = randn_tensor(image_shape, generator=generator, device=self.device)

        self.scheduler.set_timesteps(num_inference_steps)
        timesteps = tqdm(self.scheduler.timesteps) if self.use_bar else self.scheduler.timesteps

        for t in timesteps:
            down_block_res_samples, mid_block_res_sample = self.controlnet(
                    image,
                    t,
                    controlnet_cond=condition,
                    return_dict=False,
            )
            model_output = self.unet(
                    image,
                    t,
                    down_block_additional_residuals=down_block_res_samples,
                    mid_block_additional_residual=mid_block_res_sample,
                ).sample

            image = self.scheduler.step(model_output, t, image, generator=generator).prev_sample

        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.cpu().permute(0, 2, 3, 1).numpy()
        if output_type == "pil":
            image = self.numpy_to_pil(image)

        if not return_dict:
            return (image,)

        return ImagePipelineOutput(images=image)
