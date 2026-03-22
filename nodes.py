import torch
import numpy as np
from PIL import Image, ImageOps

import comfy.utils

def tensor2pil(tensor):
    image = tensor[0].cpu().numpy() * 255
    return Image.fromarray(image.astype(np.uint8))

def pil2tensor(pil):
    return torch.from_numpy(np.array(pil).astype(np.float32) / 255.0)[None,]

class MirageTankNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "inner_image": ("IMAGE",),
                "cover_image": ("IMAGE",),
                "inner_scale": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.01}),
                "cover_scale": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.01}),
                "inner_desat": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "cover_desat": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "inner_weight": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.01}),
                "is_colored": ("BOOLEAN", {"default": True}),
                "max_longest_side": ("INT", {"default": 1200, "min": 0, "max": 4096, "step": 64}),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("mirage", "on_black", "on_white")
    FUNCTION = "process"
    CATEGORY = "imagefilter"

    def process(self, inner_image, cover_image, inner_scale, cover_scale, inner_desat,
                cover_desat, inner_weight, is_colored, max_longest_side):

        i = tensor2pil(inner_image)
        c = tensor2pil(cover_image)

        if max_longest_side > 0:
            max_dim = max(i.width, i.height)
            if max_dim > max_longest_side:
                scale = max_longest_side / max_dim
                new_w = int(i.width * scale)
                new_h = int(i.height * scale)
                i = i.resize((new_w, new_h), Image.LANCZOS)

        i_w, i_h = i.size
        c_w, c_h = c.size
        if i_w != c_w or i_h != c_h:
            ratio = i_w / i_h
            c_ratio = c_w / c_h
            if c_ratio > ratio:
                new_c_h = i_h
                new_c_w = int(i_h * c_ratio)
                c = c.resize((new_c_w, new_c_h), Image.LANCZOS)
                offset = (new_c_w - i_w) // 2
                c = c.crop((offset, 0, offset + i_w, i_h))
            else:
                new_c_w = i_w
                new_c_h = int(i_w / c_ratio)
                c = c.resize((new_c_w, new_c_h), Image.LANCZOS)
                offset = (new_c_h - i_h) // 2
                c = c.crop((0, offset, i_w, offset + i_h))

        i_arr = np.array(i.convert("RGB")).astype(np.float32)
        c_arr = np.array(c.convert("RGB")).astype(np.float32)

        i_gray = 0.299 * i_arr[...,0] + 0.587 * i_arr[...,1] + 0.114 * i_arr[...,2]
        c_gray = 0.299 * c_arr[...,0] + 0.587 * c_arr[...,1] + 0.114 * c_arr[...,2]

        scale_c = 1 - cover_scale

        if is_colored:
            i_gray_reshaped = i_gray[..., None]
            c_gray_reshaped = c_gray[..., None]

            i_scaled = i_arr * inner_scale
            i_gray_scaled = i_gray_reshaped * inner_scale
            i_out = i_scaled + (i_gray_scaled - i_scaled) * inner_desat

            c_scaled = 255 - (255 - c_arr) * scale_c
            c_gray_scaled = 255 - (255 - c_gray_reshaped) * scale_c
            c_out = c_scaled + (c_gray_scaled - c_scaled) * cover_desat

            alpha = np.clip((255 + i_gray_reshaped * inner_scale - (255 - (255 - c_gray_reshaped) * scale_c)) / 255.0, 0, 1)

            p = alpha
            m = 255 * p
            output_rgb = ((i_out - m + 255 - c_out) * inner_weight + m - 255 + c_out) / p
        else:
            output_rgb = np.zeros((i_h, i_w, 3), dtype=np.float32)
            i_gray_scaled = i_gray * inner_scale
            c_gray_scaled = c_gray * scale_c
            alpha = np.clip((255 + i_gray_scaled - (255 - (255 - c_gray_scaled))) / 255.0, 0, 1)
            for y in range(i_h):
                for x in range(i_w):
                    a = alpha[y, x]
                    if a == 0:
                        val = 0
                    else:
                        val = (255 * i_gray_scaled[y, x] * a) / (a * 255 + (1 - a) * i_gray_scaled[y, x])
                    output_rgb[y, x, :] = val
            alpha = alpha[..., None]

        output_rgb = np.clip(output_rgb, 0, 255).astype(np.uint8)
        output_alpha = (alpha * 255).astype(np.uint8)
        result_rgba = np.concatenate([output_rgb, output_alpha], axis=-1)
        result_pil = Image.fromarray(result_rgba, mode='RGBA')

        black_bg = Image.new("RGB", result_pil.size, (0, 0, 0))
        black_canvas = black_bg.copy()
        black_canvas.paste(result_pil, (0, 0), result_pil)

        white_bg = Image.new("RGB", result_pil.size, (255, 255, 255))
        white_canvas = white_bg.copy()
        white_canvas.paste(result_pil, (0, 0), result_pil)

        def pil2tensor_rgba(pil):
            return torch.from_numpy(np.array(pil).astype(np.float32) / 255.0)[None,]

        return (pil2tensor_rgba(result_pil), pil2tensor(black_canvas), pil2tensor(white_canvas))


NODE_CLASS_MAPPINGS = {
    "MirageTank": MirageTankNode
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MirageTank": "幻影坦克生成器 (Mirage Tank)"
}
