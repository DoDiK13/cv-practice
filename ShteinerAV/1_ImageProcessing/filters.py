import numpy as np
from abc import ABC, abstractmethod
import cv2
from PIL import Image

class ImageFilter(ABC):
    @abstractmethod
    def apply_filter(self, image: np.ndarray) -> np.ndarray:
        pass

    @staticmethod
    def get_filter(filter_type: str, **kwargs) -> 'ImageFilter':
        filters = {
            "resize": Resize,
            "grayscale": RGB2Grayscale,
            "antique": Antique,
            "fadecolor": FadeColor,
            "tape": Tape,
            "matte": Matte,
            "noize": Noize,
            "neon": Neon
        }

        filter_name = filter_type.lower()
        if filter_name not in filters:
            raise ValueError(f"Неизвестный тип фильтра: '{filter_type}'. "
                             f"Доступные: {list(filters.keys())}")

        return filters[filter_name](**kwargs)


class Resize(ImageFilter):
    def __init__(self, width:int , height:int):
        self.target_width = width
        self.target_height = height

    def apply_filter(self, image: np.ndarray) -> np.array:
        old_height, old_width = image.shape[:2]
        scale_x = old_width / self.target_width
        scale_y = old_height / self.target_height

        old_x = (np.arange(self.target_width) * scale_x).astype(int)
        old_y = (np.arange(self.target_height) * scale_y).astype(int)

        new_image = image[np.ix_(old_y, old_x)]

        return new_image

class RGB2Grayscale(ImageFilter):
    def apply_filter(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 2:
            return image.copy()

        r, g, b = image[:, :, 0], image[:, :, 1], image[:, :, 2]
        gray = 0.2126*r + 0.7152*g + 0.0722*b
        return gray.astype(np.uint8)

class Antique(ImageFilter):
    def __init__(self, intensivity: float=0.7, scale: float=10):
        self.intensivity = max(0.0, min(1.0, intensivity))
        self.scale = max(10, min(1000, scale))

    def add_film_grain(self, image: np.ndarray) -> np.ndarray:
        img_float = image.astype(np.float32) / 255.0
        grain = np.random.poisson(img_float * self.scale) / self.scale

        if grain.ndim == 3:
            grain = grain.mean(axis=2)

        noisy_img = img_float - grain[..., np.newaxis] * 0.3
        return np.clip(noisy_img * 255.0, 0, 255).astype(np.uint8)

    def apply_filter(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 2:
            image_rgb = np.stack((image,)*3, axis=-1)
        else:
            image_rgb = image

        sepia_matrix = np.array([
            [0.393, 0.769, 0.189],
            [0.349, 0.686, 0.168],
            [0.272, 0.534, 0.131]
        ], dtype=np.float32)

        antique_image = np.dot(image_rgb.astype(np.float32), sepia_matrix.T)
        if self.intensivity < 1.0:
            result = image_rgb.astype(np.float32) * (1.0 - self.intensivity) + antique_image * self.intensivity
        else:
            result = antique_image

        result = np.clip(result, 0, 255).astype(np.uint8)
        result = self.add_film_grain(result)

        return result


class FadeColor(ImageFilter):
    def __init__(self, max_fade: float = 50.0):
        self.max_fade = max_fade

    def apply_filter(self, image: np.ndarray) -> np.ndarray:
        result = image.astype(np.float32)
        f_min = self.max_fade
        f_max = 255.0 - self.max_fade

        scale = (f_max - f_min) / 255.0
        result = f_min + result * scale

        return np.clip(result, 0, 255).astype(np.uint8)

class Tape(ImageFilter):
    def __init__(self, mode: str = 'infrared', grain_amount: float = 0.3):
        self.mode = mode.lower()
        self.grain_amount = max(0.0, min(1.0, float(grain_amount)))

    def apply_filter(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 2:
            image_rgb = np.stack((image,)*3, axis=-1).astype(np.float32)
        else:
            image_rgb = image

        if self.mode == 'infrared':
            color_matrix = np.array([
                [0.1,  1.5, -0.2],
                [0.6,  0.2,  0.1],
                [-0.1, 0.1,  0.8]
            ], dtype=np.float32)
        elif self.mode == 'classic':
            color_matrix = np.array([
                [0.9,  0.1,  0.1],
                [0.0,  0.85, 0.15],
                [0.1,  0.1,  0.7]
            ], dtype=np.float32)
        else:
            raise ValueError(f"Неизвестный параметр фильтра: '{self.mode}'. Доступны 'classic' и 'infraded'.")

        film_colored = np.dot(image_rgb, color_matrix.T)

        if self.grain_amount > 0.0:
            h, w, c = film_colored.shape
            std_dev = self.grain_amount * 25.0
            grain = np.random.normal(loc=0.0, scale=std_dev, size=(h, w, 1))

            luminance = (0.299 * film_colored[..., 0] + 0.587 * film_colored[..., 1] + 0.114 * film_colored[..., 2]) / 255.0
            grain_mask = 1.0 - 4.0 * (luminance - 0.5) ** 2
            grain_mask = np.clip(grain_mask[..., None], 0.1, 1.0)
            film_colored += grain * grain_mask

        result = film_colored
        result = np.clip(result, 0, 255).astype(np.uint8)

        return result

class Matte(ImageFilter):
    def __init__(self, scale: float = 0.9, feather: float = 0.15, fill_color: tuple = (255, 255, 255), density: float = 0.0):
        self.scale = max(0.1, min(1.0, float(scale)))
        self.feather = max(0.001, min(1.0, float(feather)))
        self.fill_color = np.array(fill_color, dtype=np.float32)
        self.density = max(0.001, min(10, density))

    def apply_filter(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]

        center_y, center_x = h / 2.0, w / 2.0
        radius_x = center_x * self.scale
        radius_y = center_y * self.scale
        y_indices = np.arange(h, dtype=np.float32)
        x_indices = np.arange(w, dtype=np.float32)
        delta_x = (x_indices[None, :] - center_x) / radius_x
        delta_y = (y_indices[:, None] - center_y) / radius_y
        R = np.sqrt(delta_x ** 2 + delta_y ** 2)

        low_bound = 1.0 - self.feather
        high_bound = 1.0 + self.feather
        mask = (R - low_bound) / (high_bound - low_bound)
        mask = np.clip(mask, 0.0, 1.0)
        mask = mask * mask * (3.0 - 2.0 * mask)
        mask = mask[..., None]

        blend = 4.0 * mask * (1.0 - mask)
        mask = np.clip(mask + blend * self.density, 0.0, 1.0)

        if len(image.shape) == 2:
            image_float = image.astype(np.float32)[..., None]
            fill_bg = np.array([self.fill_color.mean()], dtype=np.float32)
        else:
            image_float = image[..., :3].astype(np.float32)
            fill_bg = self.fill_color


        result_rgb = image_float * (1.0 - mask) + self.fill_color * mask
        result_rgb = np.clip(result_rgb, 0, 255).astype(np.uint8)

        return result_rgb.squeeze() if len(image.shape) == 2 else result_rgb


class Noize(ImageFilter):
    def __init__(self, noise_amount: float = 0.004, scratch_intensity: float = 0.7,
                 paper_intensity=0.3, texture_path: str = "D:\\IT_Lab\\cv-practice\\ShteinerAV\\1_ImageProcessing\\img\\paper_texture.png"):
        self.noise_amount = max(0.0, min(0.1, float(noise_amount)))
        self.scratch_intensity = max(0.0, min(1.0, float(scratch_intensity)))
        self.paper_intensity = max(0.0, min(1.0, float(paper_intensity)))

        self.paper_texture = None
        if texture_path:
            self.paper_texture = self._load_paper_texture(texture_path)

    def _load_paper_texture(self, path: str) -> np.ndarray:
        img = Image.open(path).convert('L')
        return np.array(img, dtype=np.float32) / 255.0

    def _generate_procedural_paper(self, h: int, w: int) -> np.ndarray:
        paper_noise = np.random.rand(h, w).astype(np.float32)

        kernel = np.array([
            [1, 4, 6, 4, 1],
            [4, 16, 24, 16, 4],
            [6, 24, 36, 24, 6],
            [4, 16, 24, 16, 4],
            [1, 4, 6, 4, 1]
        ], dtype=np.float32) / 256.0

        padded_p = np.pad(paper_noise, 2, mode='edge')
        windows_p = np.lib.stride_tricks.sliding_window_view(padded_p, (5, 5))
        paper_noise = np.sum(windows_p * kernel, axis=(-2, -1))

        paper_noise = (paper_noise - paper_noise.min()) / (paper_noise.max() - paper_noise.min() + 1e-5)
        return (paper_noise - 0.5) * 2.0

    def _apply_paper_effect(self, result: np.ndarray, paper_map: np.ndarray) -> np.ndarray:
        effect = paper_map[..., None] * 120.0 * self.paper_intensity

        if len(result.shape) == 3 and result.shape[2] == 4:
            result[..., :3] += effect
        else:
            result += effect
        return result

    def apply_filter(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        result = image.astype(np.float32)

        white_mask = np.zeros((h, w), dtype=np.float32)
        black_mask = np.zeros((h, w), dtype=np.float32)


        if self.noise_amount > 0:
            rand_matrix = np.random.rand(h, w)
            white_mask[rand_matrix < (self.noise_amount * 0.6)] = 1.0
            black_mask[(rand_matrix >= (self.noise_amount * 0.6)) & (rand_matrix < self.noise_amount)] = 1.0

        def blur(mask_to_blur):
            if mask_to_blur.max() == 0:
                return mask_to_blur
            kernel = np.array([
                [0, 1, 0],
                [1, 2, 1],
                [0, 1, 0]
            ], dtype=np.float32) / 6.0
            padded = np.pad(mask_to_blur, ((1, 1), (1, 1)), mode='edge')
            windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))
            return np.sum(windows * kernel, axis=(-2, -1))

        white_mask = blur(white_mask)
        black_mask = blur(black_mask)

        w_alpha = np.clip(white_mask * self.scratch_intensity, 0.0, 1.0)[..., None]
        b_alpha = np.clip(black_mask, 0.0, 1.0)[..., None]

        result[..., :3] = result[..., :3] * (1.0 - w_alpha) + 255.0 * w_alpha
        result[..., :3] = result[..., :3] * (1.0 - b_alpha) + 0.0 * b_alpha

        if self.paper_intensity > 0:
            paper_map = np.zeros((h, w), dtype=np.float32)
            maps_count = 0

            paper_map += self._generate_procedural_paper(h, w)
            maps_count += 1

            if self.paper_texture is not None:
                tex_img = Image.fromarray((self.paper_texture * 255).astype(np.uint8))
                tex_img = tex_img.resize((w, h), Image.Resampling.BILINEAR)

                image_map = (np.array(tex_img, dtype=np.float32) / 255.0 - 0.5) * 2.0
                paper_map += image_map
                maps_count += 1

            paper_map /= maps_count

            result = self._apply_paper_effect(result, paper_map)

        return np.clip(result, 0, 255).astype(np.uint8)


class Neon(ImageFilter):
    def __init__(self, thickness:float = 2.0, intention: float = 0.3, glow_radius: float = 2, edges: float = 1.0):
        self.thickness = max(1.0, min(5.0, thickness))
        self.intention = max(0.0, min(1.0, intention))
        self.glow_radius = max(0.0, min(8.0, glow_radius))
        self.edges = max(0.0, min(1.0, edges))

    def get_gaussian_kernel(self, radius):
        if radius <= 0:
            return np.array([1.0], dtype=np.float32)
        sigma = max(radius / 2.0, 0.5)
        x = np.arange(-radius, radius + 1, dtype=np.float32)
        kernel = np.exp(-0.5 * (x / sigma) ** 2)
        return kernel / np.sum(kernel)

    def apply_gaussian_blur(self, image, radius):
        if radius <= 0:
            return image.copy()
        kernel = self.get_gaussian_kernel(int(radius))
        pad = len(kernel) // 2

        padded_x = np.pad(image, ((0, 0), (pad, pad)), mode='edge')
        temp = np.zeros_like(image, dtype=np.float32)
        for i, w in enumerate(kernel):
            temp += w * padded_x[:, i:i + image.shape[1]]

        padded_y = np.pad(temp, ((pad, pad), (0, 0)), mode='edge')
        out = np.zeros_like(image, dtype=np.float32)
        for i, w in enumerate(kernel):
            out += w * padded_y[i:i + image.shape[0], :]

        return out

    def sobel_filter(self, gray):
        Kx = np.array([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ], dtype=np.float32)

        Ky = np.array([
            [-1, -2, -1],
            [0, 0, 0],
            [1, 2, 1]
        ], dtype=np.float32)

        padded = np.pad(gray, ((1, 1), (1, 1)), mode='edge')

        windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))
        gx = np.sum(windows * Kx, axis=(-2, -1))
        gy = np.sum(windows * Ky, axis=(-2, -1))

        return np.hypot(gx, gy)

    def dilate(self, mask, thickness):
        if thickness <= 1.0:
            return mask

        def dilate_step(m):
            p = np.pad(m, 1, mode='edge')

            windows = np.lib.stride_tricks.sliding_window_view(p, (3, 3))

            return np.max(windows, axis=(-2, -1))

        t = float(thickness)
        full_steps = int(t) - 1
        frac = t - int(t)

        res = mask.copy()
        for _ in range(full_steps):
            res = dilate_step(res)

        if frac > 0:
            next_step = dilate_step(res)
            res = res * (1.0 - frac) + next_step * frac

        return res

    def apply_filter(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        result = image.astype(np.float32)

        white_mask = np.zeros((h, w), dtype=np.float32)
        black_mask = np.zeros((h, w), dtype=np.float32)

        # 1. ГЕНЕРАЦИЯ ПЫЛИ
        if self.noise_amount > 0:
            rand_matrix = np.random.rand(h, w)
            white_mask[rand_matrix < (self.noise_amount * 0.6)] = 1.0
            black_mask[(rand_matrix >= (self.noise_amount * 0.6)) & (rand_matrix < self.noise_amount)] = 1.0

        def blur(mask_to_blur):
            if mask_to_blur.max() == 0:
                return mask_to_blur
            kernel = np.array([
                [0, 1, 0],
                [1, 2, 1],
                [0, 1, 0]
            ], dtype=np.float32) / 6.0
            padded = np.pad(mask_to_blur, ((1, 1), (1, 1)), mode='edge')
            windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))
            return np.sum(windows * kernel, axis=(-2, -1))

        white_mask = blur(white_mask)
        black_mask = blur(black_mask)

        # 2. НАЛОЖЕНИЕ ПЫЛИ
        w_alpha = np.clip(white_mask * self.scratch_intensity, 0.0, 1.0)[..., None]
        b_alpha = np.clip(black_mask, 0.0, 1.0)[..., None]

        result[..., :3] = result[..., :3] * (1.0 - w_alpha) + 255.0 * w_alpha
        result[..., :3] = result[..., :3] * (1.0 - b_alpha) + 0.0 * b_alpha

        # 3. НАЛОЖЕНИЕ ТЕКСТУРЫ БУМАГИ (Процедурный шум + Картинка)
        if self.paper_intensity > 0:
            paper_map = np.zeros((h, w), dtype=np.float32)
            maps_count = 0

            # 3.1. Всегда добавляем процедурный шум (складки)
            paper_map += self._generate_procedural_paper(h, w)
            maps_count += 1

            # 3.2. Если есть картинка с текстурой, тоже её добавляем
            if self.paper_texture is not None:
                tex_img = Image.fromarray((self.paper_texture * 255).astype(np.uint8))
                tex_img = tex_img.resize((w, h), Image.Resampling.BILINEAR)

                # Текстура от -1.0 до 1.0
                image_map = (np.array(tex_img, dtype=np.float32) / 255.0 - 0.5) * 2.0
                paper_map += image_map
                maps_count += 1

            # 3.3. Усредняем (чтобы значения остались в диапазоне -1.0 ... 1.0)
            paper_map /= maps_count

            # 3.4. Применяем итоговую карту
            result = self._apply_paper_effect(result, paper_map)

        return np.clip(result, 0, 255).astype(np.uint8)
