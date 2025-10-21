import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F

class SimplePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(6400, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
        )

        self.mean = nn.Linear(512, 3)
        self.std = nn.Linear(512, 3)
        self.critic = nn.Linear(512, 1)

        # 🔑 Ключевой фикс: инициализируем std с bias=1.0, чтобы начальная дисперсия была адекватной
        nn.init.constant_(self.std.bias, 0.0)
        nn.init.normal_(self.std.weight, mean=0.0, std=0.01)  # ← маленькие веса

    def forward(self, x):
        x = x.permute(0, 3, 1, 2) / 255.0
        x = self.fc(x)
        mean = self.mean(x)
        std = self.std(x)
        critic = self.critic(x)

        # Получаем "сырые" значения для mean
        raw_mean = self.mean(x)

        # Разделяем на компоненты
        steering_raw = raw_mean[:, 0:1]  # руль
        accel_raw = raw_mean[:, 1:2]  # газ
        brake_raw = raw_mean[:, 2:3]  # тормоз

        # Применяем разные активации
        steering = torch.tanh(steering_raw)  # [-1, 1]
        accel = torch.sigmoid(accel_raw)  # [0, 1]
        brake = torch.sigmoid(brake_raw)  # [0, 1]

        # Собираем обратно
        mean = torch.cat([steering, accel, brake], dim=1)

        # std — оставляем как есть, но можно тоже сделать по-разному, если нужно
        std = torch.clamp(torch.nn.functional.softplus(self.std(x)), min=0.01, max=2.0)

        return mean, std, critic

