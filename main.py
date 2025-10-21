import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributions as dist
import gymnasium as gym
import torch.nn.functional as F

from Car_Racing.model_arhitecture import SimplePolicy  # Убедись, что путь верный

# === Отключаем предупреждения TF32 ===
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

def main():
    # === Настройка устройства ===
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 Using device: {device}")

    # === Включаем детекцию аномалий (опционально) ===
    torch.autograd.set_detect_anomaly(False)

    # === Настройка окружения ===
    num_envs = 16
    env = gym.vector.AsyncVectorEnv([lambda: gym.make('CarRacing-v3', render_mode=None) for _ in range(num_envs)])

    # === Модель и оптимизатор ===
    model = SimplePolicy().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-6)

    # === Гиперпараметры ===
    epochs = 10000
    gamma = 0.98
    lambda_gae = 0.95
    entropy_coef = 0.001
    clip_epsilon = 0.3
    clip_grad_norm = 0.5
    rollout_steps = 128
    ppo_epochs = 4  # Количество эпох на одном роллауте
    batch_size = 128  # Размер мини-батча

    # === Функция для вычисления GAE (batch version) ===
    def compute_gae_batch(rewards, values, next_values, dones, gamma=0.99, lambda_gae=0.95):
        """
        rewards, values, next_values, dones — тензоры формы [T, num_envs]
        """
        with torch.no_grad():
            deltas = rewards + gamma * next_values * (1 - dones) - values  # [T, num_envs]

            gae = torch.zeros_like(deltas[-1])  # [num_envs]
            advantages = []

            for t in reversed(range(len(deltas))):
                gae = deltas[t] + gamma * lambda_gae * gae * (1 - dones[t])
                advantages.append(gae)

            advantages = torch.stack(advantages[::-1])  # [T, num_envs]
            returns = advantages + values  # [T, num_envs]

        return advantages, returns

    def save_model(model, optimizer, epoch, path="car_racing_model.pth"):
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }, path)
        print(f"✅ Model saved to {path}")

    def load_model(model, optimizer, path="car_racing_model.pth"):
        checkpoint = torch.load(path, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        epoch = checkpoint['epoch']
        print(f"✅ Model loaded from {path}, resuming from epoch {epoch}")
        return epoch

    MODEL_PATH = "car_racing_model_epoch_470.pth"

    if os.path.exists(MODEL_PATH):
        start_epoch = load_model(model, optimizer, MODEL_PATH)
    else:
        start_epoch = 0

    # === Основной цикл обучения ===
    for e in range(start_epoch, epochs):
        model.train()
        optimizer.zero_grad()

        # Списки для хранения траектории
        states_list = []
        actions_list = []
        rewards_list = []
        log_probs_list = []  # ← это old_log_probs
        values_list = []
        dones_list = []
        entropies_list = []
        means_list = []
        stds_list = []

        states, _ = env.reset()
        dones = np.zeros(num_envs, dtype=bool)

        for step in range(rollout_steps):
            state_tensor = torch.tensor(states, dtype=torch.float32).to(device)

            mean, std, value = model(state_tensor)

            means_list.append(mean)
            stds_list.append(std)

            action_dist = dist.Normal(mean, std)
            entropy = action_dist.entropy().sum(dim=-1)
            action = action_dist.sample()  # ← raw action, может быть за пределами [-1,1]

            # Клипируем только для среды — не влияет на log_prob
            steer = torch.clamp(action[:, 0:1], -1, 1)     # руль: [-1, 1]
            gas_brake = torch.clamp(action[:, 1:], 0, 1)   # газ/тормоз: [0, 1]
            clipped_action = torch.cat([steer, gas_brake], dim=1)  # [num_envs, 3]

            # Делаем шаг в среде
            next_states, rewards, terminateds, truncateds, infos = env.step(clipped_action.detach().cpu().numpy())
            dones = terminateds | truncateds

            # Сохраняем данные
            states_list.append(state_tensor)
            actions_list.append(action)  # ← сохраняем raw action, а не clipped!
            rewards_list.append(torch.tensor(rewards, dtype=torch.float32).to(device))
            log_probs_list.append(action_dist.log_prob(action).sum(dim=-1).detach())  # ← log_prob от raw action
            values_list.append(value.squeeze(1))
            dones_list.append(torch.tensor(dones, dtype=torch.float32).to(device))
            entropies_list.append(entropy)

            states = next_states

            if np.all(dones):
                break

        # Собираем данные в один тензор
        states = torch.cat(states_list)          # [T*num_envs, H, W, C]
        actions = torch.cat(actions_list)        # [T*num_envs, 3]
        rewards = torch.cat(rewards_list)        # [T*num_envs]
        old_log_probs = torch.cat(log_probs_list)    # [T*num_envs] ← old_log_probs
        values = torch.cat(values_list)          # [T*num_envs]
        dones = torch.cat(dones_list)            # [T*num_envs]
        entropies = torch.cat(entropies_list)    # [T*num_envs]
        means = torch.cat(means_list)            # [T*num_envs, 3]
        stds = torch.cat(stds_list)              # [T*num_envs, 3]

        T = len(states_list)
        rewards = rewards.view(T, num_envs)
        values = values.view(T, num_envs)
        dones = dones.view(T, num_envs)

        # Получаем next_value для каждого окружения
        with torch.no_grad():
            next_state_tensor = torch.tensor(states[-num_envs:], dtype=torch.float32).to(device)
            new_mean, new_std, next_value = model(next_state_tensor)
            next_value = next_value.squeeze(1)  # [num_envs]

        # next_values: для каждого времени t, next_values[t] = values[t+1] (если не последний), иначе next_value
        next_values = torch.cat([
            values[1:],  # [T-1, num_envs]
            next_value.unsqueeze(0)  # [1, num_envs]
        ])  # [T, num_envs]

        # Вычисляем GAE
        advantages, returns = compute_gae_batch(rewards, values, next_values, dones, gamma, lambda_gae)

        # Разворачиваем обратно в [T * num_envs]
        advantages = advantages.reshape(-1)
        returns = returns.reshape(-1)

        # Нормализация advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        advantages = torch.clamp(advantages, -10, 10)

        # === PPO: Обновление несколько эпох на одном роллауте ===
        for ppo_epoch in range(ppo_epochs):
            # Перемешиваем индексы для мини-батчей
            indices = torch.randperm(len(states))

            for start in range(0, len(states), batch_size):
                end = min(start + batch_size, len(states))
                batch_indices = indices[start:end]

                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices].detach().clone()
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]

                # Вычисляем новые лог-вероятности и значения
                new_mean, new_std, new_value = model(batch_states)
                new_action_dist = dist.Normal(new_mean, new_std)
                new_log_probs = new_action_dist.log_prob(batch_actions).sum(dim=-1)  # [batch_size]
                entropy = new_action_dist.entropy().sum(dim=-1)  # [batch_size]

                # Отношение вероятностей
                ratio = torch.exp(new_log_probs - batch_old_log_probs)  # [batch_size]

                # Клиппинг
                clipped_ratio = torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon)

                # Loss actor: min(ratio * advantage, clipped_ratio * advantage)
                surr1 = ratio * batch_advantages
                surr2 = clipped_ratio * batch_advantages
                loss_actor = -torch.min(surr1, surr2).mean()

                # Loss critic
                loss_critic = F.smooth_l1_loss(new_value.squeeze(1), batch_returns)

                # Entropy bonus
                entropy_mean = entropy.mean()

                total_loss = loss_actor + loss_critic - entropy_coef * entropy_mean

                # Обратное распространение
                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
                optimizer.step()

        # Логирование — как в оригинале
        total_reward = rewards.sum().item()
        avg_reward_per_env = total_reward / num_envs

        # Среднее mean и std по всем шагам и окружениям
        mean_avg = means.mean(dim=0).detach().cpu().numpy()
        std_avg = stds.mean(dim=0).detach().cpu().numpy()

        print(f"Epoch {e} | Total Reward: {total_reward:.2f} | Avg per Env: {avg_reward_per_env:.2f} | "
              f"Loss: {total_loss.item():.4f} | Actor: {loss_actor.item():.4f} | Critic: {loss_critic.item():.4f} | "
              f"Entropy: {entropy_mean.item():.4f} | Mean: {mean_avg} | Std: {std_avg}")

        # Сохранение модели каждые 10 эпох
        if e % 10 == 0:
            save_model(model, optimizer, e, f"car_racing_model_epoch_{e}.pth")

    # Закрываем среду
    env.close()


def evaluate_model(model_path="car_racing_model.pth", num_episodes=5):
    """
    Оценивает обученную модель в режиме inference с визуализацией.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🎮 Evaluating model on device: {device}")

    # Загружаем модель
    model = SimplePolicy().to(device)
    checkpoint = torch.load(model_path, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()  # Переводим в режим inference

    # Создаём одно окружение с визуализацией
    env = gym.make('CarRacing-v3', render_mode='human')

    for episode in range(num_episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False
        step = 0

        while not done:
            state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)  # [1, H, W, C]

            with torch.no_grad():
                mean, std, value = model(state_tensor)  # [1, 3], [1, 3], [1, 1]

            # Создаем распределение и сэмплируем действие
            action_dist = dist.Normal(mean, std)
            action = action_dist.sample()  # [1, 3]

            # Клипируем действия
            steer = torch.clamp(action[0, 0:1], -1, 1)     # руль: [-1, 1]
            gas_brake = torch.clamp(action[0, 1:], 0, 1)   # газ/тормоз: [0, 1]
            clipped_action = torch.cat([steer, gas_brake]).unsqueeze(0)  # [1, 3]

            # Делаем шаг в среде
            next_state, reward, terminated, truncated, info = env.step(clipped_action.squeeze(0).detach().cpu().numpy())
            done = terminated or truncated

            total_reward += reward
            state = next_state
            step += 1

        print(f"Episode {episode + 1} | Total Reward: {total_reward:.2f} | Steps: {step}")

    env.close()
    print("✅ Evaluation completed.")

# 🔥 ВАЖНО: Обязательно оборачиваем в if __name__ == '__main__'
if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()  # Опционально, но рекомендуется на Windows
    # main()
    evaluate_model("car_racing_model_epoch_640.pth")  # Замени на нужный файл