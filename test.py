import cv2
import gymnasium as gym
import numpy as np




def get_car_position(obs):
    # Конвертируем в HSV для лучшей цветовой сегментации
    hsv = cv2.cvtColor(obs, cv2.COLOR_RGB2HSV)

    # Маска для красного цвета (машина)
    lower_red1 = np.array([0, 70, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 70, 50])
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = cv2.bitwise_or(mask1, mask2)

    # Найдем центр масс красных пикселей (приблизительное положение машины)
    moments = cv2.moments(mask)
    if moments["m00"] != 0:
        cx = int(moments["m10"] / moments["m00"])
        cy = int(moments["m01"] / moments["m00"])
        return cx, cy
    else:
        return None, None  # Машина не найдена


def is_on_track(obs, car_x, car_y):
    if car_x is None or car_y is None:
        return False

    # Получаем цвет пикселя под машинкой
    pixel_color = obs[car_y, car_x]  # [R, G, B]

    # Эталонные цвета (можно уточнить экспериментально)
    track_color = np.array([120, 120, 120])  # серый трек
    grass_color = np.array([0, 150, 0])  # зеленая трава

    # Вычисляем расстояние до эталонов
    dist_to_track = np.linalg.norm(pixel_color - track_color)
    dist_to_grass = np.linalg.norm(pixel_color - grass_color)

    # Если ближе к треку — значит, на треке
    return dist_to_track < dist_to_grass

class CarRacingWithInfo(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.env = env

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Добавляем свои данные в info
        car_x, car_y = get_car_position(obs)
        on_track = is_on_track(obs, car_x, car_y)

        info['on_track'] = on_track
        info['car_position'] = (car_x, car_y)

        return obs, reward, terminated, truncated, info

env = gym.make('CarRacing-v3',render_mode='human')
env = CarRacingWithInfo(env)
obs,info = env.reset()

car_x, car_y = get_car_position(obs)
on_track = is_on_track(obs, car_x, car_y)
print(f"Машина на треке: {on_track}")

while True:
    action = env.action_space.sample()
    next_obs,reward,terminated, truncated, info = env.step(action)
    print('info', info)

