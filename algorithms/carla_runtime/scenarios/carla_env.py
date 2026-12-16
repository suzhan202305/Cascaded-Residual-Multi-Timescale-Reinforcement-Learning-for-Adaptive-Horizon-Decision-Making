#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import absolute_import

# Copyright (c) 2019 Computer Vision Center (CVC) at the Universitat Autonoma de
# Barcelona (UAB).
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.
#
# Modified for DBC paper.
# CUDA_VISIBLE_DEVICES=0 ./CarlaUE4.sh --world-port=20000

import random
import glob
import os
import sys
import time
from PIL import Image
from PIL.PngImagePlugin import PngImageFile, PngInfo

import carla
import math

from dotmap import DotMap

try:
    import pygame
except ImportError:
    raise RuntimeError('cannot import pygame, make sure pygame package is installed')

try:
    import numpy as np
except ImportError:
    raise RuntimeError('cannot import numpy, make sure numpy package is installed')

try:
    import queue
except ImportError:
    import Queue as queue

from scenarios.my_agents.navigation.agent import Agent, AgentState
from scenarios.my_agents.navigation.local_planner import LocalPlanner
from scenarios.scenarios import Ghost_probe_walk, Ghost_probe_walk2, Ghost_probe_walk3, \
    Ghost_probe_static_vehicles_in_Town05, Ghost_probe_static_vehicles_in_Town04

WEATHERS = {
    'ClearNoon': carla.WeatherParameters.ClearNoon,
    'ClearSunset': carla.WeatherParameters.ClearSunset,

    'CloudyNoon': carla.WeatherParameters.CloudyNoon,
    'CloudySunset': carla.WeatherParameters.CloudySunset,

    'WetNoon': carla.WeatherParameters.WetNoon,
    'WetSunset': carla.WeatherParameters.WetSunset,

    'MidRainyNoon': carla.WeatherParameters.MidRainyNoon,
    'MidRainSunset': carla.WeatherParameters.MidRainSunset,

    'WetCloudyNoon': carla.WeatherParameters.WetCloudyNoon,
    'WetCloudySunset': carla.WeatherParameters.WetCloudySunset,

    'HardRainNoon': carla.WeatherParameters.HardRainNoon,
    'HardRainSunset': carla.WeatherParameters.HardRainSunset,

    'SoftRainNoon': carla.WeatherParameters.SoftRainNoon,
    'SoftRainSunset': carla.WeatherParameters.SoftRainSunset,
}


class CarlaSyncMode(object):
    """
    Context manager to synchronize output from different sensors. Synchronous
    mode is enabled as long as we are inside this context

        with CarlaSyncMode(world, sensors) as sync_mode:
            while True:
                data = sync_mode.tick(timeout=1.0)

    """

    def __init__(self, world, *sensors, **kwargs):
        self.world = world
        self.sensors = sensors
        self.frame = None
        self.delta_seconds = 1.0 / kwargs.get('fps', 20)
        self._queues = []
        self._settings = None
        self._closed = False
        self._tick_callback_id = None

        self.start()

    def start(self):
        self._settings = self.world.get_settings()
        self.frame = self.world.apply_settings(carla.WorldSettings(
            no_rendering_mode=False,
            synchronous_mode=True,
            fixed_delta_seconds=self.delta_seconds))

        def make_queue(register_event):
            q = queue.Queue()
            register_event(q.put)
            self._queues.append(q)

        q = queue.Queue()
        self._tick_callback_id = self.world.on_tick(q.put)
        self._queues.append(q)
        for sensor in self.sensors:
            make_queue(sensor.listen)

    def tick(self, timeout):
        self.frame = self.world.tick()
        data = [self._retrieve_data(q, timeout) for q in self._queues]
        assert all(x.frame == self.frame for x in data)
        return data

    def __exit__(self, *args, **kwargs):
        self.close()

    def close(self):
        if self._closed:
            return
        self._closed = True
        for sensor in self.sensors:
            try:
                sensor.stop()
            except Exception:
                pass
        if self._tick_callback_id is not None and hasattr(self.world, 'remove_on_tick'):
            try:
                self.world.remove_on_tick(self._tick_callback_id)
            except Exception:
                pass
        try:
            self.world.apply_settings(self._settings)
        except Exception:
            pass
        self._queues = []

    def _retrieve_data(self, sensor_queue, timeout):
        while True:
            data = sensor_queue.get(timeout=timeout)
            if data.frame == self.frame:
                return data


def draw_image(surface, image, blend=False):
    array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
    array = np.reshape(array, (image.height, image.width, 4))
    array = array[:, :, :3]
    array = array[:, :, ::-1]
    image_surface = pygame.surfarray.make_surface(array.swapaxes(0, 1))
    if blend:
        image_surface.set_alpha(100)
    surface.blit(image_surface, (0, 0))


def get_font():
    fonts = [x for x in pygame.font.get_fonts()]
    default_font = 'ubuntumono'
    font = default_font if default_font in fonts else fonts[0]
    font = pygame.font.match_font(font)
    return pygame.font.Font(font, 14)


def should_quit():
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            return True
        elif event.type == pygame.KEYUP:
            if event.key == pygame.K_ESCAPE:
                return True
    return False


def clamp(value, minimum=0.0, maximum=100.0):
    return max(minimum, min(value, maximum))


class Sun(object):
    def __init__(self, azimuth, altitude):
        self.azimuth = azimuth
        self.altitude = altitude
        self._t = 0.0

    def tick(self, delta_seconds):
        self._t += 0.008 * delta_seconds
        self._t %= 2.0 * math.pi
        self.azimuth += 0.25 * delta_seconds
        self.azimuth %= 360.0
        # self.altitude = (70 * math.sin(self._t)) - 20  # [50, -90]
        min_alt, max_alt = [30, 90]
        self.altitude = 0.5 * (max_alt + min_alt) + 0.5 * (max_alt - min_alt) * math.cos(self._t)

    def __str__(self):
        return 'Sun(alt: %.2f, azm: %.2f)' % (self.altitude, self.azimuth)


class Storm(object):
    def __init__(self, precipitation):
        self._t = precipitation if precipitation > 0.0 else -50.0
        self._increasing = True
        self.clouds = 0.0
        self.rain = 0.0
        self.wetness = 0.0
        self.puddles = 0.0
        self.wind = 0.0
        self.fog = 0.0

    def tick(self, delta_seconds):
        delta = (1.3 if self._increasing else -1.3) * delta_seconds
        self._t = clamp(delta + self._t, -250.0, 100.0)
        self.clouds = clamp(self._t + 40.0, 0.0, 60.0)
        self.rain = clamp(self._t, 0.0, 80.0)
        self.wind = 5.0 if self.clouds <= 20 else 90 if self.clouds >= 70 else 40
        if self._t == -250.0:
            self._increasing = True
        if self._t == 100.0:
            self._increasing = False

    def __str__(self):
        return 'Storm(clouds=%d%%, rain=%d%%, wind=%d%%)' % (self.clouds, self.rain, self.wind)


class Weather(object):
    def __init__(self, world, changing_weather_speed):
        self.world = world
        self.weather = WEATHERS['CloudyNoon']
        self.reset()
        # self.changing_weather_speed = changing_weather_speed
        self._sun = Sun(self.weather.sun_azimuth_angle, self.weather.sun_altitude_angle)
        self._storm = Storm(self.weather.precipitation)

    def reset(self):
        self.world.set_weather(self.weather)

    def tick(self):
        # self._sun.tick(self.changing_weather_speed)
        # self._storm.tick(self.changing_weather_speed)
        # self.weather.cloudiness = self._storm.clouds
        # self.weather.precipitation = self._storm.rain
        # self.weather.precipitation_deposits = self._storm.puddles
        # self.weather.wind_intensity = self._storm.wind
        # self.weather.fog_density = self._storm.fog
        # self.weather.wetness = self._storm.wetness
        # self.weather.sun_azimuth_angle = self._sun.azimuth
        # self.weather.sun_altitude_angle = self._sun.altitude
        self.world.set_weather(self.weather)

    def __str__(self):
        return '%s %s' % (self._sun, self._storm)


class CarlaEnv(object):

    def __init__(self,
                 render_display=0,  # 0, 1
                 record_display_images=0,  # 0, 1
                 record_rl_images=0,  # 0, 1
                 changing_weather_speed=0.0,  # [0, +inf)
                 display_text=0,  # 0, 1
                 rl_image_size=84,
                 max_episode_steps=1000,
                 frame_skip=1,
                 is_other_cars=True,
                 fov=60,  # degrees for rl camera
                 num_cameras=1,
                 scenarios="ghost_static",
                 port=2000,
                 trafficManagerPort=8000,
                 target_steps_per_switch=20000,
                 vlm_use=False,
                 multi_task=False
                 ):
        if record_display_images:
            assert render_display
        self.render_display = render_display
        self.fov = fov
        self.save_display_images = record_display_images
        self.save_rl_images = record_rl_images
        self.changing_weather_speed = changing_weather_speed
        self.display_text = display_text
        self.rl_image_size = rl_image_size
        self._max_episode_steps = max_episode_steps  # DMC uses this
        self.frame_skip = frame_skip
        self.is_other_cars = is_other_cars
        self.vlm_use = vlm_use
        self.multi_task = multi_task
        self.num_cameras = num_cameras
        print("number of used cameras:{}".format(self.num_cameras))
        self.actor_list = []
        self._finished = False
        self.is_eval = False

        if self.render_display:
            pygame.init()
            self.display = pygame.display.set_mode((800, 600), pygame.HWSURFACE | pygame.DOUBLEBUF)
            self.font = get_font()
            self.clock = pygame.time.Clock()

        if self.multi_task is True:
            self.target_steps_per_switch = target_steps_per_switch
            self.scenes = ['highway', 'ghost_static', 'shelter_car']  # 固定场景顺序
            self.scene_counts = 0  # 记录每个场景训练步数
            self.current_scene_index = 0
            self.scenarios = self.scenes[self.current_scene_index]
            print("init scenarios of env:{}".format(self.scenarios))
        else:
            self.scenarios = scenarios
            print("scenario:{}".format(self.scenarios))

        if self.scenarios == "ghost_static":
            self.town = "Town05"
            self.collide_count_max = 1
            self.lane_invasion_count_max = 2
        elif self.scenarios == "highway":
            self.town = "Town04"
            self.collide_count_max = 20
            self.lane_invasion_count_max = 5
        elif self.scenarios == "shelter_car":
            self.town = "Town04"
            self.collide_count_max = 20
            self.lane_invasion_count_max = 5
        else:
            print("scenarios is not defined")
            sys.exit()

        self.trafficManagerPort = trafficManagerPort
        self.client = carla.Client('127.0.0.1', port)
        self.client.set_timeout(90.0)
        self.world = self.client.get_world()
        if self.world.get_map().name.rsplit("/", 1)[-1] != self.town:
            self.world = self.client.load_world(self.town)
        self._prepare_loaded_world()
        # self.traffic_manager = self.client.get_trafficmanager(int(self.trafficManagerPort))  # 8000? which port?
        # self.traffic_manager.set_synchronous_mode(True)
        self.map = self.world.get_map()

        # remove old vehicles and sensors (in case they survived)
        self.init_env()
        self.initial_observation = self.reset()

    def _prepare_loaded_world(self, retries=3, timeout=20.0):
        """Wait until a newly loaded CARLA episode is ready before synchronous ticks."""
        last_error = None
        for attempt in range(1, retries + 1):
            try:
                self.world = self.client.get_world()
                settings = self.world.get_settings()
                if settings.synchronous_mode:
                    settings.synchronous_mode = False
                    settings.fixed_delta_seconds = None
                    self.world.apply_settings(settings)
                self.world.wait_for_tick(timeout)
                return
            except RuntimeError as exc:
                last_error = exc
                print(
                    'Warning: CARLA world is not ready after load (attempt {0}/{1}): {2}'.format(attempt, retries, exc)
                )
                time.sleep(attempt)
        raise RuntimeError(
            'CARLA world did not become ready after {0} attempts'.format(retries)
        )

    def init_env(self):
        actor_list = self.world.get_actors()
        for vehicle in actor_list.filter("*vehicle*"):
            print("Warning: removing old vehicle")
            vehicle.destroy()
        for sensor in actor_list.filter("*sensor*"):
            print("Warning: removing old sensor")
            sensor.destroy()

        # Proxies from an older episode/world are no longer safe to access.
        self.actor_list = []

        self.image_front = None
        self.vehicle = None
        self.vehicle_start_pose = None
        self.vehicles_list = []  # their ids
        self.vehicles = None
        self.reset_vehicle()  # creates self.vehicle
        self.actor_list.append(self.vehicle)

        blueprint_library = self.world.get_blueprint_library()

        if self.render_display:
            bp = blueprint_library.find('sensor.camera.rgb')
            bp.set_attribute('enable_postprocess_effects', str(True))
            self.camera_rgb = self.world.spawn_actor(bp, carla.Transform(carla.Location(x=-5.5, z=2.8),
                                                                         carla.Rotation(pitch=-15)),
                                                     attach_to=self.vehicle)
            self.actor_list.append(self.camera_rgb)

        location = carla.Location(x=1.6, z=1.7)
        sensors = [self.camera_rgb] if self.render_display else []
        if self.vlm_use:
            self.vlm_rgb_image_size_x = 400
            self.vlm_rgb_image_size_y = 300
            bp = blueprint_library.find('sensor.camera.rgb')
            bp.set_attribute('image_size_x', str(self.vlm_rgb_image_size_x))
            bp.set_attribute('image_size_y', str(self.vlm_rgb_image_size_y))
            bp.set_attribute('enable_postprocess_effects', str(True))
            self.vlm_rgb = self.world.spawn_actor(
                bp, carla.Transform(location, carla.Rotation(yaw=0.0)), attach_to=self.vehicle)
            self.actor_list.append(self.vlm_rgb)
            sensors.append(self.vlm_rgb)

        fov = float(self.fov)
        camera_angles = {1: (0.0,), 3: (-fov, 0.0, fov),
                         5: (-2 * fov, -fov, 0.0, fov, 2 * fov)}
        bp = blueprint_library.find('sensor.camera.rgb')
        bp.set_attribute('image_size_x', str(self.rl_image_size))
        bp.set_attribute('image_size_y', str(self.rl_image_size))
        bp.set_attribute('fov', str(self.fov))
        bp.set_attribute('enable_postprocess_effects', str(True))
        for yaw in camera_angles[self.num_cameras]:
            camera = self.world.spawn_actor(
                bp, carla.Transform(location, carla.Rotation(yaw=yaw)), attach_to=self.vehicle)
            self.actor_list.append(camera)
            sensors.append(camera)

        bp = self.world.get_blueprint_library().find('sensor.other.collision')
        self.collision_sensor = self.world.spawn_actor(bp, carla.Transform(), attach_to=self.vehicle)
        self.collision_sensor.listen(lambda event: self._on_collision(event))
        self.actor_list.append(self.collision_sensor)
        self._collision_intensities_during_last_time_step = []

        bp = self.world.get_blueprint_library().find('sensor.other.lane_invasion')
        self.lane_invasion_sensor = self.world.spawn_actor(bp, carla.Transform(), attach_to=self.vehicle)
        self.lane_invasion_sensor.listen(lambda event: self._on_invasion(event))
        self.actor_list.append(self.lane_invasion_sensor)
        self._lane_invasion_intensities_during_last_time_step = []

        if self.save_display_images or self.save_rl_images:
            import datetime
            now = datetime.datetime.now()
            image_dir = "images-" + now.strftime("%Y-%m-%d-%H-%M-%S")
            os.mkdir(image_dir)
            self.image_dir = image_dir

        self.sync_mode = CarlaSyncMode(self.world, *sensors, fps=20)

        # weather
        self.weather = Weather(self.world, self.changing_weather_speed)

        # dummy variables given bisim's assumption on deep-mind-control suite APIs
        low = -1.0
        high = 1.0
        self.action_space = DotMap()
        self.action_space.low.min = lambda: low
        self.action_space.high.max = lambda: high
        self.action_space.shape = [2]
        self.observation_space = DotMap()
        self.observation_space.shape = (3, self.rl_image_size, self.num_cameras * self.rl_image_size)
        self.observation_space.dtype = np.dtype(np.uint8)
        self.reward_range = None
        self.metadata = None
        self.action_space.sample = lambda: np.random.uniform(low=low, high=high,
                                                             size=self.action_space.shape[0]).astype(np.float32)

        # roaming carla agent
        self.agent = None
        self.count = 0
        self.dist_s = 0
        self.return_ = 0
        self.collide_count = 0
        self.lane_invasion_count = 0

    def _close_sync_mode(self):
        sync_mode = getattr(self, 'sync_mode', None)
        if sync_mode is not None:
            try:
                sync_mode.close()
            except Exception:
                pass
            self.sync_mode = None

    def change_scene(self, task_name):
        self._close_sync_mode()
        self.scenarios = task_name
        # 重置地图
        if self.scenarios == "ghost_static":
            self.town = "Town05"
        elif self.scenarios == "highway":
            self.town = "Town04"
        elif self.scenarios == "shelter_car":
            self.town = "Town04"

        # 重新加载世界（如果地图变化）
        if self.world.get_map().name.rsplit("/", 1)[-1] != self.town:
            self.world = self.client.load_world(self.town)
            self.map = self.world.get_map()

        self.world.tick()
        self.init_env()

    def reset(self):
        if self.multi_task is True:
            # 检查当前场景是否已达到目标步
            if self.scene_counts >= self.target_steps_per_switch:
                self._close_sync_mode()
                idx = (self.current_scene_index + 1) % len(self.scenes)
                next_scene = self.scenes[idx]
                self.current_scene_index = idx

                last_scenario = self.scenarios
                self.scenarios = next_scene
                # 重置地图
                if self.scenarios == "ghost_static":
                    self.town = "Town05"
                elif self.scenarios == "highway":
                    self.town = "Town04"
                elif self.scenarios == "shelter_car":
                    self.town = "Town04"

                # 重新加载世界（如果地图变化）
                if self.world.get_map().name.rsplit("/", 1)[-1] != self.town:
                    self.world = self.client.load_world(self.town)
                    self.map = self.world.get_map()

                self.world.tick()
                self.init_env()

                print('Switched scenario: {0} to scenario: {1}'.format(last_scenario, self.scenarios))

                # 为每个场景重新计数
                self.scene_counts = 0

        if self.is_eval is True:
            self._close_sync_mode()
            # 重置地图
            if self.scenarios == "ghost_static":
                self.town = "Town05"
            elif self.scenarios == "highway":
                self.town = "Town04"
            elif self.scenarios == "shelter_car":
                self.town = "Town04"

            # 重新加载世界（如果地图变化）
            if self.world.get_map().name.rsplit("/", 1)[-1] != self.town:
                self.world = self.client.load_world(self.town)
                self.map = self.world.get_map()

            self.world.tick()
            self.init_env()

            self.is_eval = False

        self.reset_vehicle()
        self.world.tick()
        if self.scenarios == "highway":
            self.reset_random_vehicles()
        elif self.scenarios == "ghost_static":
            self.walker_flag = False
            self.walker_flag2 = False
            self.walker_flag3 = False
            self.reset_ghost_scenarios()
        elif self.scenarios == "shelter_car":
            self.reset_shelter_scenarios()
        self.env_name = self.scenarios
        self.world.tick()
        self.agent = RoamingAgentModified(self.vehicle, follow_traffic_lights=False)
        self.count = 0
        self.dist_s = 0
        self.return_ = 0
        del self._lane_invasion_intensities_during_last_time_step[:]
        obs, _, _, info = self.step(action=None)
        return obs, info

    def dist_from_center_lane(self, vehicle, info):
        # assume on highway
        vehicle_location = vehicle.get_location()
        vehicle_waypoint = self.map.get_waypoint(vehicle_location)
        vehicle_velocity = vehicle.get_velocity()  # Vecor3D
        vehicle_velocity_xy = np.array([vehicle_velocity.x, vehicle_velocity.y])
        speed = np.linalg.norm(vehicle_velocity_xy)

        vehicle_waypoint_closest_to_road = self.map.get_waypoint(vehicle_location, project_to_road=True,
                                                                 lane_type=carla.LaneType.Driving)
        road_id = vehicle_waypoint_closest_to_road.road_id
        assert road_id is not None
        lane_id_sign = int(np.sign(vehicle_waypoint_closest_to_road.lane_id))
        assert lane_id_sign in [-1, 1]

        current_waypoint = self.map.get_waypoint(vehicle_location, project_to_road=False)
        if current_waypoint is None:
            print("Episode fail: current waypoint is off the road! (frame %d)" % self.count)
            info['reason_each_episode_ended'] = 'off_road'
            done, dist, vel_s = True, 100., 0.
            return dist, vel_s, speed, done, info

        goal_waypoint = current_waypoint.next(5.)[0]

        if goal_waypoint is None:
            print("Episode fail: goal waypoint is off the road! (frame %d)" % self.count)
            info['reason_each_episode_ended'] = 'off_road'
            done, dist, vel_s = True, 100., 0.
        else:
            goal_location = goal_waypoint.transform.location
            goal_xy = np.array([goal_location.x, goal_location.y])
            dist = 0.

            next_goal_waypoint = goal_waypoint.next(0.1)  # waypoints are ever 0.02 meters
            if len(next_goal_waypoint) != 1:
                print('warning: {} waypoints (not 1)'.format(len(next_goal_waypoint)))
            if len(next_goal_waypoint) == 0:
                print("Episode done: no more waypoints left. (frame %d)" % self.count)
                info['reason_each_episode_ended'] = 'no_waypoints'
                done, vel_s = True, 0.
            else:
                location_ahead = next_goal_waypoint[0].transform.location
                highway_vector = np.array([location_ahead.x, location_ahead.y]) - goal_xy
                highway_unit_vector = np.array(highway_vector) / np.linalg.norm(highway_vector)
                vel_s = np.dot(vehicle_velocity_xy, highway_unit_vector)
                done = False

        # not algorithm's fault, but the simulator sometimes throws the car in the air wierdly
        if vehicle_velocity.z > 1. and self.count < 20:
            print("Episode done: vertical velocity too high ({}), usually a simulator glitch (frame {})".format(
                vehicle_velocity.z, self.count))
            info['reason_each_episode_ended'] = 'carla_bug'
            done = True
        if vehicle_location.z > 0.5 and self.count < 20:
            print("Episode done: vertical velocity too high ({}), usually a simulator glitch (frame {})".format(
                vehicle_location.z, self.count))
            info['reason_each_episode_ended'] = 'carla_bug'
            done = True

        return dist, vel_s, speed, done, info

    def _on_collision(self, event):
        impulse = event.normal_impulse
        intensity = math.sqrt(impulse.x ** 2 + impulse.y ** 2 + impulse.z ** 2)
        # print('Collision (intensity {})'.format(intensity))
        if self.scenarios == "ghost_static":
            self._collision_intensities_during_last_time_step.append(1)
        elif self.scenarios == "highway":
            self._collision_intensities_during_last_time_step.append(intensity)
        elif self.scenarios == "shelter_car":
            self._collision_intensities_during_last_time_step.append(1)
        else:
            sys.exit()

    def _on_invasion(self, event):
        lane_types = set(x.type for x in event.crossed_lane_markings)
        text = ['%r' % str(x).split()[-1] for x in lane_types]
        # Record only where there are solid lines
        # print('Invasion (type {})'.format(str(text[0])))
        if "Solid" in str(text[0]) or "Vegetation" in str(text[0]):
            # print('Invasion (type {})'.format(str(text[0])))
            self._lane_invasion_intensities_during_last_time_step.append(1)

    def reset_vehicle(self):
        vehible_model = 'vehicle.audi.a2'
        if self.vehicle is None:
            if self.scenarios == "ghost_static":
                self.vehicle_start_pose = carla.Transform(carla.Location(x=48.649666, y=205.185623, z=0.2),
                                                          carla.Rotation(pitch=-0.000949, yaw=0.658521, roll=0.000004))
                vehible_model = 'vehicle.tesla.model3'

            elif self.scenarios == "highway":
                start_lane = random.choice([1, 2, 3, 4])
                start_x = 1.5 + 3.5 * start_lane  # 3.5 = lane width
                self.vehicle_start_pose = carla.Transform(carla.Location(x=start_x, y=-180, z=0.1),
                                                          carla.Rotation(yaw=-90))

            elif self.scenarios == "shelter_car":
                # 218.717346
                self.vehicle_start_pose = carla.Transform(carla.Location(x=200, y=-245.957794, z=0.200000),
                                                          carla.Rotation(pitch=360.000000, yaw=359.605499,
                                                                         roll=0.000000))
                vehible_model = 'vehicle.tesla.model3'

            else:
                sys.exit()
            # create vehicle
            blueprint_library = self.world.get_blueprint_library()
            vehicle_blueprint = blueprint_library.find(vehible_model)
            self.vehicle = self.world.spawn_actor(vehicle_blueprint, self.vehicle_start_pose)
            # self.vehicle.set_light_state(carla.libcarla.VehicleLightState.HighBeam)  # HighBeam # LowBeam  # All
        else:
            self.vehicle.set_transform(self.vehicle_start_pose)

        self.vehicle.set_velocity(carla.Vector3D())
        self.vehicle.set_angular_velocity(carla.Vector3D())

    def reset_random_vehicles(self):
        if not self.is_other_cars:
            return

        # clear out old vehicles
        self.client.apply_batch([carla.command.DestroyActor(x) for x in self.vehicles_list])
        self.world.tick()
        self.vehicles_list = []

        blueprints = self.world.get_blueprint_library().filter('vehicle.*')
        blueprints = [x for x in blueprints if int(x.get_attribute('number_of_wheels')) == 4]

        num_vehicles = 3
        other_car_transforms = []
        for _ in range(num_vehicles):
            lane_id = random.choice([1, 2, 3, 4])
            start_x = 1.5 + 3.5 * lane_id
            start_y = random.uniform(-240., -190.)

            transform = carla.Transform(carla.Location(x=start_x, y=start_y, z=0.1), carla.Rotation(yaw=-90))
            other_car_transforms.append(transform)

        num_vehicles = 7
        for _ in range(num_vehicles):
            lane_id = random.choice([1, 2, 3, 4])
            start_x = 1.5 + 3.5 * lane_id
            start_y = random.uniform(-300., -250.)
            transform = carla.Transform(carla.Location(x=start_x, y=start_y, z=0.1), carla.Rotation(yaw=-90))
            other_car_transforms.append(transform)
              
        # num_vehicles = 3
        # other_car_transforms = []
        # for _ in range(num_vehicles):
        #     lane_id = random.choice([1, 2, 3, 4])
        #     start_x = 1.5 + 3.5 * lane_id
        #     start_y = random.uniform(-250., -190.)

        #     transform = carla.Transform(carla.Location(x=start_x, y=start_y, z=0.1), carla.Rotation(yaw=-90))
        #     other_car_transforms.append(transform)

        # num_vehicles = 4
        # for _ in range(num_vehicles):
        #     lane_id = random.choice([1, 2, 3, 4])
        #     start_x = 1.5 + 3.5 * lane_id
        #     start_y = random.uniform(-320., -260.)
        #     transform = carla.Transform(carla.Location(x=start_x, y=start_y, z=0.1), carla.Rotation(yaw=-90))
        #     other_car_transforms.append(transform)
            
        # num_vehicles = 3
        # for _ in range(num_vehicles):
        #     lane_id = random.choice([1, 2, 3, 4])
        #     start_x = 1.5 + 3.5 * lane_id
        #     start_y = random.uniform(-380., -330.)
        #     transform = carla.Transform(carla.Location(x=start_x, y=start_y, z=0.1), carla.Rotation(yaw=-90))
        #     other_car_transforms.append(transform)

        # Spawn vehicles
        batch = []
        for n, transform in enumerate(other_car_transforms):
            blueprint = random.choice(blueprints)
            if blueprint.has_attribute('color'):
                color = random.choice(blueprint.get_attribute('color').recommended_values)
                blueprint.set_attribute('color', color)
            if blueprint.has_attribute('driver_id'):
                driver_id = random.choice(blueprint.get_attribute('driver_id').recommended_values)
                blueprint.set_attribute('driver_id', driver_id)
            blueprint.set_attribute('role_name', 'autopilot')
            batch.append(carla.command.SpawnActor(blueprint, transform).then(
                carla.command.SetAutopilot(carla.command.FutureActor, True)))

        for response in self.client.apply_batch_sync(batch, True):
            if response.error:
                pass
                # logging.error(response.error)
            else:
                self.vehicles_list.append(response.actor_id)

    def reset_ghost_scenarios(self):
        def destroy_spawned(actors):
            commands = []
            for actor in actors:
                if actor is None:
                    continue
                try:
                    actor_id = actor if isinstance(actor, (int, np.integer)) else actor.id
                    commands.append(carla.command.DestroyActor(actor_id))
                except Exception:
                    continue
            if commands:
                self.client.apply_batch_sync(commands, False)
            self.world.tick()

        def destroy_stale_fixed_spawn_actors():
            # Actors left by a crashed/previous client are not present in this
            # environment's vehicles_list. Remove only vehicles or pedestrians
            # close to the fixed Town05 ghost-scene spawn points.
            fixed_points = (
                (93.345070, 202.000000),
                (177.017365, 179.200000),
                (203.034058, 86.025894),
                (104.133209, 210.500000),
                (178.146729, 166.000000),
                (100.345070, 202.543823),
                (184.017365, 175.795212),
                (202.855362, 77.174706),
            )
            ego_id = getattr(getattr(self, 'vehicle', None), 'id', None)
            stale = []
            for actor in self.world.get_actors():
                try:
                    if actor.id == ego_id:
                        continue
                    if not (actor.type_id.startswith('vehicle.') or
                            actor.type_id.startswith('walker.pedestrian.')):
                        continue
                    location = actor.get_location()
                    if any(
                        (location.x - x) ** 2 + (location.y - y) ** 2 <= 9.0
                        for x, y in fixed_points
                    ):
                        stale.append(actor)
                except Exception:
                    continue
            if stale:
                print(
                    'Warning: removing {0} stale actor(s) near ghost_static fixed spawn points'.format(len(stale))
                )
                destroy_spawned(stale)

        # CARLA's try_spawn_actor returns None when a fixed spawn point is still
        # occupied. Clean up synchronously and retry the complete scenario so a
        # partially spawned ghost scene can never reach _simulator_step.
        destroy_spawned(list(self.vehicles_list))
        destroy_stale_fixed_spawn_actors()
        self.vehicles_list = []
        self.walker_probe = None
        self.walker_probe2 = None
        self.walker_probe3 = None

        blueprint_library = self.world.get_blueprint_library()
        last_error = None
        for attempt in range(1, 6):
            spawned = []
            try:
                static_actors = list(Ghost_probe_static_vehicles_in_Town05(
                    blueprint_library, self.world
                ))
                walkers = [
                    Ghost_probe_walk(blueprint_library, self.world),
                    Ghost_probe_walk2(blueprint_library, self.world),
                    Ghost_probe_walk3(blueprint_library, self.world),
                ]
                spawned = static_actors + walkers
                actor_names = [
                    'static_vehicle_1', 'static_vehicle_2', 'static_vehicle_3',
                    'static_vehicle_4', 'static_vehicle_5',
                    'walker_probe_1', 'walker_probe_2', 'walker_probe_3',
                ]
                missing = [
                    name for name, actor in zip(actor_names, spawned) if actor is None
                ]
                if missing:
                    raise RuntimeError(
                        "fixed actors could not be spawned: " + ", ".join(missing)
                    )

                self.walker_probe, self.walker_probe2, self.walker_probe3 = walkers
                self.vehicles_list = spawned
                self.world.tick()
                return
            except Exception as exc:
                last_error = exc
                print(
                    'Warning: ghost_static actor spawn attempt {0}/5 failed: {1}'.format(attempt, exc)
                )
                destroy_spawned(spawned)
                destroy_stale_fixed_spawn_actors()
                self.vehicles_list = []
                self.walker_probe = None
                self.walker_probe2 = None
                self.walker_probe3 = None
                time.sleep(0.1)

        raise RuntimeError(
            "Failed to create a complete ghost_static scene after 5 attempts. "
            "Check for stale actors or another client using the same CARLA port."
        )

    def reset_shelter_scenarios(self):
        # clear out old vehicles
        self.client.apply_batch([carla.command.DestroyActor(x) for x in self.vehicles_list])
        self.world.tick()
        self.vehicles_list = []

        # 随机车辆
        blueprints = self.world.get_blueprint_library().filter('vehicle.*')
        blueprints = [x for x in blueprints if int(x.get_attribute('number_of_wheels')) == 4]
        spawn_points = self.world.get_map().get_spawn_points()
        batch = []
        for n, transform in enumerate(spawn_points):
            if n >= 10:
                break
            blueprint = random.choice(blueprints)
            if blueprint.has_attribute('color'):
                color = random.choice(blueprint.get_attribute('color').recommended_values)
                blueprint.set_attribute('color', color)
            if blueprint.has_attribute('driver_id'):
                driver_id = random.choice(blueprint.get_attribute('driver_id').recommended_values)
                blueprint.set_attribute('driver_id', driver_id)
            blueprint.set_attribute('role_name', 'autopilot')
            batch.append(carla.command.SpawnActor(blueprint, transform).then(
                carla.command.SetAutopilot(carla.command.FutureActor, True)))

        for response in self.client.apply_batch_sync(batch, True):
            if response.error:
                pass
                # logging.error(response.error)
            else:
                self.vehicles_list.append(response.actor_id)

        # 特殊车辆
        blueprint_library = self.world.get_blueprint_library()
        try:
            other_vehicle_1, other_vehicle_2, self.other_vehicle_probe = \
                Ghost_probe_static_vehicles_in_Town04(blueprint_library, self.world)
            self.vehicles_list.append(other_vehicle_1)
            self.vehicles_list.append(other_vehicle_2)
            self.vehicles_list.append(self.other_vehicle_probe)
        except:
            self.client.apply_batch(
                [carla.command.DestroyActor(x) for x in self.vehicles_list])

    def compute_steer_action(self):
        control = self.agent.run_step()  # PID decides control.steer
        steer = control.steer
        throttle = control.throttle
        brake = control.brake
        throttle_brake = -brake
        if throttle > 0.:
            throttle_brake = throttle
        steer_action = np.array([steer, throttle_brake], dtype=np.float32)
        return steer_action

    def step(self, action):
        if self.multi_task is True:
            self.scene_counts += 1

        rewards = []
        for _ in range(self.frame_skip):  # default 1
            next_obs, reward, done, info = self._simulator_step(action)
            rewards.append(reward)
            if done:
                break
        return next_obs, np.mean(rewards), done, info  # just last info?

    def _simulator_step(self, action, dt=0.05):
        if self.scenarios == "ghost_static":
            #
            traffic_lights = self.world.get_actors().filter('traffic.traffic_light')
            for traffic_light in traffic_lights:
                traffic_light.set_green_time(20000)
                traffic_light.set_state(carla.TrafficLightState.Green)
            # ego speed location
            vehicle_velocity = self.vehicle.get_velocity()  # Vecor3D
            vehicle_velocity_xy = np.array([vehicle_velocity.x, vehicle_velocity.y])
            ego_speed = np.linalg.norm(vehicle_velocity_xy)
            vehicle_location = [self.vehicle.get_location().x, self.vehicle.get_location().y]

            # 1
            TargetLocation = [100.345070, 209.543823]
            current_position = np.array([self.walker_probe.get_location().x, self.walker_probe.get_location().y])
            dist_from_TargetLocation = np.linalg.norm(TargetLocation - current_position)
            dist_from_vehicle_location = np.linalg.norm(vehicle_location - current_position)
            if self.walker_flag is False and dist_from_vehicle_location < 30:
                pedestrain_control = carla.WalkerControl()
                # 设置行人速度
                if ego_speed > 3.0:
                    pedestrain_control.speed = 1.5
                else:
                    pedestrain_control.speed = 0.5

                pedestrain_rotation = carla.Rotation(0, 90, 0)
                pedestrain_control.direction = pedestrain_rotation.get_forward_vector()
                self.walker_probe.apply_control(pedestrain_control)
                self.walker_flag = True

            if self.walker_flag is True and (dist_from_TargetLocation < 1.0):
                control = carla.WalkerControl()
                control.direction.x = 0
                control.direction.z = 0
                control.direction.y = 0
                self.walker_probe.apply_control(control)
                self.walker_flag = False

            # 2
            TargetLocation2 = [172.017365, 165.795212]
            current_position2 = np.array([self.walker_probe2.get_location().x, self.walker_probe2.get_location().y])
            dist_from_TargetLocation2 = np.linalg.norm(TargetLocation2 - current_position2)
            dist_from_vehicle_location2 = np.linalg.norm(vehicle_location - current_position2)
            if self.walker_flag2 is False and dist_from_vehicle_location2 < 30:
                pedestrain_control = carla.WalkerControl()
                # 设置行人速度
                if ego_speed > 3.0:
                    pedestrain_control.speed = 2.5
                else:
                    pedestrain_control.speed = 1.5

                pedestrain_rotation = carla.Rotation(0, -90, 0)
                pedestrain_control.direction = pedestrain_rotation.get_forward_vector()
                self.walker_probe2.apply_control(pedestrain_control)
                self.walker_flag2 = True

            if self.walker_flag2 is True and (dist_from_TargetLocation2 < 1.0):
                control = carla.WalkerControl()
                control.direction.x = 0
                control.direction.z = 0
                control.direction.y = 0
                self.walker_probe2.apply_control(control)
                self.walker_flag2 = False

            # 3
            TargetLocation3 = [210.855362, 78.174706]
            current_position3 = np.array([self.walker_probe3.get_location().x, self.walker_probe3.get_location().y])
            dist_from_TargetLocation3 = np.linalg.norm(TargetLocation3 - current_position3)
            dist_from_vehicle_location3 = np.linalg.norm(vehicle_location - current_position3)
            if self.walker_flag3 is False and dist_from_vehicle_location3 < 40:
                pedestrain_control = carla.WalkerControl()
                # 设置行人速度
                if ego_speed > 3.0:
                    pedestrain_control.speed = 2.5
                else:
                    pedestrain_control.speed = 1.5

                pedestrain_rotation = carla.Rotation(0, 0, 0)
                pedestrain_control.direction = pedestrain_rotation.get_forward_vector()
                self.walker_probe3.apply_control(pedestrain_control)
                self.walker_flag3 = True

            if self.walker_flag3 is True and (dist_from_TargetLocation3 < 1.0):
                control = carla.WalkerControl()
                control.direction.x = 0
                control.direction.z = 0
                control.direction.y = 0
                self.walker_probe3.apply_control(control)
                self.walker_flag3 = False

        elif self.scenarios == "shelter_car":
            vehicle_velocity = self.vehicle.get_velocity()  # Vecor3D
            vehicle_velocity_xy = np.array([vehicle_velocity.x, vehicle_velocity.y])
            ego_speed = np.linalg.norm(vehicle_velocity_xy)
            current_position = np.array(
                [self.other_vehicle_probe.get_location().x, self.other_vehicle_probe.get_location().y])
            vehicle_location = [self.vehicle.get_location().x, self.vehicle.get_location().y]
            dist_from_vehicle_location = np.linalg.norm(vehicle_location - current_position)
            if 30 < dist_from_vehicle_location < 60:
                other_throttle = 1.0
            elif dist_from_vehicle_location <= 30:
                other_throttle = 0.6
            else:
                other_throttle = 0
            other_control = carla.VehicleControl(
                throttle=other_throttle,
                steer=0,
                brake=0.0,
                hand_brake=False,
                reverse=False,
                manual_gear_shift=False
            )

            self.other_vehicle_probe.apply_control(other_control)

        if self.render_display:
            if should_quit():
                return
            self.clock.tick()

        if action is not None:
            steer = float(action[0])
            throttle_brake = float(action[1])

            if throttle_brake >= 0.0:
                throttle = throttle_brake
                brake = 0.0
            else:
                throttle = 0.0
                brake = -throttle_brake

            if steer < -1.0 or steer > 1.0:
                print("steer:", steer)
            if not (-1.0 <= steer <= 1.0):
                print("steer:", steer)

            assert 0.0 <= throttle <= 1.0
            assert -1.0 <= steer <= 1.0
            assert 0.0 <= brake <= 1.0
            vehicle_control = carla.VehicleControl(
                throttle=throttle,
                steer=steer,
                brake=brake,
                hand_brake=False,
                reverse=False,
                manual_gear_shift=False
            )
            self.vehicle.apply_control(vehicle_control)
        else:
            throttle, steer, brake = 0., 0., 0.

        # Advance the simulation and wait for the configured cameras.
        images = self.sync_mode.tick(timeout=20.0)[1:]
        if self.render_display:
            image_rgb = images.pop(0)
        vlm_rgb = images.pop(0) if self.vlm_use else images[len(images) // 2]
        info = {}
        info['reason_each_episode_ended'] = ''
        dist_from_center, vel_s, speed, done, info = self.dist_from_center_lane(self.vehicle, info)

        collision_intensities_during_last_time_step = sum(self._collision_intensities_during_last_time_step)
        # print(collision_intensities_during_last_time_step)
        del self._collision_intensities_during_last_time_step[:]  # clear it ready for next time step
        assert collision_intensities_during_last_time_step >= 0.
        colliding = float(collision_intensities_during_last_time_step > 0.)
        if colliding:
            self.collide_count += 1
        else:
            self.collide_count = 0
        # 
        if self.collide_count >= self.collide_count_max:
            print("Episode fail: too many collisions ({})! (frame {})".format(speed, self.count))
            info['reason_each_episode_ended'] = 'too many collisions.'
            done = True

        # option add fixed goal
        if self.scenarios == "ghost_static" or self.scenarios == "shelter_car":
            # Line pressure punishment
            lane_invasion_times_during_last_time_step = sum(self._lane_invasion_intensities_during_last_time_step)
            assert lane_invasion_times_during_last_time_step >= 0.
            self.lane_invasion_count = lane_invasion_times_during_last_time_step
            if self.lane_invasion_count >= self.lane_invasion_count_max:
                print("Episode fail: too many lane_invasion ({})! (frame {})".format(speed, self.count))
                info['reason_each_episode_ended'] = 'too many lane_invasion.'
                done = True

            collision_cost = 0.001 * collision_intensities_during_last_time_step
            lane_invasion_cost = 0.01 * lane_invasion_times_during_last_time_step
            # reward = vel_s * dt - collision_cost - lane_invasion_cost - 0.1 * brake - 0.1 * abs(steer)
            reward = vel_s * dt - collision_cost - lane_invasion_cost - 0.1 * brake - 0.1 * abs(steer)

        elif self.scenarios == "highway":
            collision_cost = 0.0001 * collision_intensities_during_last_time_step
            reward = vel_s * dt - collision_cost - abs(steer)  # doesn't work if 0.001 cost collisions
            # or
            # collision_cost = 0.001 * collision_intensities_during_last_time_step
            # reward = vel_s * dt - collision_cost - 0.1 * brake - 0.1 * abs(steer)
        else:
            sys.exit()

        self.dist_s += vel_s * dt
        self.return_ += reward

        self.weather.tick()

        # Draw the display.
        if self.render_display:
            draw_image(self.display, image_rgb)
            if self.display_text:
                self.display.blit(self.font.render('frame %d' % self.count, True, (255, 255, 255)), (8, 10))
                self.display.blit(self.font.render(
                    'highway progression %4.1f m/s (%5.2f m) (%5.2f speed)' % (vel_s, self.dist_s, speed), True,
                    (255, 255, 255)), (8, 28))
                self.display.blit(self.font.render('%5.2f meters off center' % dist_from_center, True, (255, 255, 255)),
                                  (8, 46))
                self.display.blit(
                    self.font.render('%5.2f reward (return %.1f)' % (reward, self.return_), True, (255, 255, 255)),
                    (8, 64))
                self.display.blit(
                    self.font.render('%5.2f collision intensity ' % collision_intensities_during_last_time_step, True,
                                     (255, 255, 255)), (8, 82))
                self.display.blit(
                    self.font.render('%5.2f thottle, %5.2f steer, %5.2f brake' % (throttle, steer, brake), True,
                                     (255, 255, 255)), (8, 100))
                self.display.blit(self.font.render(str(self.weather), True, (255, 255, 255)), (8, 118))
            pygame.display.flip()

        rgbs = []
        self.image_front = vlm_rgb
        for im in images:
            bgra = np.array(im.raw_data).reshape(self.rl_image_size, self.rl_image_size, 4)  # BGRA format
            bgr = bgra[:, :, :3]  # BGR format (84 x 84 x 3)
            rgb = np.flip(bgr, axis=2)  # RGB format (84 x 84 x 3)
            rgbs.append(rgb)
        rgb = np.concatenate(rgbs, axis=1)  # (84 x 252 x 3)

        # Rowan added
        if self.render_display and self.save_display_images:
            image_name = os.path.join(self.image_dir, "display%08d.jpg" % self.count)
            pygame.image.save(self.display, image_name)
        if self.save_rl_images:
            image_name = os.path.join(self.image_dir, "rl%08d.png" % self.count)
            im = Image.fromarray(rgb)
            metadata = PngInfo()
            metadata.add_text("throttle", str(throttle))
            metadata.add_text("steer", str(steer))
            metadata.add_text("brake", str(brake))
            im.save(image_name, "PNG", pnginfo=metadata)

        self.count += 1

        next_obs = rgb  # (84 x 252 x 3) or (84 x 420 x 3)
        next_obs = np.transpose(next_obs, [2, 0, 1])  # 3 x 84 x 84/252/420
        assert next_obs.shape == self.observation_space.shape
        if self.count >= self._max_episode_steps:
            print("Episode success: I've reached the episode horizon ({}).".format(self._max_episode_steps))
            info['reason_each_episode_ended'] = 'success: I have reached the episode horizon.'
            done = True

        if speed < 0.02 and self.count >= 100 and self.count % 100 == 0:  # a hack, instead of a counter
            print("Episode fail: speed too small ({}), think I'm stuck! (frame {})".format(speed, self.count))
            info['reason_each_episode_ended'] = 'speed too small.'
            done = True

        info['crash_intensity'] = collision_intensities_during_last_time_step
        info['throttle'] = throttle
        info['steer'] = steer
        info['brake'] = brake
        info['distance'] = vel_s * dt

        if self.vlm_use is True:
            # current state
            ego_velocity = self.vehicle.get_velocity()
            selected_ego_velocity = np.sqrt(ego_velocity.x ** 2 + ego_velocity.y ** 2 + ego_velocity.z ** 2)
            transform = self.vehicle.get_transform()
            # 返回车辆的朝向（旋转）
            ego_orientation = transform.rotation.yaw

            bgra = np.array(vlm_rgb.raw_data).reshape(self.vlm_rgb_image_size_y, self.vlm_rgb_image_size_x, 4)
            bgr = bgra[:, :, :3]
            rgb_obs = np.flip(bgr, axis=2)
            info['vlm_rgb'] = rgb_obs
            info['selected_ego_velocity'] = selected_ego_velocity
            info['ego_orientation'] = ego_orientation

            return next_obs, reward, done, info

        return next_obs, reward, done, info

    def finish(self):
        if getattr(self, '_finished', False):
            return
        self._finished = True
        print('destroying actors.')
        self._close_sync_mode()

        actors = list(getattr(self, 'actor_list', []))
        self.actor_list = []
        for actor in actors:
            try:
                if getattr(actor, 'is_alive', False):
                    actor.destroy()
            except Exception as exc:
                print('Warning: failed to destroy CARLA actor: {0}'.format(exc))

        vehicles = list(getattr(self, 'vehicles_list', []))
        self.vehicles_list = []
        destroy_commands = []
        for vehicle in vehicles:
            try:
                actor_id = vehicle if isinstance(vehicle, int) else vehicle.id
                destroy_commands.append(carla.command.DestroyActor(actor_id))
            except Exception as exc:
                print('Warning: skipped expired CARLA vehicle: {0}'.format(exc))
        print('\ndestroying %d vehicles' % len(destroy_commands))
        if destroy_commands:
            try:
                self.client.apply_batch(destroy_commands)
            except Exception as exc:
                print('Warning: failed to destroy CARLA vehicles: {0}'.format(exc))
        time.sleep(0.5)
        pygame.quit()
        print('done.')

    def render(self, mode='rgb_array', height=None, width=None, camera_id=0):
        assert mode == 'rgb_array', 'only support rgb_array mode, given %s' % mode
        bgra = np.array(self.image_front.raw_data).reshape(self.image_front.height, self.image_front.width, 4)  # BGRA format
        bgr = bgra[:, :, :3]  # BGR format (84 x 84 x 3)
        rgb = np.flip(bgr, axis=2)  # RGB format (84 x 84 x 3)

        rgb_array = rgb.astype(np.uint8)  # 转换为 uint8 类型

        # 将 numpy 数组转换为 PIL 图像
        image = Image.fromarray(rgb_array, 'RGB')

        # 使用 Pillow 的 resize 方法进行调整大小
        # resized_image = image.resize((256, 256), Image.BILINEAR)

        # 将 PIL 图像转换回 numpy 数组
        resized_array = np.array(image)

        return resized_array


class LocalPlannerModified(LocalPlanner):

    def __del__(self):
        pass  # otherwise it deletes our vehicle object

    def run_step(self):
        return super().run_step(debug=False)  # otherwise by default shows waypoints, that interfere with our camera


class RoamingAgentModified(Agent):
    """
    RoamingAgent implements a basic agent that navigates scenes making random
    choices when facing an intersection.

    This agent respects traffic lights and other vehicles.
    """

    def __init__(self, vehicle, follow_traffic_lights=True):
        """

        :param vehicle: actor to apply to local planner logic onto
        """
        super(RoamingAgentModified, self).__init__(vehicle)
        self._proximity_threshold = 10.0  # meters
        self._state = AgentState.NAVIGATING
        self._follow_traffic_lights = follow_traffic_lights

        # for throttle 0.5, 0.75, 1.0
        args_lateral_dict = {
            'K_P': 1.0,
            'K_D': 0.005,
            'K_I': 0.0,
            'dt': 1.0 / 20.0}
        opt_dict = {'lateral_control_dict': args_lateral_dict}

        self._local_planner = LocalPlannerModified(self._vehicle, opt_dict)

    def run_step(self, debug=False):
        """
        Execute one step of navigation.
        :return: carla.VehicleControl
        """

        # is there an obstacle in front of us?
        hazard_detected = False

        # retrieve relevant elements for safe navigation, i.e.: traffic lights
        # and other vehicles
        actor_list = self._world.get_actors()
        vehicle_list = actor_list.filter("*vehicle*")
        lights_list = actor_list.filter("*traffic_light*")

        # check possible obstacles
        vehicle_state, vehicle = self._is_vehicle_hazard(vehicle_list)
        if vehicle_state:
            if debug:
                print('!!! VEHICLE BLOCKING AHEAD [{}])'.format(vehicle.id))

            self._state = AgentState.BLOCKED_BY_VEHICLE
            hazard_detected = True

        # check for the state of the traffic lights
        light_state, traffic_light = self._is_light_red(lights_list)
        if light_state and self._follow_traffic_lights:
            if debug:
                print('=== RED LIGHT AHEAD [{}])'.format(traffic_light.id))

            self._state = AgentState.BLOCKED_RED_LIGHT
            hazard_detected = True

        if hazard_detected:
            control = self.emergency_stop()
        else:
            self._state = AgentState.NAVIGATING
            # standard local planner behavior
            control = self._local_planner.run_step()

        return control
