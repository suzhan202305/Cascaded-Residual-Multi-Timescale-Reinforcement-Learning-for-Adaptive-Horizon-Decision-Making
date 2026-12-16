# -*- coding: utf-8 -*-
from __future__ import absolute_import
import carla
import random
import numpy as np
from scenarios.my_agents.navigation.basic_agent import BasicAgent


def Ghost_probe_two_static_vehicle(blueprint_library, world):
    #
    spawn_point = carla.Transform(carla.Location(x=-89.393974, y=6.247448, z=0.100000),
                                  carla.Rotation(pitch=0.000000, yaw=-0.139465, roll=0.000000))
    bp_vehicle = random.choice(blueprint_library.filter('vehicle.audi.tt'))
    other_vehicle_1 = world.try_spawn_actor(bp_vehicle, spawn_point)

    spawn_point = carla.Transform(carla.Location(x=-80.983971, y=6.285394, z=0.100000),
                                  carla.Rotation(pitch=0.000000, yaw=-0.139465, roll=0.000000))
    bp_vehicle = random.choice(blueprint_library.filter('vehicle.carlamotors.carlacola'))
    other_vehicle_2 = world.try_spawn_actor(bp_vehicle, spawn_point)

    spawn_point = carla.Transform(carla.Location(x=-72.393974, y=6.247448, z=0.100000),
                                  carla.Rotation(pitch=0.000000, yaw=-0.139465, roll=0.000000))
    bp_vehicle = random.choice(blueprint_library.filter('vehicle.carlamotors.carlacola'))
    other_vehicle_3 = world.try_spawn_actor(bp_vehicle, spawn_point)

    return other_vehicle_1, other_vehicle_2, other_vehicle_3



def Ghost_probe_walk(blueprint_library, world):
    pedestrain_blueprints = world.get_blueprint_library().filter("walker.pedestrian.0001")
    pedestrain = world.try_spawn_actor(random.choice(pedestrain_blueprints),
                                       carla.Transform(carla.Location(x=100.345070, y=202.543823, z=0.8)))
    return pedestrain


def Ghost_probe_walk2(blueprint_library, world):
    pedestrain_blueprints = world.get_blueprint_library().filter("walker.pedestrian.0001")
    pedestrain = world.try_spawn_actor(random.choice(pedestrain_blueprints),
                                       carla.Transform(carla.Location(x=184.017365, y=175.795212, z=0.8),
                                                       carla.Rotation(yaw=-96.712929)))
    return pedestrain


def Ghost_probe_walk3(blueprint_library, world):
    pedestrain_blueprints = world.get_blueprint_library().filter("walker.pedestrian.0001")
    pedestrain = world.try_spawn_actor(random.choice(pedestrain_blueprints),
                                       carla.Transform(carla.Location(x=202.855362, y=77.174706, z=0.8)))
    return pedestrain


def set_randome_vehicles(blueprint_library, world, transform):
    bp_vehicle = random.choice(blueprint_library.filter('vehicle.*'))
    other_vehicle = world.try_spawn_actor(bp_vehicle, transform)

    return other_vehicle


def Ghost_probe_static_vehicles_in_Town04(blueprint_library, world):
    #
    spawn_point = carla.Transform(carla.Location(x=247.665482, y=-249.579773, z=0.1),
                                  carla.Rotation(pitch=0.110608, yaw=-0.190857, roll=-0.004791))
    bp_vehicle = random.choice(blueprint_library.filter('vehicle.carlamotors.carlacola'))
    other_vehicle_1 = world.try_spawn_actor(bp_vehicle, spawn_point)

    spawn_point = carla.Transform(carla.Location(x=236.622574, y=-249.565918, z=0.1),
                                  carla.Rotation(pitch=0.145872, yaw=-0.110168, roll=0.000097))
    bp_vehicle = random.choice(blueprint_library.filter('vehicle.carlamotors.carlacola'))
    other_vehicle_2 = world.try_spawn_actor(bp_vehicle, spawn_point)

    #
    spawn_point = carla.Transform(carla.Location(x=255.031296, y=-266.097015, z=0.1),
                                  carla.Rotation(pitch=0.998724, yaw=89.731651, roll=0.000496))
    bp_vehicle = random.choice(blueprint_library.filter('vehicle.audi.tt'))
    other_vehicle_3 = world.try_spawn_actor(bp_vehicle, spawn_point)

    # goal_point = carla.Transform(carla.Location(x=255.159561, y=-230.889755, z=0.1))
    # agent = BasicAgent(other_vehicle_3, 0)
    # agent.set_destination((goal_point.location.x,
    #                        goal_point.location.y,
    #                        goal_point.location.z))

    return other_vehicle_1, other_vehicle_2, other_vehicle_3



def Ghost_probe_static_vehicles_in_Town03(blueprint_library, world):
    spawn_point = carla.Transform(carla.Location(x=232, y=112.892807, z=0.8), carla.Rotation(yaw=91.600464))
    bp_vehicle = random.choice(blueprint_library.filter('vehicle.carlamotors.carlacola'))
    other_vehicle_1 = world.spawn_actor(bp_vehicle, spawn_point)

    spawn_point = carla.Transform(carla.Location(x=51.122669, y=196.697327, z=0.8), carla.Rotation(yaw=177.6))
    bp_vehicle = random.choice(blueprint_library.filter('vehicle.carlamotors.carlacola'))
    other_vehicle_2 = world.spawn_actor(bp_vehicle, spawn_point)
    

    return other_vehicle_1, other_vehicle_2


def Ghost_probe_static_vehicles_in_Town05(blueprint_library, world):
    spawn_point = carla.Transform(carla.Location(x=93.345070, y=202, z=0.3), carla.Rotation(yaw=-7.600464))
    bp_vehicle = random.choice(blueprint_library.filter('vehicle.carlamotors.carlacola'))
    other_vehicle_1 = world.spawn_actor(bp_vehicle, spawn_point)

    spawn_point = carla.Transform(carla.Location(x=177.017365, y=179.2, z=0.3), carla.Rotation(yaw=-47.777145))
    bp_vehicle = random.choice(blueprint_library.filter('vehicle.carlamotors.carlacola'))
    other_vehicle_2 = world.spawn_actor(bp_vehicle, spawn_point)

    spawn_point = carla.Transform(carla.Location(x=203.034058, y=86.025894, z=0.3), carla.Rotation(yaw=-93.254410))
    bp_vehicle = random.choice(blueprint_library.filter('vehicle.carlamotors.carlacola'))
    other_vehicle_3 = world.spawn_actor(bp_vehicle, spawn_point)

    spawn_point = carla.Transform(carla.Location(x=104.133209, y=210.5, z=0.3), carla.Rotation(yaw=-7.210561))
    bp_vehicle = random.choice(blueprint_library.filter('vehicle.carlamotors.carlacola'))
    other_vehicle_4 = world.spawn_actor(bp_vehicle, spawn_point)

    spawn_point = carla.Transform(carla.Location(x=178.146729, y=166, z=0.3), carla.Rotation(yaw=-53.107674))
    bp_vehicle = random.choice(blueprint_library.filter('vehicle.carlamotors.carlacola'))
    other_vehicle_5 = world.spawn_actor(bp_vehicle, spawn_point)

    return other_vehicle_1, other_vehicle_2, other_vehicle_3, other_vehicle_4, other_vehicle_5