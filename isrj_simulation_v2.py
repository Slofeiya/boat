#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
导引头雷达-战斗机对抗场景间歇采样转发干扰(ISRJ)仿真
专门针对导弹导引头雷达与携带干扰机的战斗机对抗场景
作者: 雷达对抗仿真专家
版本: 2.0
日期: 2023-11-18
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.constants import c, pi
import h5py
import time
import os
from tqdm import tqdm
from typing import Dict, Tuple, Any, Optional
import json
from scipy.interpolate import interp1d

# 物理常量
LIGHT_SPEED = c  # 光速 (m/s)
BOLTZMANN = 1.380649e-24  # 玻尔兹曼常数
EARTH_RADIUS = 6371000  # 地球半径 (m)
GRAVITY = 9.81  # 重力加速度 (m/s²)


class SeekerMissileScenario:
    """导引头-战斗机对抗场景类"""

    def __init__(self, params: Dict[str, Any]):
        """
        初始化导引头-战斗机对抗场景

        参数:
        params -- 场景参数字典，包含:
            - missile_altitude: 导弹初始高度 (m)
            - missile_velocity: 导弹速度 (m/s)
            - missile_heading: 导弹初始航向 (度)
            - missile_pitch: 导弹初始俯仰角 (度)
            - fighter_altitude: 战斗机初始高度 (m)
            - fighter_velocity: 战斗机速度 (m/s)
            - fighter_heading: 战斗机初始航向 (度)
            - fighter_pitch: 战斗机初始俯仰角 (度)
            - initial_distance: 初始距离 (m)
            - engagement_type: 交战类型 ('head_on', 'tail_chase', 'flanking')
            - duration: 交战时长 (s)
            - fs: 采样率 (Hz)
            - guidance_law: 制导律 ('proportional', 'augmented_proportional')
            - fighter_maneuver: 战斗机机动类型 ('straight', 'evasive', 'beam')
        """
        self.params = params
        self._validate_params()

    def _validate_params(self):
        """验证参数有效性"""
        required_params = ['missile_altitude', 'missile_velocity', 'fighter_altitude',
                          'fighter_velocity', 'initial_distance', 'engagement_type',
                          'duration', 'fs', 'guidance_law', 'fighter_maneuver']

        for param in required_params:
            if param not in self.params:
                raise ValueError(f"缺少必要参数: {param}")

        # 检查导引头雷达典型参数范围
        if self.params['missile_velocity'] < 300 or self.params['missile_velocity'] > 1200:
            print("警告: 导弹速度超出典型空对空导弹范围 (300-1200 m/s, 1-4马赫)")

        if self.params['fighter_velocity'] < 150 or self.params['fighter_velocity'] > 600:
            print("警告: 战斗机速度超出典型范围 (150-600 m/s, 0.5-2马赫)")

        if self.params['initial_distance'] < 1000 or self.params['initial_distance'] > 30000:
            print("警告: 初始距离超出典型空对空交战范围 (1-30 km)")

    def generate_trajectories(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        生成导弹和战斗机的三维轨迹，考虑制导律和机动

        返回:
        missile_pos -- 导弹位置 [x, y, z] (m)
        missile_vel -- 导弹速度 [vx, vy, vz] (m/s)
        fighter_pos -- 战斗机位置 [x, y, z] (m)
        fighter_vel -- 战斗机速度 [vx, vy, vz] (m/s)
        """
        # 时间向量
        fs = self.params['fs']
        dt = 1/fs
        duration = self.params['duration']
        t = np.arange(0, duration, dt)
        N = len(t)

        # 初始化位置和速度
        missile_pos = np.zeros((N, 3))
        missile_vel = np.zeros((N, 3))
        fighter_pos = np.zeros((N, 3))
        fighter_vel = np.zeros((N, 3))

        # 设置初始条件
        initial_dist = self.params['initial_distance']
        missile_alt = self.params['missile_altitude']
        fighter_alt = self.params['fighter_altitude']

        # 根据交战类型设置初始位置
        engagement_type = self.params['engagement_type']
        if engagement_type == 'head_on':
            # 正面交战: 导弹和战斗机相向而行
            missile_pos[0] = np.array([0, 0, missile_alt])
            fighter_pos[0] = np.array([initial_dist, 0, fighter_alt])

            missile_heading = np.deg2rad(self.params.get('missile_heading', 0))
            fighter_heading = np.deg2rad(self.params.get('fighter_heading', 180))

        elif engagement_type == 'tail_chase':
            # 尾追: 导弹从后方追击
            missile_pos[0] = np.array([0, 0, missile_alt])
            fighter_pos[0] = np.array([initial_dist, 0, fighter_alt])

            missile_heading = np.deg2rad(self.params.get('missile_heading', 0))
            fighter_heading = np.deg2rad(self.params.get('fighter_heading', 0))

        elif engagement_type == 'flanking':
            # 侧向交战
            missile_pos[0] = np.array([0, -initial_dist/2, missile_alt])
            fighter_pos[0] = np.array([0, initial_dist/2, fighter_alt])

            missile_heading = np.deg2rad(self.params.get('missile_heading', 90))
            fighter_heading = np.deg2rad(self.params.get('fighter_heading', 270))

        else:
            raise ValueError(f"无效交战类型: {engagement_type}. 有效类型: 'head_on', 'tail_chase', 'flanking'")

        # 设置初始速度
        missile_speed = self.params['missile_velocity']
        fighter_speed = self.params['fighter_velocity']

        missile_pitch = np.deg2rad(self.params.get('missile_pitch', 0))
        fighter_pitch = np.deg2rad(self.params.get('fighter_pitch', 0))

        # 初始速度矢量
        missile_vel[0] = np.array([
            missile_speed * np.cos(missile_pitch) * np.sin(missile_heading),
            missile_speed * np.cos(missile_pitch) * np.cos(missile_heading),
            missile_speed * np.sin(missile_pitch)
        ])

        fighter_vel[0] = np.array([
            fighter_speed * np.cos(fighter_pitch) * np.sin(fighter_heading),
            fighter_speed * np.cos(fighter_pitch) * np.cos(fighter_heading),
            fighter_speed * np.sin(fighter_pitch)
        ])

        # 模拟交战过程
        for i in range(1, N):
            # 1. 更新战斗机位置 (根据机动类型)
            fighter_vel[i] = self._update_fighter_velocity(fighter_vel[i-1], dt, t[i])
            fighter_pos[i] = fighter_pos[i-1] + fighter_vel[i] * dt

            # 2. 计算相对位置
            rel_pos = fighter_pos[i-1] - missile_pos[i-1]
            rel_dist = np.linalg.norm(rel_pos)

            # 3. 计算导引头视线角速率
            if rel_dist > 100:  # 避免除零
                # 视线单位矢量
                los_unit = rel_pos / rel_dist

                # 相对速度
                rel_vel = fighter_vel[i-1] - missile_vel[i-1]

                # 视线角速率 (简化)
                vel_perp = rel_vel - np.dot(rel_vel, los_unit) * los_unit
                omega = np.linalg.norm(vel_perp) / rel_dist

                # 4. 应用制导律 (比例导引)
                guidance_law = self.params['guidance_law']
                if guidance_law == 'proportional':
                    N_coeff = 3.5  # 比例导引系数 (典型值3-5)
                    acceleration_cmd = N_coeff * omega * missile_speed

                elif guidance_law == 'augmented_proportional':
                    N_coeff = 4.0
                    # 增广项考虑目标机动
                    target_accel = np.linalg.norm(fighter_vel[i] - fighter_vel[i-1]) / dt if i > 1 else 0
                    acceleration_cmd = N_coeff * omega * missile_speed + 0.5 * target_accel

                else:
                    raise ValueError(f"无效制导律: {guidance_law}. 有效类型: 'proportional', 'augmented_proportional'")

                # 5. 计算导引头加速度指令 (在垂直于视线的方向)
                if rel_dist > 1000:  # 远距离时平滑加速度
                    acceleration_cmd *= 1000 / rel_dist

                # 6. 更新导弹速度 (简化动力学)
                # 假设导弹能立即响应加速度指令
                # 导弹速度方向调整
                if rel_dist > 50:  # 避免除零
                    # 目标方向
                    target_dir = rel_pos / rel_dist

                    # 当前速度方向
                    vel_dir = missile_vel[i-1] / np.linalg.norm(missile_vel[i-1]) if np.linalg.norm(missile_vel[i-1]) > 1 else np.array([1,0,0])

                    # 计算旋转轴和角度
                    rotation_axis = np.cross(vel_dir, target_dir)
                    if np.linalg.norm(rotation_axis) > 1e-6:
                        rotation_axis = rotation_axis / np.linalg.norm(rotation_axis)
                        cos_theta = np.dot(vel_dir, target_dir)
                        theta = np.arccos(np.clip(cos_theta, -1, 1))

                        # 根据加速度指令调整旋转角度
                        max_rotation = acceleration_cmd * dt / missile_speed
                        actual_rotation = min(theta, max_rotation)

                        # 罗德里格斯旋转公式
                        vel_rotated = (vel_dir * np.cos(actual_rotation) +
                                     np.cross(rotation_axis, vel_dir) * np.sin(actual_rotation) +
                                     rotation_axis * np.dot(rotation_axis, vel_dir) * (1 - np.cos(actual_rotation)))

                        missile_vel[i] = missile_speed * vel_rotated
                    else:
                        missile_vel[i] = missile_vel[i-1]
                else:
                    missile_vel[i] = missile_vel[i-1]

            else:
                # 近距离时保持最后速度
                missile_vel[i] = missile_vel[i-1]

            # 7. 更新导弹位置
            missile_pos[i] = missile_pos[i-1] + missile_vel[i] * dt

            # 8. 检查是否击中
            if np.linalg.norm(fighter_pos[i] - missile_pos[i]) < 10:  # 10米内视为击中
                # 填充剩余时间
                missile_pos[i+1:] = missile_pos[i]
                missile_vel[i+1:] = missile_vel[i]
                fighter_pos[i+1:] = fighter_pos[i]
                fighter_vel[i+1:] = fighter_vel[i]
                break

        return missile_pos, missile_vel, fighter_pos, fighter_vel

    def _update_fighter_velocity(self, current_vel: np.ndarray, dt: float, t: float) -> np.ndarray:
        """更新战斗机速度，考虑机动"""
        fighter_speed = self.params['fighter_velocity']
        maneuver_type = self.params['fighter_maneuver']

        if maneuver_type == 'straight':
            # 直线飞行
            return current_vel

        elif maneuver_type == 'evasive':
            # 机动规避 (正弦机动)
            period = 2.0  # 机动周期 (s)
            max_bank_angle = np.deg2rad(60)  # 最大滚转角

            # 根据时间计算机动相位
            phase = 2 * pi * t / period

            # 当前速度方向
            current_dir = current_vel / np.linalg.norm(current_vel)

            # 机动平面 (假设在水平面)
            up_dir = np.array([0, 0, 1])  # 向上方向
            if abs(np.dot(current_dir, up_dir)) > 0.9:  # 近似垂直时，使用其他方向
                up_dir = np.array([0, 1, 0])

            # 机动方向 (垂直于速度和向上方向)
            maneuver_dir = np.cross(current_dir, up_dir)
            maneuver_dir = maneuver_dir / np.linalg.norm(maneuver_dir)

            # 机动角度
            bank_angle = max_bank_angle * np.sin(phase)

            # 计算新的速度方向
            rotation_axis = current_dir
            cos_theta = np.cos(bank_angle)
            sin_theta = np.sin(bank_angle)

            # 罗德里格斯旋转
            new_dir = (current_dir * cos_theta +
                      np.cross(rotation_axis, current_dir) * sin_theta +
                      rotation_axis * np.dot(rotation_axis, current_dir) * (1 - cos_theta))

            return fighter_speed * new_dir

        elif maneuver_type == 'beam':
            # 横向机动 (保持与导弹垂直)
            # 简化：周期性左右机动
            period = 3.0
            max_turn_rate = np.deg2rad(15)  # 最大转弯率 (15度/秒)

            phase = 2 * pi * t / period
            turn_rate = max_turn_rate * np.sin(phase)

            # 当前方向
            current_dir = current_vel / np.linalg.norm(current_vel)

            # 转动轴 (假设在水平面)
            turn_axis = np.array([0, 0, 1])  # Z轴

            # 转动角度
            turn_angle = turn_rate * dt

            # 罗德里格斯旋转
            cos_theta = np.cos(turn_angle)
            sin_theta = np.sin(turn_angle)

            new_dir = (current_dir * cos_theta +
                      np.cross(turn_axis, current_dir) * sin_theta +
                      turn_axis * np.dot(turn_axis, current_dir) * (1 - cos_theta))

            return fighter_speed * new_dir

        else:
            raise ValueError(f"无效机动类型: {maneuver_type}. 有效类型: 'straight', 'evasive', 'beam'")

    def calculate_range_doppler(self, missile_pos: np.ndarray, missile_vel: np.ndarray,
                              fighter_pos: np.ndarray, fighter_vel: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算时变距离和径向速度 (考虑三维运动)

        参数同上
        """
        # 相对位置向量
        rel_pos = fighter_pos - missile_pos  # [N, 3]

        # 距离
        ranges = np.linalg.norm(rel_pos, axis=1)

        # 相对速度向量
        rel_vel = fighter_vel - missile_vel  # [N, 3]

        # 径向速度 (投影到视线方向)
        radial_vel = np.zeros(len(ranges))
        for i in range(len(ranges)):
            if ranges[i] > 1:  # 避免除零
                radial_vel[i] = np.dot(rel_vel[i], rel_pos[i]) / ranges[i]

        return ranges, radial_vel

    def calculate_aspect_angles(self, missile_pos: np.ndarray, missile_vel: np.ndarray,
                              fighter_pos: np.ndarray, fighter_vel: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算视角角 (俯仰角和方位角)

        返回:
        elevation_angles -- 俯仰角 (度)
        azimuth_angles -- 方位角 (度)
        """
        N = len(missile_pos)
        elevation_angles = np.zeros(N)
        azimuth_angles = np.zeros(N)

        for i in range(N):
            # 从导引头到战斗机的向量
            rel_pos = fighter_pos[i] - missile_pos[i]

            if np.linalg.norm(rel_pos) < 10:  # 太近时
                elevation_angles[i] = 0
                azimuth_angles[i] = 0
                continue

            # 归一化
            rel_pos = rel_pos / np.linalg.norm(rel_pos)

            # 俯仰角 (与XY平面的夹角)
            elevation_angles[i] = np.rad2deg(np.arcsin(rel_pos[2]))

            # 方位角 (在XY平面上的投影与X轴的夹角)
            xy_proj = np.sqrt(rel_pos[0]**2 + rel_pos[1]**2)
            if xy_proj > 1e-6:
                azimuth_angles[i] = np.rad2deg(np.arctan2(rel_pos[0], rel_pos[1]))

        return elevation_angles, azimuth_angles

    def atmospheric_attenuation(self, frequency: float, ranges: np.ndarray,
                               missile_alt: float, fighter_alt: float) -> np.ndarray:
        """
        导引头-战斗机场景的大气衰减模型
        """
        # Ku波段 (12-18 GHz) 或 Ka波段 (27-40 GHz) 的大气衰减
        if frequency < 12e9:
            print("警告: 导引头通常使用Ku/Ka波段，频率建议 > 12 GHz")

        # 根据高度调整衰减系数
        avg_alt = (missile_alt + fighter_alt) / 2

        # K波段典型衰减系数 (dB/km) - 简化模型
        if frequency < 20e9:  # Ku波段
            if avg_alt > 10000:
                alpha_db = 0.005  # 高空
            elif avg_alt > 5000:
                alpha_db = 0.02   # 中空
            else:
                alpha_db = 0.08   # 低空
        else:  # Ka波段
            if avg_alt > 10000:
                alpha_db = 0.01
            elif avg_alt > 5000:
                alpha_db = 0.05
            else:
                alpha_db = 0.2   # Ka波段低空衰减严重

        # 距离相关的衰减
        attenuation_db = alpha_db * (ranges / 1000)  # 转换为km

        # 转换为线性尺度
        attenuation_linear = 10**(-attenuation_db / 20)

        return attenuation_linear


class SeekerRadar:
    """导引头雷达系统"""

    def __init__(self, params: Dict[str, Any]):
        """
        初始化导引头雷达系统

        参数:
        params -- 雷达参数字典，包含:
            - fc: 载频 (Hz) (Ku/Ka波段)
            - bandwidth: 带宽 (Hz)
            - pulse_width: 脉宽 (s)
            - prf: 脉冲重复频率 (Hz)
            - peak_power: 峰值功率 (W) (导引头功率通常较低)
            - antenna_diameter: 天线孔径 (m)
            - noise_figure: 噪声系数 (dB)
            - beamwidth: 波束宽度 (度) (可选，如果不提供则根据天线尺寸计算)
        """
        self.params = params
        self._validate_params()

        # 计算天线增益 (如果未提供)
        if 'gain' not in params:
            self._calculate_antenna_gain()

    def _validate_params(self):
        """验证导引头雷达参数"""
        required_params = ['fc', 'bandwidth', 'pulse_width', 'prf', 'peak_power', 'antenna_diameter']

        for param in required_params:
            if param not in self.params:
                raise ValueError(f"缺少必要导引头雷达参数: {param}")

        # 检查导引头典型参数范围
        fc = self.params['fc']
        if fc < 12e9 or fc > 40e9:
            print(f"警告: 导引头雷达载频 {fc/1e9:.1f} GHz 超出典型Ku/Ka波段范围 (12-40 GHz)")

        antenna_diameter = self.params['antenna_diameter']
        if antenna_diameter < 0.05 or antenna_diameter > 0.3:
            print(f"警告: 导引头天线孔径 {antenna_diameter:.3f} m 超出典型范围 (5-30 cm)")

        peak_power = self.params['peak_power']
        if peak_power < 10 or peak_power > 500:
            print(f"警告: 导引头峰值功率 {peak_power:.0f} W 超出典型范围 (10-500 W)")

    def _calculate_antenna_gain(self):
        """计算天线增益 (抛物面天线)"""
        fc = self.params['fc']
        wavelength = LIGHT_SPEED / fc
        D = self.params['antenna_diameter']

        # 抛物面天线增益 (理想)
        aperture_efficiency = 0.6  # 典型口径效率
        gain_linear = aperture_efficiency * (pi * D / wavelength)**2

        # 转换为dB
        self.params['gain'] = 10 * np.log10(gain_linear)

        # 计算3dB波束宽度
        beamwidth = 70 * wavelength / D  # 近似公式，单位：度
        self.params['beamwidth'] = beamwidth

    def generate_lfm_signal(self, fs: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        生成线性调频(LFM)信号 (导引头常用)

        参数同上
        """
        fc = self.params['fc']
        bw = self.params['bandwidth']
        tau = self.params['pulse_width']
        fs = float(fs)

        # 采样点数
        N = int(np.ceil(tau * fs))
        t = np.arange(N) / fs

        # 调频率
        k = bw / tau

        # 生成复基带LFM信号
        lfm_signal = np.exp(1j * pi * k * t**2)

        # 应用窗函数减少旁瓣 (使用泰勒窗)
        # Use scipy.signal explicitly
        try:
            window = signal.windows.taylor(N, nbar=4, sll=30)
        except AttributeError:
             # Fallback if specific window function not found or syntax differs
             window = np.hamming(N)

        lfm_signal = lfm_signal * window

        return t, lfm_signal

    def calculate_snr(self, range_val: float, rcs: float, noise_figure: float = 4.0) -> float:
        """
        计算导引头雷达单脉冲SNR
        """
        if range_val < 100:  # 太近时限制
            range_val = 100

        fc = self.params['fc']
        wavelength = LIGHT_SPEED / fc
        peak_power = self.params['peak_power']
        gain_db = self.params['gain']
        gain_linear = 10**(gain_db / 10)
        bw = self.params['bandwidth']
        tau = self.params['pulse_width']

        # 雷达方程 (单程考虑发射/接收天线增益)
        # 导引头通常是单天线，所以增益平方
        numerator = peak_power * tau * (gain_linear**2) * (wavelength**2) * rcs
        denominator = (4*pi)**3 * (range_val**4) * BOLTZMANN * 290 * bw * (10**(noise_figure/10))

        snr_linear = numerator / denominator

        # 限制最小SNR (避免数值问题)
        snr_linear = max(snr_linear, 1e-6)

        return snr_linear

    def monopulse_processing(self, signal_sum: np.ndarray, signal_diff_az: np.ndarray,
                           signal_diff_el: np.ndarray) -> Tuple[float, float]:
        """
        单脉冲处理 (导引头常用)

        参数:
        signal_sum -- 和通道信号
        signal_diff_az -- 方位差通道信号
        signal_diff_el -- 俯仰差通道信号

        返回:
        azimuth_error -- 方位角误差 (弧度)
        elevation_error -- 俯仰角误差 (弧度)
        """
        # 简化单脉冲处理 (比幅单脉冲)
        sum_power = np.abs(signal_sum)**2
        diff_az_power = np.abs(signal_diff_az)**2
        diff_el_power = np.abs(signal_diff_el)**2

        # 避免除零
        epsilon = 1e-6

        # 角误差 (简化模型)
        if np.max(sum_power) > epsilon:
            azimuth_error = np.sum(diff_az_power) / (np.sum(sum_power) + epsilon)
            elevation_error = np.sum(diff_el_power) / (np.sum(sum_power) + epsilon)
        else:
            azimuth_error = 0
            elevation_error = 0

        return azimuth_error, elevation_error

    def pulse_doppler_processing(self, pulse_sequence: np.ndarray, prf: float) -> np.ndarray:
        """
        脉冲多普勒处理

        参数:
        pulse_sequence -- 脉冲序列 [脉冲数, 采样点数]
        prf -- 脉冲重复频率 (Hz)

        返回:
        range_doppler_map -- 距离-多普勒图
        """
        num_pulses = pulse_sequence.shape[0]

        # 距离压缩 (每个脉冲)
        _, ref_signal = self.generate_lfm_signal(self.params['fs'])
        compressed_pulses = np.zeros_like(pulse_sequence, dtype=complex)

        for i in range(num_pulses):
            compressed_pulses[i] = self.pulse_compression(pulse_sequence[i], ref_signal)

        # 多普勒处理 (FFT across pulses)
        range_doppler_map = np.fft.fftshift(np.fft.fft(compressed_pulses, axis=0), axes=0)

        return range_doppler_map

    def pulse_compression(self, received_signal: np.ndarray, reference_signal: np.ndarray) -> np.ndarray:
        """脉冲压缩处理 (同上)"""
        N = len(received_signal)
        ref_fft = np.fft.fft(np.conj(reference_signal[::-1]), N)
        recv_fft = np.fft.fft(received_signal, N)

        compressed = np.fft.ifft(recv_fft * ref_fft)

        return compressed


class FighterJammer:
    """战斗机载干扰机"""

    JAMMING_TYPES = {
        11: "direct",    # 间歇采样直接转发
        12: "repeat",    # 间歇采样重复转发
        13: "circular",  # 间歇采样循环转发
    }

    def __init__(self, params: Dict[str, Any]):
        """
        初始化战斗机载干扰机

        参数:
        params -- 干扰机参数，包含:
            - max_power: 最大干扰功率 (W)
            - response_time: 响应时间 (s)
            - frequency_range: 工作频率范围 [min, max] (Hz)
            - jamming_delay: 转发延迟 (s)
            - max_range_gate_pull: 最大距离门拖引速度 (m/s)
            - max_velocity_gate_pull: 最大速度门拖引速度 (m/s²)
        """
        self.params = params
        self._validate_params()

    def _validate_params(self):
        """验证干扰机参数"""
        required_params = ['max_power', 'response_time', 'frequency_range']

        for param in required_params:
            if param not in self.params:
                raise ValueError(f"缺少必要干扰机参数: {param}")

        # 检查战斗机载干扰机典型参数
        max_power = self.params['max_power']
        if max_power < 100 or max_power > 5000:
            print(f"警告: 战斗机干扰机功率 {max_power:.0f} W 超出典型范围 (100-5000 W)")

        response_time = self.params['response_time']
        if response_time < 1e-6 or response_time > 100e-6:
            print(f"警告: 干扰机响应时间 {response_time*1e6:.1f} μs 超出典型范围 (1-100 μs)")

    def generate_isrj(self, radar_signal: np.ndarray, fs: float, jamming_type: int,
                    scenario_params: Dict[str, Any], missile_state: Dict[str, Any],
                    fighter_state: Dict[str, Any]) -> np.ndarray:
        """
        生成间歇采样转发干扰，考虑战斗机机动和导引头状态
        """
        if jamming_type not in self.JAMMING_TYPES:
            raise ValueError(f"无效的干扰类型: {jamming_type}. 有效类型: {list(self.JAMMING_TYPES.keys())}")

        # 根据干扰类型和交战状态选择参数
        jamming_params = self._select_jamming_params(jamming_type, scenario_params,
                                                   missile_state, fighter_state)

        # 生成基础干扰信号
        if jamming_type in [11, 12, 13]:
            jamming_signal = self._generate_basic_isrj(radar_signal, fs, jamming_type, jamming_params)
        else:
            # 默认使用重复转发
            jamming_signal = self._generate_basic_isrj(radar_signal, fs, 12, jamming_params)

        # 应用干扰机功率限制
        max_power = self.params['max_power']
        current_power = np.mean(np.abs(jamming_signal)**2)

        if current_power > 0:
            scaling = np.sqrt(max_power / current_power)
            jamming_signal *= np.min([1.0, scaling])

        return jamming_signal

    def _select_jamming_params(self, jamming_type: int, scenario_params: Dict[str, Any],
                             missile_state: Dict[str, Any], fighter_state: Dict[str, Any]) -> Dict[str, float]:
        """根据交战状态智能选择干扰参数"""
        params = {}
        range_val = missile_state['range']
        radial_vel = missile_state['radial_velocity']
        snr = missile_state['snr']

        # 基础参数
        fs = scenario_params['fs']

        # 根据距离调整干扰参数
        if range_val > 10000:  # 远距离
            params['sample_width'] = 2e-6    # 2 μs
            params['sample_period'] = 8e-6   # 8 μs
            params['delay'] = 5e-6           # 5 μs
            params['freq_shift'] = 10e3      # 10 kHz
        elif range_val > 5000:  # 中距离
            params['sample_width'] = 1e-6    # 1 μs
            params['sample_period'] = 4e-6   # 4 μs
            params['delay'] = 3e-6           # 3 μs
            params['freq_shift'] = 50e3      # 50 kHz
        else:  # 近距离
            params['sample_width'] = 0.5e-6  # 0.5 μs
            params['sample_period'] = 2e-6   # 2 μs
            params['delay'] = 1e-6           # 1 μs
            params['freq_shift'] = 100e3     # 100 kHz

        # 根据SNR调整 (SNR高时增强干扰)
        if snr > 10:
            params['sample_width'] *= 0.8  # 缩短采样脉宽
            params['sample_period'] *= 0.7 # 缩短采样周期

        # 根据干扰类型特殊参数
        if jamming_type == 12:  # 重复转发
            if range_val > 8000:
                params['repeat_count'] = 5
            elif range_val > 3000:
                params['repeat_count'] = 3
            else:
                params['repeat_count'] = 2

        elif jamming_type == 13:  # 循环转发
            params['cycle_count'] = 3 if range_val > 5000 else 2

        return params

    def _generate_basic_isrj(self, signal: np.ndarray, fs: float, jamming_type: int,
                           params: Dict[str, float]) -> np.ndarray:
        """生成基础ISRJ干扰"""
        N = len(signal)
        jamming = np.zeros(N, dtype=complex)
        t = np.arange(N) / fs

        # 采样参数
        sample_width = int(params['sample_width'] * fs)
        sample_period = int(params['sample_period'] * fs)
        delay = int(params['delay'] * fs)
        freq_shift = params['freq_shift']

        # 生成采样门控
        gate = np.zeros(N)
        for i in range(0, N, sample_period):
            if i + sample_width < N:
                gate[i:i+sample_width] = 1

        sampled_signal = signal * gate

        # 应用频移
        phase_shift = 2 * pi * freq_shift * t
        sampled_signal = sampled_signal * np.exp(1j * phase_shift)

        if jamming_type == 11:  # 直接转发
            if delay > 0 and delay < N:
                jamming[delay:] = sampled_signal[:-delay]
            else:
                jamming = sampled_signal

        elif jamming_type == 12:  # 重复转发
            repeat_count = params.get('repeat_count', 3)
            for r in range(repeat_count):
                current_delay = delay + r * sample_period
                if current_delay < N:
                    if current_delay > 0:
                        jamming[current_delay:] += sampled_signal[:-current_delay] if current_delay < N else sampled_signal
                    else:
                        jamming += sampled_signal

        elif jamming_type == 13:  # 循环转发
            cycle_count = params.get('cycle_count', 3)
            current_signal = sampled_signal.copy()

            for cycle in range(cycle_count):
                if delay > 0 and delay < N:
                    delayed = np.zeros(N, dtype=complex)
                    delayed[delay:] = current_signal[:-delay]
                    jamming += delayed

                    # 为下一周期准备
                    current_signal = delayed * gate
                else:
                    jamming += current_signal
                    current_signal = current_signal * gate

        # 归一化幅度
        max_amp = np.max(np.abs(jamming))
        if max_amp > 1e-6:
            jamming = jamming / max_amp

        return jamming


class FighterRCS:
    """战斗机RCS模型"""

    def __init__(self, fighter_type: str = 'modern'):
        """
        初始化战斗机RCS模型

        参数:
        fighter_type -- 战斗机类型 ('modern', '4gen', 'stealth')
        """
        self.fighter_type = fighter_type
        self._load_rcs_model()

    def _load_rcs_model(self):
        """加载RCS模型数据 (简化)"""
        # 典型战斗机RCS特性
        if self.fighter_type == 'modern':  # 现代战斗机 (F-16, F/A-18等)
            self.base_rcs = {
                'front': 3.0,    # 正前方 (m²)
                'side': 8.0,     # 侧面
                'rear': 5.0      # 后方
            }
            self.aspect_variance = 0.3  # 视角起伏系数

        elif self.fighter_type == '4gen':  # 4代机 (F-15, Su-27等)
            self.base_rcs = {
                'front': 5.0,
                'side': 12.0,
                'rear': 8.0
            }
            self.aspect_variance = 0.4

        elif self.fighter_type == 'stealth':  # 隐身战斗机 (F-22, F-35)
            self.base_rcs = {
                'front': 0.1,    # 隐身设计
                'side': 1.5,
                'rear': 2.0
            }
            self.aspect_variance = 0.2

        else:
            raise ValueError(f"无效战斗机类型: {self.fighter_type}. 有效类型: 'modern', '4gen', 'stealth'")

    def calculate_rcs(self, elevation_angle: float, azimuth_angle: float,
                     frequency: float) -> float:
        """
        计算特定视角和频率下的RCS

        参数:
        elevation_angle -- 俯仰角 (度)
        azimuth_angle -- 方位角 (度)
        frequency -- 频率 (Hz)

        返回:
        rcs_value -- RCS (m²)
        """
        # 归一化角度到0-360度
        azimuth_angle = azimuth_angle % 360
        if azimuth_angle > 180:
            azimuth_angle -= 360

        # 确定主要视角
        abs_az = abs(azimuth_angle)
        if abs_az < 30:  # 前方
            base_rcs = self.base_rcs['front']
        elif abs_az > 150:  # 后方
            base_rcs = self.base_rcs['rear']
        else:  # 侧面
            base_rcs = self.base_rcs['side']

        # 应用视角平滑过渡
        if 30 <= abs_az < 60:  # 前-侧过渡
            weight = (abs_az - 30) / 30
            base_rcs = self.base_rcs['front'] * (1 - weight) + self.base_rcs['side'] * weight
        elif 120 <= abs_az < 150:  # 侧-后过渡
            weight = (abs_az - 120) / 30
            base_rcs = self.base_rcs['side'] * (1 - weight) + self.base_rcs['rear'] * weight

        # 俯仰角影响 (简化)
        elevation_factor = 1.0 + 0.2 * np.sin(np.deg2rad(elevation_angle))**2

        # 频率影响 (X波段以上，RCS相对稳定)
        if frequency < 10e9:  # S/X波段
            freq_factor = 1.0
        elif frequency < 20e9:  # Ku波段
            freq_factor = 1.2
        else:  # Ka波段
            freq_factor = 1.5

        # 应用随机起伏 (Swerling II模型)
        rcs_variance = base_rcs * self.aspect_variance
        rcs_value = np.random.rayleigh(scale=np.sqrt(base_rcs/2))**2

        # 最终RCS
        rcs_value = rcs_value * elevation_factor * freq_factor

        # 限制最小RCS
        rcs_value = max(rcs_value, 0.01)

        return rcs_value


class ISRJDataGenerator:
    """ISRJ数据集生成器 (导引头-战斗机场景)"""

    def __init__(self, scenario_params: Dict[str, Any], radar_params: Dict[str, Any],
                 jammer_params: Dict[str, Any]):
        """
        初始化数据集生成器

        参数:
        scenario_params -- 场景参数
        radar_params -- 导引头雷达参数
        jammer_params -- 战斗机干扰机参数
        """
        self.scenario = SeekerMissileScenario(scenario_params)
        self.radar = SeekerRadar(radar_params)
        self.jammer = FighterJammer(jammer_params)
        self.fighter_rcs = FighterRCS(fighter_type='modern')  # 现代战斗机

    def generate_single_engagement(self, jamming_type: int, jamming_enabled: bool = True,
                                 fighter_type: str = 'modern') -> Dict[str, Any]:
        """
        生成单次交战数据

        参数:
        jamming_type -- 干扰类型 (11-15)
        jamming_enabled -- 是否启用干扰
        fighter_type -- 战斗机类型

        返回:
        engagement_data -- 包含完整交战数据的字典
        """
        fs = self.scenario.params['fs']
        dt = 1/fs
        duration = self.scenario.params['duration']
        t = np.arange(0, duration, dt)
        N = len(t)

        # 1. 生成轨迹
        missile_pos, missile_vel, fighter_pos, fighter_vel = self.scenario.generate_trajectories()

        # 2. 计算距离、径向速度和视角角
        ranges, radial_vel = self.scenario.calculate_range_doppler(
            missile_pos, missile_vel, fighter_pos, fighter_vel
        )

        elevation_angles, azimuth_angles = self.scenario.calculate_aspect_angles(
            missile_pos, missile_vel, fighter_pos, fighter_vel
        )

        # 3. 生成雷达信号
        _, radar_pulse = self.radar.generate_lfm_signal(fs)
        N_pulse = len(radar_pulse)

        # 4. 初始化接收信号
        received_signal = np.zeros(N, dtype=complex)
        target_signal = np.zeros(N, dtype=complex)
        jamming_signal = np.zeros(N, dtype=complex)

        # 5. 脉冲参数
        prf = self.radar.params['prf']
        pulse_interval = 1 / prf
        num_pulses = int(duration * prf)

        # 6. 逐脉冲处理
        for pulse_idx in range(num_pulses):
            # 脉冲时间
            t_pulse = pulse_idx * pulse_interval
            pulse_start_idx = int(t_pulse * fs)

            if pulse_start_idx >= N:
                break

            # 当前脉冲的中间时刻
            t_mid = t_pulse + pulse_interval/2
            mid_idx = int(t_mid * fs)
            if mid_idx >= N:
                mid_idx = N-1

            # 获取当前状态
            range_mid = ranges[mid_idx]
            vel_mid = radial_vel[mid_idx]
            elev_mid = elevation_angles[mid_idx]
            az_mid = azimuth_angles[mid_idx]

            # 7. 计算目标RCS
            fighter_rcs = self.fighter_rcs.calculate_rcs(elev_mid, az_mid, self.radar.params['fc'])

            # 8. 计算SNR
            snr_linear = self.radar.calculate_snr(range_mid, fighter_rcs)
            snr_db = 10 * np.log10(snr_linear + 1e-12)

            # 9. 生成目标回波
            if range_mid > 100:  # 有效距离
                # 双程时延
                delay = 2 * range_mid / LIGHT_SPEED
                delay_idx = int(delay * fs)

                # 多普勒频移
                doppler_freq = 2 * vel_mid / (LIGHT_SPEED / self.radar.params['fc'])

                # 大气衰减
                atm_att = self.scenario.atmospheric_attenuation(
                    self.radar.params['fc'], range_mid,
                    self.scenario.params['missile_altitude'],
                    self.scenario.params['fighter_altitude']
                )

                # 回波幅度 (考虑SNR)
                amplitude = np.sqrt(snr_linear) * atm_att

                # 生成回波信号 (应用时延、多普勒和衰减)
                if pulse_start_idx + delay_idx + N_pulse < N:
                    # 多普勒相位
                    t_local = np.arange(N_pulse) / fs
                    phase_shift = 2 * pi * doppler_freq * t_local

                    echo = amplitude * radar_pulse * np.exp(1j * phase_shift)

                    # 添加到接收信号
                    target_signal[pulse_start_idx + delay_idx:pulse_start_idx + delay_idx + N_pulse] += echo

            # 10. 生成干扰信号 (如果启用)
            if jamming_enabled:
                # 导弹状态 (用于干扰机决策)
                missile_state = {
                    'range': range_mid,
                    'radial_velocity': vel_mid,
                    'snr': snr_db,
                    'carrier_frequency': self.radar.params['fc'],
                    'beamwidth': self.radar.params.get('beamwidth', 10)
                }

                # 战斗机状态
                fighter_state = {
                    'position': fighter_pos[mid_idx],
                    'velocity': fighter_vel[mid_idx],
                    'rcs': fighter_rcs
                }

                # 生成干扰信号 (在脉冲位置)
                if pulse_start_idx + N_pulse < N:
                    pulse_segment = np.zeros(N_pulse, dtype=complex)

                    # 在脉冲位置插入雷达信号
                    signal_start = max(0, int(delay * fs) - N_pulse//2)
                    signal_end = min(N_pulse, signal_start + N_pulse)

                    if signal_start >= 0 and signal_end <= N_pulse:
                        pulse_segment[signal_start:signal_end] = radar_pulse[:signal_end-signal_start]

                    # 生成干扰
                    jamming_pulse = self.jammer.generate_isrj(
                        pulse_segment, fs, jamming_type,
                        self.scenario.params, missile_state, fighter_state
                    )

                    # 添加到干扰信号中
                    jamming_signal[pulse_start_idx:pulse_start_idx + N_pulse] += jamming_pulse

        # 11. 添加噪声
        noise_power = 1.0  # 归一化
        noise = (np.random.normal(scale=np.sqrt(noise_power/2), size=N) +
                1j * np.random.normal(scale=np.sqrt(noise_power/2), size=N))

        # 12. 合成接收信号
        received_signal = target_signal + jamming_signal + noise

        # 13. 准备输出数据
        engagement_data = {
            'time': t,
            'missile_trajectory': {
                'position': missile_pos,
                'velocity': missile_vel
            },
            'fighter_trajectory': {
                'position': fighter_pos,
                'velocity': fighter_vel
            },
            'range_profile': ranges,
            'radial_velocity': radial_vel,
            'aspect_angles': {
                'elevation': elevation_angles,
                'azimuth': azimuth_angles
            },
            'signals': {
                'received': received_signal,
                'target': target_signal,
                'jamming': jamming_signal,
                'noise': noise
            },
            'metadata': {
                'jamming_type': jamming_type,
                'jamming_enabled': jamming_enabled,
                'fighter_type': fighter_type,
                'scenario_params': self.scenario.params,
                'radar_params': self.radar.params,
                'jammer_params': self.jammer.params,
                'timestamp': time.time()
            }
        }

        return engagement_data

    def generate_dataset(self, output_path: str, num_samples: int = 20,
                       jamming_types: list = [11, 12, 13],
                       jamming_prob: float = 0.8):
        """
        生成完整数据集

        参数:
        output_path -- HDF5文件输出路径
        num_samples -- 总样本数
        jamming_types -- 干扰类型列表
        jamming_prob -- 干扰出现概率
        """
        print(f"开始生成导引头-战斗机对抗ISRJ数据集，总样本数: {num_samples}")
        start_time = time.time()

        # 创建HDF5文件
        with h5py.File(output_path, 'w') as f:
            # 创建组
            signals_group = f.create_group('signals')
            trajectories_group = f.create_group('trajectories')
            metadata_group = f.create_group('metadata')

            # 获取一个样本来确定维度
            sample_engagement = self.generate_single_engagement(jamming_type=12, jamming_enabled=True)
            N = len(sample_engagement['time'])

            # 创建数据集
            signals_group.create_dataset('received', (num_samples, N), dtype='complex64')
            signals_group.create_dataset('target', (num_samples, N), dtype='complex64')
            signals_group.create_dataset('jamming', (num_samples, N), dtype='complex64')

            trajectories_group.create_dataset('missile_pos', (num_samples, N, 3), dtype='float32')
            trajectories_group.create_dataset('missile_vel', (num_samples, N, 3), dtype='float32')
            trajectories_group.create_dataset('fighter_pos', (num_samples, N, 3), dtype='float32')
            trajectories_group.create_dataset('fighter_vel', (num_samples, N, 3), dtype='float32')

            metadata_group.create_dataset('range', (num_samples, N), dtype='float32')
            metadata_group.create_dataset('radial_velocity', (num_samples, N), dtype='float32')
            metadata_group.create_dataset('elevation_angle', (num_samples, N), dtype='float32')
            metadata_group.create_dataset('azimuth_angle', (num_samples, N), dtype='float32')
            metadata_group.create_dataset('jamming_type', (num_samples,), dtype='uint8')
            metadata_group.create_dataset('jamming_enabled', (num_samples,), dtype='bool')
            metadata_group.create_dataset('fighter_type', (num_samples,), dtype='S10')

            # 存储系统参数
            params_group = f.create_group('system_parameters')
            params_group.create_dataset('scenario_params', data=json.dumps(self.scenario.params))
            params_group.create_dataset('radar_params', data=json.dumps(self.radar.params))
            params_group.create_dataset('jammer_params', data=json.dumps(self.jammer.params))

            # 生成样本
            for i in tqdm(range(num_samples), desc="生成交战样本"):
                # 随机选择参数
                jamming_type = np.random.choice(jamming_types)
                jamming_enabled = np.random.random() < jamming_prob
                fighter_type = np.random.choice(['modern', '4gen', 'stealth'],
                                              p=[0.6, 0.3, 0.1])

                # 生成交战数据
                engagement = self.generate_single_engagement(
                    jamming_type=jamming_type,
                    jamming_enabled=jamming_enabled,
                    fighter_type=fighter_type
                )

                # 存储数据
                signals_group['received'][i] = engagement['signals']['received']
                signals_group['target'][i] = engagement['signals']['target']
                signals_group['jamming'][i] = engagement['signals']['jamming']

                trajectories_group['missile_pos'][i] = engagement['missile_trajectory']['position']
                trajectories_group['missile_vel'][i] = engagement['missile_trajectory']['velocity']
                trajectories_group['fighter_pos'][i] = engagement['fighter_trajectory']['position']
                trajectories_group['fighter_vel'][i] = engagement['fighter_trajectory']['velocity']

                metadata_group['range'][i] = engagement['range_profile']
                metadata_group['radial_velocity'][i] = engagement['radial_velocity']
                metadata_group['elevation_angle'][i] = engagement['aspect_angles']['elevation']
                metadata_group['azimuth_angle'][i] = engagement['aspect_angles']['azimuth']
                metadata_group['jamming_type'][i] = jamming_type
                metadata_group['jamming_enabled'][i] = jamming_enabled
                metadata_group['fighter_type'][i] = fighter_type.encode('utf-8')

        elapsed_time = time.time() - start_time
        print(f"数据集生成完成! 耗时: {elapsed_time:.2f}秒")
        print(f"数据集保存至: {output_path}")

        return output_path

    def visualize_engagement(self, engagement_data: Dict[str, Any],
                           save_path: Optional[str] = None):
        """
        可视化单次交战

        参数:
        engagement_data -- 交战数据
        save_path -- 保存路径
        """
        t = engagement_data['time']
        ranges = engagement_data['range_profile']
        radial_vel = engagement_data['radial_velocity']
        received_signal = engagement_data['signals']['received']
        target_signal = engagement_data['signals']['target']
        jamming_signal = engagement_data['signals']['jamming']

        # 提取I/Q通道用于显示
        I_channel = np.real(received_signal)
        Q_channel = np.imag(received_signal)

        plt.figure(figsize=(15, 12))

        # 1. 距离-时间图
        plt.subplot(3, 2, 1)
        plt.plot(t * 1000, ranges / 1000, 'b-', linewidth=2)  # 转换为km
        plt.xlabel('时间 (ms)')
        plt.ylabel('距离 (km)')
        plt.title('导弹-战斗机距离变化')
        plt.grid(True)

        # 标记最近距离
        min_idx = np.argmin(ranges)
        plt.plot(t[min_idx] * 1000, ranges[min_idx] / 1000, 'ro', markersize=8, label=f'最近距离: {ranges[min_idx]/1000:.2f} km')
        plt.legend()

        # 2. 径向速度-时间图
        plt.subplot(3, 2, 2)
        plt.plot(t * 1000, radial_vel, 'g-', linewidth=2)
        plt.xlabel('时间 (ms)')
        plt.ylabel('径向速度 (m/s)')
        plt.title('径向速度变化')
        plt.grid(True)

        # 3. 接收信号时域波形
        plt.subplot(3, 2, 3)
        plot_samples = min(2000, len(I_channel))  # 限制显示点数
        time_us = t[:plot_samples] * 1e6  # 转换为μs

        plt.plot(time_us, I_channel[:plot_samples], 'b-', linewidth=1, label='I通道')
        plt.plot(time_us, Q_channel[:plot_samples], 'r-', linewidth=1, label='Q通道')

        plt.xlabel('时间 (μs)')
        plt.ylabel('幅度')
        plt.title('接收信号时域波形')
        plt.legend()
        plt.grid(True)

        # 4. 信号频谱
        plt.subplot(3, 2, 4)
        fs = self.scenario.params['fs']
        freqs, psd = signal.welch(received_signal, fs=fs, nperseg=1024, return_onesided=False)
        freqs = np.fft.fftshift(freqs) / 1e6  # 转换为MHz
        psd = np.fft.fftshift(10 * np.log10(psd + 1e-12))

        # 只显示中心部分
        center_idx = len(freqs) // 2
        show_range = 200  # 显示200MHz范围
        start_idx = max(0, center_idx - show_range)
        end_idx = min(len(freqs), center_idx + show_range)

        plt.plot(freqs[start_idx:end_idx], psd[start_idx:end_idx], 'm-')
        plt.xlabel('频率 (MHz)')
        plt.ylabel('功率谱密度 (dB/Hz)')
        plt.title('接收信号频谱')
        plt.grid(True)

        # 5. 干扰/目标功率比较
        plt.subplot(3, 2, 5)
        window_size = 100  # 滑动窗口大小
        target_power = np.convolve(np.abs(target_signal)**2, np.ones(window_size)/window_size, mode='same')
        jamming_power = np.convolve(np.abs(jamming_signal)**2, np.ones(window_size)/window_size, mode='same')
        received_power = np.convolve(np.abs(received_signal)**2, np.ones(window_size)/window_size, mode='same')

        plt.plot(t * 1000, 10 * np.log10(target_power + 1e-12), 'b-', linewidth=2, label='目标信号')
        plt.plot(t * 1000, 10 * np.log10(jamming_power + 1e-12), 'r-', linewidth=2, label='干扰信号')
        plt.plot(t * 1000, 10 * np.log10(received_power + 1e-12), 'g-', linewidth=2, label='接收信号')

        plt.xlabel('时间 (ms)')
        plt.ylabel('功率 (dB)')
        plt.title('信号功率时变特性')
        plt.legend()
        plt.grid(True)

        # 6. 3D轨迹
        plt.subplot(3, 2, 6)
        missile_pos = engagement_data['missile_trajectory']['position']
        fighter_pos = engagement_data['fighter_trajectory']['position']

        # 选择每10个点绘制，避免太密集
        step = max(1, len(t) // 100)

        plt.plot(missile_pos[::step, 0]/1000, missile_pos[::step, 1]/1000, 'b-', linewidth=2, label='导弹轨迹')
        plt.plot(fighter_pos[::step, 0]/1000, fighter_pos[::step, 1]/1000, 'r-', linewidth=2, label='战斗机轨迹')

        # 标记起点和终点
        plt.plot(missile_pos[0, 0]/1000, missile_pos[0, 1]/1000, 'bo', markersize=8, label='导弹起点')
        plt.plot(fighter_pos[0, 0]/1000, fighter_pos[0, 1]/1000, 'ro', markersize=8, label='战斗机起点')
        plt.plot(missile_pos[-1, 0]/1000, missile_pos[-1, 1]/1000, 'bs', markersize=8, label='导弹终点')
        plt.plot(fighter_pos[-1, 0]/1000, fighter_pos[-1, 1]/1000, 'rs', markersize=8, label='战斗机终点')

        plt.xlabel('X (km)')
        plt.ylabel('Y (km)')
        plt.title('交战轨迹 (XY平面)')
        plt.legend()
        plt.grid(True)
        plt.axis('equal')

        plt.suptitle(f"导引头-战斗机对抗场景: {engagement_data['metadata']['jamming_type']}型干扰", fontsize=16)
        plt.tight_layout(rect=[0, 0, 1, 0.95])

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"交战可视化已保存至: {save_path}")
        else:
            plt.show()


def main():
    """主函数"""
    # 1. 设置导引头-战斗机对抗场景参数
    scenario_params = {
        'missile_altitude': 8000,        # 导弹初始高度 (m)
        'missile_velocity': 850,         # 导弹速度 (m/s) ~2.5马赫
        'missile_heading': 0,            # 导弹初始航向 (度)
        'missile_pitch': 0,              # 导弹初始俯仰角 (度)
        'fighter_altitude': 8000,        # 战斗机初始高度 (m)
        'fighter_velocity': 250,         # 战斗机速度 (m/s) ~0.8马赫
        'fighter_heading': 180,          # 战斗机初始航向 (度)
        'fighter_pitch': 0,              # 战斗机初始俯仰角 (度)
        'initial_distance': 15000,       # 初始距离 (m) - 15公里
        'engagement_type': 'head_on',    # 交战类型: head_on, tail_chase, flanking
        'duration': 0.05,                # 交战时长 (s) - 极短时长用于演示
        'fs': 5e6,                       # 采样率 (Hz) - 降低采样率以适应内存 (5MHz)
        'guidance_law': 'proportional',  # 制导律
        'fighter_maneuver': 'evasive'    # 战斗机机动: straight, evasive, beam
    }

    # 2. 设置导引头雷达参数 (Ku波段)
    radar_params = {
        'fc': 16e9,                      # 载频 (Hz) - Ku波段
        'bandwidth': 2e6,                # 带宽 (Hz) - 降低带宽以匹配采样率 (2MHz)
        'pulse_width': 1e-6,             # 脉宽 (s) - 1μs
        'prf': 10000,                    # PRF (Hz) - 高PRF
        'peak_power': 200,               # 峰值功率 (W) - 导引头典型功率
        'antenna_diameter': 0.15,        # 天线孔径 (m) - 15cm
        'noise_figure': 4.0              # 噪声系数 (dB)
    }

    # 3. 设置战斗机干扰机参数
    jammer_params = {
        'max_power': 1000,               # 最大干扰功率 (W)
        'response_time': 50e-9,          # 响应时间 (s) - 50ns
        'frequency_range': [12e9, 18e9], # 工作频率范围 (Hz)
        'jamming_delay': 100e-9,         # 转发延迟 (s)
        'max_range_gate_pull': 200,      # 最大距离门拖引速度 (m/s)
        'max_velocity_gate_pull': 100    # 最大速度门拖引加速度 (m/s²)
    }

    # 4. 创建数据生成器
    data_gen = ISRJDataGenerator(scenario_params, radar_params, jammer_params)

    # 5. 生成单次交战用于验证 (带干扰)
    print("生成带ISRJ干扰的单次交战数据...")
    engagement = data_gen.generate_single_engagement(
        jamming_type=12,  # 间歇采样重复转发 (战斗机常用)
        jamming_enabled=True,
        fighter_type='modern'
    )

    # 6. 可视化交战
    print("可视化交战过程...")
    data_gen.visualize_engagement(engagement, save_path="seeker_fighter_isrj_engagement.png")

    # 7. 生成完整数据集 (示例: 200个样本)
    print("\n生成小型导引头-战斗机对抗数据集 (1个样本)...")
    dataset_path = data_gen.generate_dataset(
        output_path="seeker_fighter_isrj_dataset.h5",
        num_samples=1,
        jamming_types=[11, 12, 13],
        jamming_prob=0.85  # 85%样本包含干扰
    )

    print(f"\n数据集生成完成! 文件大小: {os.path.getsize(dataset_path)/1024/1024:.2f} MB")

    # 8. 生成一个无干扰样本用于比较
    print("\n生成无干扰样本用于比较...")
    clean_engagement = data_gen.generate_single_engagement(
        jamming_type=12,
        jamming_enabled=False,  # 无干扰
        fighter_type='modern'
    )
    data_gen.visualize_engagement(clean_engagement, save_path="seeker_fighter_clean_engagement.png")

    print("\n所有结果已保存. 可视化文件:")
    print("- seeker_fighter_isrj_engagement.png (带干扰交战)")
    print("- seeker_fighter_clean_engagement.png (无干扰交战)")
    print("- seeker_fighter_isrj_dataset.h5 (数据集文件)")


if __name__ == "__main__":
    # 运行主函数
    main()
