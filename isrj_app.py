import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.fftpack import fft, fftshift

# Set page configuration
st.set_page_config(layout="wide", page_title="ISRJ Simulation")

st.title("间歇采样转发干扰 (ISRJ) 仿真")
st.markdown("""
本工具用于仿真三种间歇采样转发干扰：
1. **间歇采样直接转发 (Direct Forwarding)**
2. **间歇采样重复转发 (Repeated Forwarding)**
3. **间歇采样循环转发 (Cyclic Forwarding)**

您可以调节信号参数和干扰参数，观察时域、频域以及脉压后的效果。
""")

# --- Sidebar Parameters ---
st.sidebar.header("信号参数 (Signal Parameters)")
T = st.sidebar.number_input("脉宽 (Pulse Width) [us]", value=20.0, step=1.0) * 1e-6
B = st.sidebar.number_input("带宽 (Bandwidth) [MHz]", value=10.0, step=1.0) * 1e6
fs_coef = st.sidebar.slider("采样率系数 (Fs/B)", 2.0, 10.0, 5.0)
Fs = fs_coef * B

st.sidebar.header("干扰参数 (Jamming Parameters)")
jamming_type = st.sidebar.selectbox(
    "干扰类型 (Jamming Type)",
    ("直接转发 (Direct)", "重复转发 (Repeated)", "循环转发 (Cyclic)")
)

tau = st.sidebar.number_input("采样脉宽 (Sampling Width) [us]", value=2.0, step=0.5) * 1e-6
Ts = st.sidebar.number_input("采样周期 (Sampling Period) [us]", value=10.0, step=1.0) * 1e-6

# For Repeated Forwarding
M = 1
if jamming_type == "重复转发 (Repeated)":
    M = st.sidebar.number_input("重复次数 (Repeat Count)", value=3, step=1, min_value=1)

# Ensure Ts is large enough for physical realization if needed,
# but for simulation we just follow the math.
# Duty Cycle Calculation
duty_cycle = tau / Ts
st.sidebar.markdown(f"**占空比 (Duty Cycle):** {duty_cycle:.2f}")

# --- Simulation Logic ---

@st.cache_data
def generate_signals(T, B, Fs, tau, Ts, jamming_type, M):
    k = B / T
    t = np.arange(-T/2, T/2, 1/Fs)
    # LFM Signal
    st_sig = np.exp(1j * np.pi * k * t**2)

    # Jamming Signal
    jt_sig = np.zeros_like(st_sig)

    # Sampling function p(t) construction
    # We iterate through time to construct the jamming signal

    # Total samples
    N = len(t)

    # Convert time parameters to samples
    tau_samples = int(tau * Fs)
    Ts_samples = int(Ts * Fs)

    # Ensure indices are valid
    if tau_samples <= 0: tau_samples = 1
    if Ts_samples <= 0: Ts_samples = 1

    if jamming_type == "直接转发 (Direct)":
        # Create rectangular pulse train
        p = np.zeros(N)
        for i in range(0, N, Ts_samples):
            end_idx = min(i + tau_samples, N)
            p[i:end_idx] = 1
        jt_sig = st_sig * p

    elif jamming_type == "重复转发 (Repeated)":
        # For each sampling period, take the sample and repeat M times
        # The repeated copies are delayed by tau

        # We process block by block
        for i in range(0, N, Ts_samples):
            # Extract sample
            start_samp = i
            end_samp = min(i + tau_samples, N)

            if start_samp >= N: break

            sample_slice = st_sig[start_samp:end_samp]

            # Add original sample (forwarding)
            jt_sig[start_samp:end_samp] += sample_slice

            # Add M repeats
            for m in range(1, M + 1):
                # Delay by m * tau
                delay_samples = int(m * tau_samples)

                start_repeat = start_samp + delay_samples
                end_repeat = end_samp + delay_samples

                if start_repeat >= N: continue

                # Truncate if exceeding signal length or Ts boundary?
                # Usually ISRJ repeats within the pulse duration.
                # Standard def: repeat M times.

                # We need to handle bounds
                len_slice = len(sample_slice)
                actual_end = min(end_repeat, N)
                actual_len = actual_end - start_repeat

                if actual_len > 0:
                    jt_sig[start_repeat:actual_end] += sample_slice[:actual_len]

    elif jamming_type == "循环转发 (Cyclic)":
        # Repeat the sample to fill the Ts period
        for i in range(0, N, Ts_samples):
            # Extract sample
            start_samp = i
            end_samp = min(i + tau_samples, N)

            if start_samp >= N: break

            sample_slice = st_sig[start_samp:end_samp]
            slice_len = len(sample_slice)

            # Fill the rest of Ts
            # Current window is [i, i + Ts_samples]
            window_end = min(i + Ts_samples, N)

            current_idx = start_samp
            while current_idx < window_end:
                # Determine how much we can write
                write_end = min(current_idx + slice_len, window_end)
                write_len = write_end - current_idx

                if write_len > 0:
                    jt_sig[current_idx:write_end] = sample_slice[:write_len]

                current_idx += slice_len

    # Pulse Compression
    # Matched filter is time-reversed conjugate of reference signal
    # We use frequency domain multiplication for speed
    N_fft = 2**(int(np.log2(len(st_sig))) + 1) # Next power of 2

    S_f = fft(st_sig, N_fft)
    J_f = fft(jt_sig, N_fft)

    # Reference signal for matching (Windowing can be applied here)
    H_f = np.conj(S_f)

    # PC output
    PC_f = J_f * H_f
    pc_out = np.fft.ifft(PC_f)

    # Normalize
    pc_out = pc_out / np.max(np.abs(np.fft.ifft(S_f * H_f))) # Normalize to peak of self-PC

    # Shift to center
    # The convolution result length is N_fft.
    # We should crop or just shift.
    # fftshift works for spectrum, for time we need to handle delay.
    # Since we did correlation via FFT, the peak is at 0 (or N_fft).
    # Let's just use fftshift to put 0 lag in center for visualization.
    pc_out_shifted = fftshift(pc_out)

    # Frequency Spectrum
    freq = np.fft.fftfreq(N_fft, 1/Fs)
    freq_shifted = fftshift(freq)
    J_spec = fftshift(np.abs(J_f))
    S_spec = fftshift(np.abs(S_f))

    return t, st_sig, jt_sig, freq_shifted, S_spec, J_spec, pc_out_shifted

# Run Simulation
t, st_sig, jt_sig, freq, S_spec, J_spec, pc_out = generate_signals(T, B, Fs, tau, Ts, jamming_type, M)

# --- Visualization ---

# 1. Time Domain
st.subheader("1. 时域波形 (Time Domain)")
fig1, ax1 = plt.subplots(figsize=(10, 4))
ax1.plot(t * 1e6, np.real(st_sig), label='原始信号 (Original)', alpha=0.5, linestyle='--')
ax1.plot(t * 1e6, np.real(jt_sig), label='干扰信号 (Jamming)', alpha=0.8)
ax1.set_xlabel('Time (us)')
ax1.set_ylabel('Amplitude (Real)')
ax1.legend(loc='upper right')
ax1.grid(True)
st.pyplot(fig1)

# 2. Frequency Domain
st.subheader("2. 频域频谱 (Frequency Domain)")
fig2, ax2 = plt.subplots(figsize=(10, 4))
ax2.plot(freq / 1e6, 20 * np.log10(S_spec + 1e-9), label='原始信号 (Original)', alpha=0.5, linestyle='--')
ax2.plot(freq / 1e6, 20 * np.log10(J_spec + 1e-9), label='干扰信号 (Jamming)', alpha=0.8)
ax2.set_xlabel('Frequency (MHz)')
ax2.set_ylabel('Magnitude (dB)')
ax2.legend(loc='upper right')
ax2.grid(True)
st.pyplot(fig2)

# 3. Pulse Compression
st.subheader("3. 脉压结果 (Pulse Compression)")
fig3, ax3 = plt.subplots(figsize=(10, 4))

# Create time axis for PC output (centered)
t_pc = np.linspace(-len(pc_out)/2, len(pc_out)/2, len(pc_out)) * (1/Fs)

# Plot only the relevant central part to see the details
# e.g., +/- T
mask = (t_pc >= -T) & (t_pc <= T)

ax3.plot(t_pc[mask] * 1e6, 20 * np.log10(np.abs(pc_out[mask]) + 1e-9), label='干扰脉压 (Jamming PC)')
ax3.set_xlabel('Time (us)')
ax3.set_ylabel('Magnitude (dB)')
ax3.set_title("Matched Filter Output (Zoomed)")
ax3.legend(loc='upper right')
ax3.grid(True)
st.pyplot(fig3)

st.markdown("---")
st.markdown("Developed by Jules.")
