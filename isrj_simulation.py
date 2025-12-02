import numpy as np
import matplotlib.pyplot as plt

def generate_lfm_signal(B, T, fs):
    """
    Generate a Linear Frequency Modulated (LFM) signal.

    Args:
        B: Bandwidth (Hz)
        T: Pulse Width (s)
        fs: Sampling Frequency (Hz)

    Returns:
        t: Time axis
        signal: Complex LFM signal
    """
    t = np.linspace(-T/2, T/2, int(T * fs), endpoint=False)
    k = B / T  # Chirp rate
    signal = np.exp(1j * np.pi * k * t**2)
    return t, signal

def generate_delayed_signal(signal, delay_samples, total_len, doppler_freq=0, fs=None):
    """
    Place a signal into a buffer with a specific delay and apply Doppler.

    Args:
        signal: The source signal
        delay_samples: Number of samples to delay
        total_len: Length of the output buffer
        doppler_freq: Doppler shift in Hz
        fs: Sampling frequency (required if doppler_freq != 0)

    Returns:
        padded_signal: Complex signal of length total_len
    """
    padded_signal = np.zeros(total_len, dtype=complex)

    # Calculate indices
    start_idx = int(delay_samples)
    end_idx = start_idx + len(signal)

    # Handle out of bounds (start)
    sig_start = 0
    if start_idx < 0:
        sig_start = -start_idx
        start_idx = 0

    # Handle out of bounds (end)
    sig_end = len(signal)
    if end_idx > total_len:
        end_idx = total_len
        sig_end = sig_start + (end_idx - start_idx)

    if sig_end > sig_start:
        segment = signal[sig_start:sig_end]

        # Apply Doppler if requested
        if doppler_freq != 0 and fs is not None:
            # Time vector for this specific segment relative to receiver start time (t=0)
            t_segment = np.arange(start_idx, end_idx) / fs
            doppler_phase = np.exp(1j * 2 * np.pi * doppler_freq * t_segment)
            segment = segment * doppler_phase

        padded_signal[start_idx:end_idx] = segment

    return padded_signal

def generate_isrj_jamming(tx_signal, fs, JSR, tau_sample, N_repeat):
    """
    Generate Interrupted Sampling Repeater Jamming (ISRJ).

    Args:
        tx_signal: The intercepted radar signal
        fs: Sampling frequency
        JSR: Jamming-to-Signal Ratio (linear scale)
        tau_sample: Duration of the sampling slice (seconds)
        N_repeat: Number of times to repeat the slice

    Returns:
        jamming_signal: The generated jamming signal (may be longer than tx_signal)
    """
    n_sample = int(tau_sample * fs)
    total_samples = len(tx_signal)

    # Estimate output length: The last sample happens near the end of the pulse,
    # and is repeated N times.
    # Max extension roughly: N_repeat * n_sample past the end.
    estimated_len = total_samples + (N_repeat + 1) * n_sample
    jamming_buffer = np.zeros(estimated_len, dtype=complex)

    current_idx = 0

    while current_idx < total_samples:
        # 1. Sample the signal
        end_sample = min(current_idx + n_sample, total_samples)
        slice_data = tx_signal[current_idx:end_sample]

        if len(slice_data) == 0:
            break

        # Start transmitting AFTER the sampling window
        # For simplicity, we assume immediate retransmission logic starts here.
        tx_start_idx = current_idx + n_sample

        for i in range(N_repeat):
            # Calculate where this repeat goes
            start_pos = tx_start_idx + i * n_sample
            end_pos = start_pos + len(slice_data)

            # Ensure buffer is large enough
            if end_pos > len(jamming_buffer):
                extra_space = end_pos - len(jamming_buffer) + 1000
                jamming_buffer = np.concatenate((jamming_buffer, np.zeros(extra_space, dtype=complex)))

            jamming_buffer[start_pos : end_pos] += slice_data * JSR

        # Move the pointer
        # Period Ts = tau_sample + N_repeat * tau_sample if we wait for full transmission
        # Or simplistic periodic sampling logic.
        # Here we model: Sample -> Repeat x N -> Sample
        current_idx += n_sample * (N_repeat + 1)

    # Trim trailing zeros if desired, but not strictly necessary for simulation logic
    return jamming_buffer

def pulse_compression(rx_signal, ref_signal):
    """
    Perform Pulse Compression (Matched Filtering).
    """
    n = len(rx_signal)

    # Zero pad reference to match input length
    ref_padded = np.zeros(n, dtype=complex)
    copy_len = min(len(ref_signal), n)
    ref_padded[:copy_len] = ref_signal[:copy_len]

    # Compute FFTs
    RX = np.fft.fft(rx_signal)
    REF = np.fft.fft(ref_padded)

    # Matched filter: Multiply by conjugate of reference
    OUT = RX * np.conj(REF)

    # IFFT
    out_time = np.fft.ifft(OUT)

    return out_time

def run_simulation():
    # --- 1. System Parameters ---
    c = 3e8                 # Speed of light (m/s)
    fc = 10e9               # Carrier Frequency (10 GHz - X band)
    B = 50e6                # Bandwidth (50 MHz)
    Tp = 50e-6              # Pulse Width (50 us)
    fs = 2 * B              # Sampling Frequency (Nyquist)

    # --- 2. Target Parameters ---
    R_target = 3000         # Target Range (3 km)
    V_target = 300          # Relative Velocity (300 m/s closing)

    # --- 3. Jammer Parameters (ISRJ) ---
    JSR_dB = 10
    JSR_amp = 10**(JSR_dB/20)

    # ISRJ Settings
    tau_sample = Tp / 10    # Sample 1/10th of the pulse (5us)
    N_repeat = 3            # Repeat 3 times

    print(f"Simulation Parameters:")
    print(f"Bandwidth: {B/1e6} MHz, Pulse Width: {Tp*1e6} us")
    print(f"Target Range: {R_target} m, Velocity: {V_target} m/s")
    print(f"ISRJ: Sample Width {tau_sample*1e6} us, Repeats: {N_repeat}")

    # --- 4. Signal Generation ---
    t_pulse, tx_signal = generate_lfm_signal(B, Tp, fs)

    # --- 5. Generate Jamming Pulse (ISRJ) ---
    # Generate the base jamming waveform from the Tx signal
    # This creates the extended waveform with repeats
    jamming_pulse_base = generate_isrj_jamming(tx_signal, fs, JSR_amp, tau_sample, N_repeat)

    # --- 6. Simulation Timeline Setup ---
    # We need a buffer long enough to hold the furthest signal
    # Max delay ~ R_target (plus some margin)
    # Max signal length = max(len(tx_signal), len(jamming_pulse_base))

    tau_delay = 2 * R_target / c
    delay_samples = int(tau_delay * fs)

    # Buffer length needs to accommodate the delayed jamming signal
    # buffer_len = delay_samples + len(jamming_pulse_base) + margin
    buffer_len = delay_samples + len(jamming_pulse_base) + 2000

    # Doppler Frequencies
    fd_target = 2 * V_target / (c / fc)

    # --- 7. Construct Received Signals ---

    # Target Echo (Skin Return)
    rx_echo = generate_delayed_signal(tx_signal, delay_samples, buffer_len, fd_target, fs)

    # Jamming Signal (ISRJ)
    # Assumes jammer is on the target, so same delay and Doppler
    rx_jamming = generate_delayed_signal(jamming_pulse_base, delay_samples, buffer_len, fd_target, fs)

    # Noise
    noise_power = 0.01
    noise = np.random.normal(0, np.sqrt(noise_power/2), buffer_len) + \
            1j * np.random.normal(0, np.sqrt(noise_power/2), buffer_len)

    # Combine
    rx_total = rx_echo + rx_jamming + noise
    rx_clean = rx_echo + noise

    # --- 8. Pulse Compression ---
    pc_result_total = pulse_compression(rx_total, tx_signal)
    pc_result_clean = pulse_compression(rx_clean, tx_signal)

    # --- 9. Visualization ---
    # Axis construction
    n_out = len(pc_result_total)
    t_axis = np.arange(n_out) / fs
    r_axis = t_axis * c / 2

    def to_db(x):
        return 20 * np.log10(np.abs(x) + 1e-10)

    pc_db_total = to_db(pc_result_total)
    pc_db_clean = to_db(pc_result_clean)

    # Plotting Window
    target_idx = int(delay_samples)
    window_samples = int(Tp * fs * 2) # View around 2x pulse width

    start_idx = max(0, target_idx - int(window_samples/2))
    end_idx = min(n_out, target_idx + window_samples * 2)

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 1, 1)
    plt.plot(r_axis[start_idx:end_idx], pc_db_clean[start_idx:end_idx], 'g', label='Clean Echo')
    plt.axvline(x=R_target, color='k', linestyle='--', alpha=0.5, label='True Range')
    plt.title('Pulse Compression Result (Clean Echo)')
    plt.xlabel('Range (m)')
    plt.ylabel('Amplitude (dB)')
    plt.grid(True)
    plt.legend()

    plt.subplot(2, 1, 2)
    plt.plot(r_axis[start_idx:end_idx], pc_db_total[start_idx:end_idx], 'r', label='Echo + ISRJ')
    plt.axvline(x=R_target, color='k', linestyle='--', alpha=0.5, label='True Range')
    plt.title(f'Pulse Compression Result (Echo + ISRJ)\nRepeats: {N_repeat}, SampleWidth: {tau_sample*1e6}us')
    plt.xlabel('Range (m)')
    plt.ylabel('Amplitude (dB)')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig('isrj_simulation_result.png')
    print("Simulation complete. Results saved to 'isrj_simulation_result.png'")

if __name__ == "__main__":
    run_simulation()
