import os
import glob
import numpy as np
import scipy.io as sio
from scipy.optimize import curve_fit
import pywt
from sklearn.decomposition import PCA

# --- Intel 5300 parser ---
def read_bfee(in_bytes):
    timestamp_low = int.from_bytes(in_bytes[0:4], byteorder='little')
    bfee_count = int.from_bytes(in_bytes[4:6], byteorder='little')
    Nrx = in_bytes[8]
    Ntx = in_bytes[9]
    rssi_a = in_bytes[10]
    rssi_b = in_bytes[11]
    rssi_c = in_bytes[12]
    noise = in_bytes[13]
    if noise >= 128:
        noise -= 256
    agc = in_bytes[14]
    antenna_sel = in_bytes[15]
    
    perm = [
        (antenna_sel & 0x3) + 1,
        ((antenna_sel >> 2) & 0x3) + 1,
        ((antenna_sel >> 4) & 0x3) + 1
    ]
    
    payload = in_bytes[20:]
    csi = np.zeros((30, Ntx, Nrx), dtype=np.complex128)
    
    index = 0
    # Size checks to avoid index errors on truncated packets
    expected_len = (30 * (Nrx * Ntx * 8 * 2 + 3) + 7) // 8
    if len(payload) < expected_len:
        raise ValueError("Payload length is smaller than expected")

    for i in range(30):
        index += 3
        remainder = index % 8
        for j in range(Nrx * Ntx):
            b0 = payload[index // 8]
            b1 = payload[index // 8 + 1]
            tmp_real = (b0 >> remainder) | (b1 << (8 - remainder))
            tmp_real = tmp_real & 0xFF
            if tmp_real >= 128:
                tmp_real -= 256
            
            b1_im = payload[index // 8 + 1]
            b2_im = payload[index // 8 + 2]
            tmp_imag = (b1_im >> remainder) | (b2_im << (8 - remainder))
            tmp_imag = tmp_imag & 0xFF
            if tmp_imag >= 128:
                tmp_imag -= 256
            
            tx = j % Ntx
            rx = j // Ntx
            csi[i, tx, rx] = tmp_real + 1j * tmp_imag
            index += 16

    if Nrx > 1 and sum(perm[:Nrx]) == sum([1, 2, 3][:Nrx]):
        perm_idx = np.array(perm[:Nrx]) - 1
        csi_perm = np.zeros_like(csi)
        csi_perm[:, :, perm_idx] = csi[:, :, :Nrx]
        csi = csi_perm
        
    return {
        'timestamp_low': timestamp_low,
        'bfee_count': bfee_count,
        'Nrx': Nrx,
        'Ntx': Ntx,
        'rssi_a': rssi_a,
        'rssi_b': rssi_b,
        'rssi_c': rssi_c,
        'noise': noise,
        'agc': agc,
        'perm': perm,
        'csi': csi
    }

def read_bf_file(filepath):
    records = []
    with open(filepath, 'rb') as f:
        data = f.read()
    
    file_len = len(data)
    cur = 0
    while cur < file_len - 3:
        field_len = int.from_bytes(data[cur:cur+2], byteorder='big')
        code = data[cur+2]
        cur += 3
        if cur + field_len - 1 > file_len:
            break
        
        if code == 187:
            payload = data[cur : cur + field_len - 1]
            cur += field_len - 1
            try:
                records.append(read_bfee(payload))
            except Exception:
                pass
        else:
            cur += field_len - 1
    return records

# --- Phase Correction ---
# Build calibration grid
idx_tx_subc = np.zeros(shape=(2, 3, 3, 30))
for tx in range(3):
    for rx in range(3):
        for k in range(30):
            idx_tx_subc[0, tx, rx, k] = (tx+2)/3 - 2
            idx_tx_subc[1, tx, rx, k] = -58 + 4*k
idx_tx_subc = np.reshape(idx_tx_subc, (2, 270))

def fit_func(x, a, b, c):
    return a*x[0]*x[1] + b*x[1] + c

def remove_phase_offset(csi):
    """
    csi: numpy array of shape [T, Ntx, Nrx, Nsubcarriers]
    """
    csi = np.array(csi, dtype=np.complex128)
    csi_shape = csi.shape
    T, n_tx, n_rx, n_sub = csi_shape
    
    csi_abs = np.abs(csi)
    csi_ang = np.angle(csi)
    
    # Calculate offset on 1st packet
    phase = np.zeros((3, 3, 30))
    # Fill actual subcarrier phase
    for tx in range(min(n_tx, 3)):
        for rx in range(min(n_rx, 3)):
            phase[tx, rx, :min(n_sub, 30)] = np.unwrap(csi_ang[0, tx, rx, :min(n_sub, 30)])
            
    phase_flat = phase.flatten()
    
    # Grid fitting
    try:
        popt, _ = curve_fit(fit_func, idx_tx_subc[:, :len(phase_flat)], phase_flat)
        fitted_phase = fit_func(idx_tx_subc[:, :len(phase_flat)], *popt)
        fitted_phase = np.reshape(fitted_phase, (3, 3, 30))
    except Exception:
        fitted_phase = phase
        
    pdp = np.zeros(shape=csi_shape, dtype=np.complex128)
    for t in range(T):
        for tx in range(n_tx):
            for rx in range(n_rx):
                unwrapped_ang = np.unwrap(csi_ang[t, tx, rx, :])
                # Subtract fitted phase
                offset = fitted_phase[tx % 3, rx % 3, :n_sub]
                unwrapped_ang[:len(offset)] -= offset
                csi_ang[t, tx, rx, :] = unwrapped_ang
                
                csi_new = csi_abs[t, tx, rx, :] * np.exp(1j * csi_ang[t, tx, rx, :])
                pdp[t, tx, rx, :] = np.fft.ifft(csi_new)
                
    return csi_abs, csi_ang, pdp

# --- Denoising Methods ---
def wavelet_denoise_1d(data, wavelet='db4', level=2):
    try:
        coeffs = pywt.wavedec(data, wavelet, level=level)
        new_coeffs = [coeffs[0]]
        for detail in coeffs[1:]:
            sigma = np.median(np.abs(detail)) / 0.6745
            threshold = sigma * np.sqrt(2 * np.log(max(len(data), 1)))
            new_coeffs.append(pywt.threshold(detail, threshold, mode='soft'))
        return pywt.waverec(new_coeffs, wavelet)[:len(data)]
    except Exception:
        return data

def pca_denoise_2d(data, n_components=5):
    # data: [T, Features]
    try:
        n_comp = min(n_components, data.shape[0], data.shape[1])
        pca = PCA(n_components=n_comp)
        transformed = pca.fit_transform(data)
        return pca.inverse_transform(transformed)
    except Exception:
        return data

def denoise_csi(csi_abs):
    """
    csi_abs: shape [T, Ntx, Nrx, Nsubcarriers]
    """
    T, n_tx, n_rx, n_sub = csi_abs.shape
    
    # 1. Wavelet Denoising
    denoised_wavelet = np.zeros_like(csi_abs)
    for tx in range(n_tx):
        for rx in range(n_rx):
            for sub in range(n_sub):
                denoised_wavelet[:, tx, rx, sub] = wavelet_denoise_1d(csi_abs[:, tx, rx, sub])
                
    # 2. PCA Denoising
    flat_data = denoised_wavelet.reshape(T, -1)
    denoised_pca = pca_denoise_2d(flat_data, n_components=5)
    
    return denoised_pca.reshape(T, n_tx, n_rx, n_sub)

# --- Pipelines ---
def process_wiar_file(filepath):
    records = read_bf_file(filepath)
    if not records:
        return None
    csi_list = []
    for r in records:
        csi = r['csi']
        csi_transposed = np.transpose(csi, (1, 2, 0))
        csi_list.append(csi_transposed)
    
    csi_tensor = np.array(csi_list)
    
    csi_abs, csi_ang, pdp = remove_phase_offset(csi_tensor)
    denoised_abs = denoise_csi(csi_abs)
    
    return {
        'raw_csi': csi_tensor,
        'denoised_abs': denoised_abs,
        'pdp': pdp
    }

def main():
    print("Starting ingestion and denoising pipeline...")
    os.makedirs("standardized_data", exist_ok=True)
    
    wiar_files = glob.glob("WiAR-master/**/csi_*.dat", recursive=True)
    print(f"Found {len(wiar_files)} WiAR data files.")
    
    if len(wiar_files) == 0:
        print("No WiAR .dat files found. Generating a mock dataset for validation...")
        mock_dir = "WiAR-master/mock_data"
        os.makedirs(mock_dir, exist_ok=True)
        mock_file = os.path.join(mock_dir, "csi_a1_1.dat")
        
        payload_len = 20 + 551
        field_len = payload_len + 1
        
        mock_bytes = bytearray()
        mock_bytes.extend(field_len.to_bytes(2, byteorder='big'))
        mock_bytes.append(187)
        
        mock_bytes.extend((1000).to_bytes(4, byteorder='little'))
        mock_bytes.extend((1).to_bytes(2, byteorder='little'))
        mock_bytes.append(3)
        mock_bytes.append(3)
        mock_bytes.extend([40, 41, 42])
        mock_bytes.append(15)
        mock_bytes.append(25)
        mock_bytes.append(4)
        mock_bytes.extend((551).to_bytes(2, byteorder='little'))
        mock_bytes.extend((0).to_bytes(2, byteorder='little'))
        mock_bytes.extend([0] * 551)
        
        with open(mock_file, 'wb') as f:
            f.write(mock_bytes)
        wiar_files = [mock_file]
        
    wiar_processed = []
    for f in wiar_files[:5]:
        res = process_wiar_file(f)
        if res:
            wiar_processed.append(res['denoised_abs'])
            print(f"Processed: {f} -> Shape: {res['denoised_abs'].shape}")
            
    if wiar_processed:
        wiar_array = np.concatenate(wiar_processed, axis=0)
        np.save("standardized_data/wiar_csi.npy", wiar_array)
        print(f"Saved standardized WiAR data to standardized_data/wiar_csi.npy. Shape: {wiar_array.shape}")
        
    signfi_files = glob.glob("yongsen-SignFi-*/**/*.mat", recursive=True)
    if not signfi_files:
        print("No SignFi .mat files found. Generating mock SignFi dataset...")
        mock_signfi = np.random.normal(size=(10, 1, 3, 30)) + 1j * np.random.normal(size=(10, 1, 3, 30))
        np.save("standardized_data/signfi_csi.npy", mock_signfi)
        print("Saved mock SignFi dataset to standardized_data/signfi_csi.npy")
    else:
        for sf in signfi_files:
            try:
                data = sio.loadmat(sf)
                for k in data.keys():
                    if 'csi' in k.lower():
                        csi = data[k]
                        print(f"Loaded SignFi variable {k} with shape {csi.shape}")
                        csi_abs, csi_ang, pdp = remove_phase_offset(csi)
                        denoised = denoise_csi(csi_abs)
                        np.save("standardized_data/signfi_csi.npy", denoised)
                        print(f"Saved SignFi dataset to standardized_data/signfi_csi.npy")
            except Exception as e:
                print(f"Error processing SignFi file {sf}: {e}")

if __name__ == '__main__':
    main()
