import os
import numpy as np
from scipy.interpolate import interp1d

def add_gaussian_noise(csi, noise_level=0.05):
    """
    Adds Gaussian noise to complex CSI data.
    csi: numpy array of complex numbers
    """
    # Noise level relative to standard deviation of the data
    std = np.std(csi)
    noise_std = std * noise_level
    noise = np.random.normal(0, noise_std, csi.shape) + 1j * np.random.normal(0, noise_std, csi.shape)
    return csi + noise

def time_warp(csi, warp_factor=1.0):
    """
    Warp the time dimension of CSI using interpolation.
    csi: numpy array of shape [T, Ntx, Nrx, Nsubcarriers]
    warp_factor: factor by which to stretch (>1.0) or shrink (<1.0) time
    """
    T = csi.shape[0]
    if T <= 2:
        return csi
    
    # Original time indices
    t_orig = np.linspace(0, T - 1, T)
    # Warped/resampled indices
    # We want the output to have the same number of frames T, but cover a warped duration
    # which is equivalent to interpolation
    t_warped = np.linspace(0, T - 1, int(T * warp_factor))
    
    # We interpolate each subcarrier/antenna stream
    csi_warped = np.zeros_like(csi)
    
    # Reshape to 2D for fast interpolation
    flat_csi = csi.reshape(T, -1)
    
    # Real and imaginary components interpolated separately
    f_real = interp1d(t_orig, flat_csi.real, axis=0, kind='cubic', fill_value="extrapolate")
    f_imag = interp1d(t_orig, flat_csi.imag, axis=0, kind='cubic', fill_value="extrapolate")
    
    # Resample at target points
    # We resample back to T frames to keep a uniform tensor size per sample
    target_t = np.linspace(0, T - 1, T)
    # Scaled query points
    query_t = target_t * warp_factor
    query_t = np.clip(query_t, 0, T - 1)
    
    flat_warped = f_real(query_t) + 1j * f_imag(query_t)
    return flat_warped.reshape(csi.shape)

def scale_amplitude(csi, scale_min=0.8, scale_max=1.2):
    """
    Scale amplitude randomly
    """
    scale = np.random.uniform(scale_min, scale_max)
    return csi * scale

def random_phase_shift(csi, shift_range=0.2):
    """
    Apply global phase shift
    """
    shift = np.random.uniform(-shift_range * np.pi, shift_range * np.pi)
    return csi * np.exp(1j * shift)

def augment_sample(csi):
    # Apply a chain of augmentations
    csi_aug = csi.copy()
    csi_aug = add_gaussian_noise(csi_aug, noise_level=0.03)
    csi_aug = time_warp(csi_aug, warp_factor=np.random.uniform(0.8, 1.2))
    csi_aug = scale_amplitude(csi_aug, scale_min=0.9, scale_max=1.1)
    csi_aug = random_phase_shift(csi_aug, shift_range=0.1)
    return csi_aug

def augment_dataset(filepath, output_filepath, multiplier=3):
    """
    Loads dataset from filepath, generates multiplier * original size augmented copies
    """
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return
        
    data = np.load(filepath)
    print(f"Loaded {filepath} with shape {data.shape}")
    
    augmented_list = [data] # Keep original
    
    # Generate augmented instances
    for m in range(multiplier):
        print(f"Generating augmentation set {m+1}/{multiplier}...")
        augmented_set = np.zeros_like(data)
        
        # If dataset is 4D [T, Ntx, Nrx, Nsubcarriers]
        if len(data.shape) == 4:
            augmented_set = augment_sample(data)
        # If dataset is 5D [N_instances, T, Ntx, Nrx, Nsubcarriers]
        elif len(data.shape) == 5:
            for idx in range(data.shape[0]):
                augmented_set[idx] = augment_sample(data[idx])
        else:
            # General fallback
            augmented_set = add_gaussian_noise(data, noise_level=0.05)
            
        augmented_list.append(augmented_set)
        
    augmented_data = np.concatenate(augmented_list, axis=0)
    np.save(output_filepath, augmented_data)
    print(f"Saved augmented dataset to {output_filepath}. Shape: {augmented_data.shape}")

def main():
    print("Starting synthetic data augmentation...")
    os.makedirs("standardized_data", exist_ok=True)
    
    # Augment WiAR
    augment_dataset(
        "standardized_data/wiar_csi.npy",
        "standardized_data/wiar_csi_augmented.npy",
        multiplier=2
    )
    
    # Augment SignFi
    augment_dataset(
        "standardized_data/signfi_csi.npy",
        "standardized_data/signfi_csi_augmented.npy",
        multiplier=2
    )

if __name__ == '__main__':
    main()
