import os
import sys
import time
import socket
import json
import numpy as np

def stream_csi(filepath, host="127.0.0.1", port=5005, rate_hz=30.0):
    if not os.path.exists(filepath):
        print(f"Error: CSI file {filepath} not found.")
        sys.exit(1)
        
    data = np.load(filepath)
    print(f"Loaded CSI dataset of shape {data.shape} to stream.")
    
    # Setup UDP socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    
    # Reshape data to flat frames sequence if it has higher dimensions
    # Let's say data has shape [N_instances, T, Ntx, Nrx, Nsubcarriers]
    # We will flatten to a stream of packets.
    if len(data.shape) == 5:
        # Flatten instances and frames dimensions
        n_instances, T, n_tx, n_rx, n_sub = data.shape
        flat_frames = data.reshape(n_instances * T, n_tx, n_rx, n_sub)
    elif len(data.shape) == 4:
        flat_frames = data
    else:
        print(f"Unknown data shape format: {data.shape}. Reshaping to flat list of frames.")
        flat_frames = data.reshape(-1, data.shape[-3], data.shape[-2], data.shape[-1])
        
    print(f"Starting real-time streaming of {len(flat_frames)} CSI frames to {host}:{port} at {rate_hz} Hz...")
    
    interval = 1.0 / rate_hz
    frame_idx = 0
    
    try:
        while True:
            frame = flat_frames[frame_idx % len(flat_frames)]
            
            # Serialize: Since complex numbers are not JSON serializable directly,
            # we send real and imaginary parts.
            payload = {
                "frame_index": frame_idx,
                "shape": list(frame.shape),
                "real": frame.real.tolist(),
                "imag": frame.imag.tolist(),
                "timestamp": time.time()
            }
            
            packet_data = json.dumps(payload).encode('utf-8')
            
            # Check packet size limits for UDP (65,507 bytes)
            if len(packet_data) > 65507:
                # If too large, send as binary to save space or compress
                # We will send a truncated version or log warning
                print(f"Warning: Packet size ({len(packet_data)} bytes) exceeds UDP safe limit.")
                
            sock.sendto(packet_data, (host, port))
            
            frame_idx += 1
            if frame_idx % 100 == 0:
                print(f"Sent {frame_idx} frames...")
                
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\nStreaming stopped by user.")
    finally:
        sock.close()

def run_test_receiver(host="127.0.0.1", port=5005):
    print(f"Starting test receiver on {host}:{port}...")
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((host, port))
    
    received_count = 0
    try:
        while received_count < 10:
            data, addr = sock.recvfrom(65535)
            payload = json.loads(data.decode('utf-8'))
            print(f"Received frame {payload['frame_index']} from {addr} (shape: {payload['shape']})")
            received_count += 1
    except KeyboardInterrupt:
        print("\nReceiver stopped.")
    finally:
        sock.close()

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--receiver':
        run_test_receiver()
    else:
        # Default to streaming wiar_csi.npy if it exists, otherwise generate mock
        target_file = "standardized_data/wiar_csi.npy"
        if not os.path.exists(target_file):
            target_file = "standardized_data/signfi_csi.npy"
        stream_csi(target_file)
